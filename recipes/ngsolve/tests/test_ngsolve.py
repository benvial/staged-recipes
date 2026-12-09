"""Packaging checks for conda-forge ngsolve, run in every variant.

Environment (set in recipe.yaml):
  NGS_TEST_VERSION  package version, e.g. 6.2.2608
  NGS_TEST_MPI      nompi | mpich | openmpi
  NGS_TEST_CUDA     "1" in CUDA builds
  NGS_TEST_STUBS    "1" where stub files are built (native Unix builds)
Usage:
  python tests/test_ngsolve.py           all checks
  python tests/test_ngsolve.py pardiso   run-time MKL PARDISO only (env has `mkl`)
"""
import ctypes
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

VERSION = os.environ["NGS_TEST_VERSION"]
HAS_MPI = os.environ["NGS_TEST_MPI"] != "nompi"
CUDA = os.environ.get("NGS_TEST_CUDA") == "1"
STUBS = os.environ.get("NGS_TEST_STUBS") == "1"
MODE = sys.argv[1] if len(sys.argv) > 1 else "all"
HERE = Path(__file__).resolve().parent
TOL = 1e-9
os.environ.pop("NGS_INVERSE_TYPE", None)  # would override the default solver at import

# ngsolve was compiled against the netgen that is loaded (templates.cpp prints a warning otherwise)
r = subprocess.run([sys.executable, "-c", "import ngsolve"], capture_output=True, text=True)
assert r.returncode == 0, r.stderr
assert "compiled with Netgen" not in r.stderr, r.stderr

import netgen
import netgen.config as ngc
import pyngcore
import ngsolve
import ngsolve.config as c
from netgen.geom2d import unit_square
from ngsolve import (H1, BilinearForm, Conj, GridFunction, Integrate, LinearForm,
                     Mesh, Norm, dx, grad, x, y)
from ngsolve.la import BaseMatrix, GetAvailableSolvers

# importing ngsolve must not initialise MPI, so serial scripts never touch it
assert "mpi4py" not in sys.modules, "importing ngsolve pulled in mpi4py"


def poisson_error(inverse=None, symmetric=False, complex_=False):
    """-Δu = f on the unit square, u = x(1-x)y(1-y): order 4 holds u exactly."""
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.3))
    fes = H1(mesh, order=4, dirichlet=".*", complex=complex_)
    u, v = fes.TnT()
    k = (1 + 1j) if complex_ else 1
    exact = x * (1 - x) * y * (1 - y)
    a = BilinearForm(k * grad(u) * grad(v) * dx, symmetric=symmetric).Assemble()
    f = LinearForm(k * 2 * (x * (1 - x) + y * (1 - y)) * v * dx).Assemble()
    gfu = GridFunction(fes)
    kw = {} if inverse is None else {"inverse": inverse}
    gfu.vec.data = a.mat.Inverse(fes.FreeDofs(), **kw) * f.vec
    d = gfu - exact
    return abs(Integrate(d * Conj(d) if complex_ else d * d, mesh)) ** 0.5


def check_pardiso():
    import ngsolve.solvers.mkl_pardiso as mp
    assert mp._pardiso is not None, "conda mkl installed but PARDISO not found (mkl-pardiso-conda.patch)"
    assert BaseMatrix.GetDefaultInverseType() == "umfpack", "finding conda MKL changed the default solver"
    err = poisson_error("pardiso")
    assert err < TOL, err


if MODE == "pardiso":
    check_pardiso()
    print("ngsolve PARDISO checks passed")
    sys.exit(0)

# --- version stamps ---------------------------------------------------------
assert ngsolve.__version__ == VERSION, ngsolve.__version__
assert c.NGSOLVE_VERSION_PYTHON == VERSION, c.NGSOLVE_VERSION_PYTHON
assert importlib.metadata.version("ngsolve") == VERSION
assert netgen.__version__ == VERSION, netgen.__version__
assert importlib.metadata.version("netgen-mesher") == VERSION

# --- build options match the variant ----------------------------------------
expected = {
    "USE_LAPACK": True, "USE_UMFPACK": True,
    "USE_MKL": False, "USE_PARDISO": False,
    "USE_MUMPS": HAS_MPI, "USE_HYPRE": HAS_MPI,
    "USE_CUDA": CUDA,
    "USE_ACCELERATE_SPARSE": sys.platform == "darwin",
    "BUILD_STUB_FILES": STUBS,
    "BUILD_UMFPACK": False, "ENABLE_UNIT_TESTS": False, "USE_CCACHE": False,
    "INSTALL_DEPENDENCIES": False, "is_python_package": False,
}
actual = {k: getattr(c, k) for k in expected}
assert actual == expected, {k: v for k, v in actual.items() if v != expected[k]}


def tokens(s):
    return set(re.split(r"[;$<>:,\s]+", s))


assert ngc.USE_MPI == HAS_MPI
assert ("PARALLEL" in tokens(ngc.ngcore_compile_definitions)) == HAS_MPI
assert "NG_MPI_WRAPPER" not in tokens(ngc.ngcore_compile_definitions)  # linked to MPI directly, no wrapper library
assert ("HYPRE_WITH_MPI" in tokens(c.NGSOLVE_COMPILE_DEFINITIONS)) == HAS_MPI
assert hasattr(pyngcore.MPI_Comm, "mpi4py") == HAS_MPI  # library compiled with PARALLEL
# baseline SIMD: nothing arch-specific in flags that add-ons inherit, so the binary runs on any CPU of the platform
assert ngc.USE_NATIVE_ARCH is False
assert ngc.NG_COMPILE_FLAGS == "", ngc.NG_COMPILE_FLAGS
for flags in (ngc.ngcore_compile_options, c.NGSOLVE_COMPILE_OPTIONS):
    assert not re.search(r"-march|-mcpu|-mavx|/arch:", flags), flags

# --- direct solvers ---------------------------------------------------------
assert BaseMatrix.GetDefaultInverseType() == "umfpack"  # default-inverse-umfpack.patch
solvers = set(GetAvailableSolvers())
assert {"umfpack", "sparsecholesky"} <= solvers, solvers
assert ("mumps" in solvers) == HAS_MPI, solvers
cases = [(None, False), ("umfpack", False), ("umfpack", True), ("sparsecholesky", True)]
if sys.platform == "darwin":
    cases.append(("accelerate", False))
for inverse, symmetric in cases:
    err = poisson_error(inverse, symmetric)
    assert err < TOL, (inverse, symmetric, err)
err = poisson_error("umfpack", complex_=True)
assert err < TOL, ("complex umfpack", err)
assert "mpi4py" not in sys.modules  # MPI builds solved serially without MPI_Init

# --- installed files, found through ngsolve.config --------------------------
cmake_dir = Path(c.get_cmake_dir())
ng_inc = Path(c.get_netgen_include_dir())
for p in (cmake_dir / "NGSolveConfig.cmake", Path(c.get_include_dir()) / "comp.hpp",
          ng_inc / "nginterface.h", ng_inc / "include" / "netgen_version.hpp"):
    assert p.is_file(), p
hdr = (ng_inc / "include" / "netgen_version.hpp").read_text()
assert f'#define NETGEN_VERSION "{VERSION}"' in hdr, hdr
if os.name == "posix":
    bindir = Path(sys.prefix) / "bin"
    assert (bindir / "ngscxx").is_file() and (bindir / "ngsld").is_file()
    assert "-march=native" not in (bindir / "ngscxx").read_text()
    assert (bindir / "ngspy").is_file() == HAS_MPI
pkg = Path(ngsolve.__file__).parent
assert (pkg / "__init__.pyi").is_file() == STUBS, "stub files missing or unexpected"
assert bool(list(pkg.glob("_ngscuda*"))) == CUDA
assert bool(list(Path(c.get_library_dir()).glob("*ngscudalib*"))) == CUDA

# --- ngsolve shares no file with another package in the env -----------------
owned = {}
for rec in (Path(sys.prefix) / "conda-meta").glob("*.json"):
    meta = json.loads(rec.read_text())
    if "name" in meta and "files" in meta:
        owned[meta["name"]] = set(meta["files"])
ours = owned.pop("ngsolve")
shared = ours & set().union(*owned.values())
assert not shared, sorted(shared)[:20]

# --- an add-on can find NGSolve and Netgen with CMake (configure only) ------
with tempfile.TemporaryDirectory() as build:
    subprocess.run(
        [shutil.which("cmake"), "-G", "Ninja", "-S", str(HERE / "cmake"), "-B", build,
         f"-DNGSolve_DIR={cmake_dir}", f"-DEXPECT_VERSION={VERSION}",
         f"-DEXPECT_MPI={'ON' if HAS_MPI else 'OFF'}",
         f"-DEXPECT_CUDA={'ON' if CUDA else 'OFF'}"],
        check=True)


# --- GPU smoke test: only where an NVIDIA driver and device exist -----------
def gpu_available():
    try:
        cu = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return False
    n = ctypes.c_int(0)
    return cu.cuInit(0) == 0 and cu.cuDeviceGetCount(ctypes.byref(n)) == 0 and n.value > 0


if CUDA and gpu_available():
    import ngsolve.ngscuda  # noqa: F401
    mesh = Mesh(unit_square.GenerateMesh(maxh=0.1))
    fes = H1(mesh, order=2)
    u, v = fes.TnT()
    a = BilinearForm(grad(u) * grad(v) * dx + u * v * dx).Assemble()
    f = LinearForm(x * v * dx).Assemble()
    ref = a.mat.CreateColVector()
    ref.data = a.mat * f.vec
    res = (a.mat.CreateDeviceMatrix() * f.vec.CreateDeviceVector(copy=True)).Evaluate()
    assert Norm(ref - res) <= 1e-10 * Norm(ref)
    print("GPU smoke test passed")
elif CUDA:
    print("no CUDA driver/device: GPU smoke test skipped")

print("ngsolve packaging checks passed")
