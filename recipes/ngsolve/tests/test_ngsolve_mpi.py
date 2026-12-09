"""Run with: mpiexec -n 3 python tests/test_ngsolve_mpi.py   (MPI variants only)

netgen gives rank 0 no elements and splits the mesh over ranks 1..n-1 with METIS,
so 3 ranks are the fewest that exercise METIS and cross-rank coupling.
"""
from mpi4py import MPI
import netgen.meshing
from netgen.geom2d import unit_square
from ngsolve import (H1, BilinearForm, GridFunction, Integrate, LinearForm, Mesh,
                     Preconditioner, dx, grad, x, y)
from ngsolve.krylovspace import CGSolver

comm = MPI.COMM_WORLD
assert comm.size >= 3, "run with mpiexec -n 3"
TOL = 1e-9
exact = x * (1 - x) * y * (1 - y)
rhs = 2 * (x * (1 - x) + y * (1 - y))


def l2(mesh, cf):
    return abs(Integrate(cf * cf, mesh)) ** 0.5  # Integrate sums over ranks


def assembled(fes, pre=None):
    u, v = fes.TnT()
    a = BilinearForm(grad(u) * grad(v) * dx, symmetric=False)  # HYPRE needs full storage
    p = Preconditioner(a, pre) if pre else None
    f = LinearForm(rhs * v * dx)
    a.Assemble()
    f.Assemble()
    return a, f, p


# 1. serial MUMPS on a rank-local mesh (MPI initialised by mpi4py)
local = Mesh(unit_square.GenerateMesh(maxh=0.3))
assert local.comm.size == 1
fes = H1(local, order=4, dirichlet=".*")
a, f, _ = assembled(fes)
g = GridFunction(fes)
g.vec.data = a.mat.Inverse(fes.FreeDofs(), inverse="mumps") * f.vec
assert l2(local, g - exact) < TOL

# 2. distributed mesh: rank 0 meshes, METIS partitions, workers receive
if comm.rank == 0:
    ngmesh = unit_square.GenerateMesh(maxh=0.1).Distribute(comm)
else:
    ngmesh = netgen.meshing.Mesh.Receive(comm)
mesh = Mesh(ngmesh)
assert mesh.comm.size == comm.size

fes = H1(mesh, order=4, dirichlet=".*")
a, f, _ = assembled(fes)
for inverse in ("mumps", "masterinverse"):
    g = GridFunction(fes)
    g.vec.data = a.mat.Inverse(fes.FreeDofs(), inverse=inverse) * f.vec
    err = l2(mesh, g - exact)
    assert err < TOL, (inverse, err)

# 3. HYPRE BoomerAMG-preconditioned CG against distributed MUMPS (order 1)
fes1 = H1(mesh, order=1, dirichlet=".*")
a1, f1, pre = assembled(fes1, pre="hypre")
g_cg, g_lu = GridFunction(fes1), GridFunction(fes1)
g_cg.vec.data = CGSolver(a1.mat, pre.mat, tol=1e-12, maxiter=200) * f1.vec
g_lu.vec.data = a1.mat.Inverse(fes1.FreeDofs(), inverse="mumps") * f1.vec
assert l2(mesh, g_cg - g_lu) < 1e-6 * l2(mesh, g_lu)

if comm.rank == 0:
    print(f"ngsolve MPI checks passed on {comm.size} ranks")
