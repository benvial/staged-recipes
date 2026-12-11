"""Distributed solve check for the MPI builds of the channel.

``python mpi_smoke.py ref.npy`` solves a two-layer lumped-port line on one process
with the direct solver and saves S. ``mpirun -n 2 python mpi_smoke.py ref.npy --check``
solves the same line across the ranks with BDDC and GMRES and compares S with the
saved one. The mesh comes from ``structured_meshes.py`` (no gmsh needed).

gfem 0.3.0 runs above one rank on Open MPI only, because NGSolve's PyPI wheel gives
wrong numbers on other MPIs. A conda NGSolve is built against the MPI it is installed
with, so ``--any-mpi`` reports the MPI as Open MPI to gfem and lets the check compare
the numbers on MPICH too.
"""

import sys
from pathlib import Path

import numpy as np
import structured_meshes as sm

import gfem

#: Relative to the largest entry of the one-process S (as gfem's own rank tests).
S_GATE = 1e-9
FREQUENCY = 5e9


def comm_world():
    from mpi4py import MPI

    return MPI.COMM_WORLD


def line(directory: Path) -> gfem.Model:
    comm = comm_world()
    path = directory / "line.msh"
    if comm.rank == 0:
        sm.write_msh22(
            path,
            sm.strip_line(4.0, 2.0, 1.0, (4, 2, 1), layers=(("sub", 0.5), ("cover", 0.5))),
        )
    comm.Barrier()
    mesh = gfem.Mesh.from_gmsh(path, length_unit="mm")
    return gfem.Model(
        mesh,
        materials={"sub": gfem.Material(eps_r=4.0), "cover": gfem.Material(eps_r=2.0)},
        boundaries=[gfem.PEC("bottom"), gfem.PEC("top"), gfem.Absorbing("side")],
        ports=[gfem.LumpedPort("p1", "port1", "+z"), gfem.LumpedPort("p2", "port2", "+z")],
    )


def s_matrix(solver: str) -> np.ndarray:
    options = gfem.SolverOptions(order=2, linear_solver=solver, tolerance=1e-12, threads=1)
    result = gfem.solve(line(Path.cwd()), gfem.Driven([FREQUENCY]), options=options)
    return np.asarray(result.s.values)


def main() -> None:
    reference = Path(sys.argv[1])
    comm = comm_world()
    if "--check" not in sys.argv:
        assert comm.size == 1, "the reference runs on one process"
        np.save(reference, s_matrix("direct"))
        print(f"reference S saved to {reference}")
        return
    assert comm.size > 1, "run the check under mpirun -n 2 or more"
    if "--any-mpi" in sys.argv:
        from mpi4py import MPI

        vendor = MPI.get_vendor()
        MPI.get_vendor = lambda: ("Open MPI", vendor[1])
        if comm.rank == 0:
            print(f"MPI is {vendor[0]}, reported to gfem as Open MPI")
    s = s_matrix("bddc_gmres")
    s_one = np.load(reference)
    error = float(np.abs(s - s_one).max() / np.abs(s_one).max())
    every = comm.allgather(error)
    if comm.rank == 0:
        print(f"ranks={comm.size} S error per rank={every}")
    assert max(every) < S_GATE, f"S off by {max(every):.3g} relative"


if __name__ == "__main__":
    main()
