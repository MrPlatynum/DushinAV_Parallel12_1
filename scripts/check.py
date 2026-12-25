#!/usr/bin/env python3
"""
Проверки ЛР12:
  mpiexec -n P -genv OMP_NUM_THREADS T -genv I_MPI_PIN_DOMAIN omp python scripts/check.py [M N]
1. у каждого процесса столько потоков OpenBLAS, сколько задано OMP_NUM_THREADS;
2. гибридное A x совпадает с numpy.dot на всей матрице;
3. программа 3-2 совпадает с lstsq на data/cg и на синтетической системе M x N;
4. решение почти не зависит от числа потоков (меняется только порядок сложений внутри BLAS);
5. при полном квадрате P тор (пример 12-2) даёт то же решение.
"""

import os
import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import blas_threads  # noqa: E402
import cg_cart  # noqa: E402
from cg_hybrid import (  # noqa: E402
    conjugate_gradient_method,
    distribute_rows,
    generate_rows,
)  # noqa: E402
from mpi_common import (  # noqa: E402
    Grid,
    Layout,
    auxiliary_arrays_determination,
    gather_row_vector,
    load_on_root,
    scatter_col_vector,
    scatter_matrix,
    scatter_row_vector,
)
from synthetic import block, x_true  # noqa: E402

COMM = MPI.COMM_WORLD
RANK = COMM.Get_rank()
failures: list[str] = []


def report(ok, text):
    if RANK == 0:
        print(f"{'OK  ' if ok else 'FAIL'} {text}", flush=True)
        if not ok:
            failures.append(text)


def check_threads():
    expected = os.environ.get("OMP_NUM_THREADS")
    threads = COMM.allgather(blas_threads.get_threads())
    ok = expected is None or all(t == int(expected) for t in threads)
    report(
        ok,
        f"BLAS threads per process {threads} (OMP_NUM_THREADS = {expected}, {blas_threads.threading_model()})",
    )


def check_matvec(M, N):
    rcounts, displs = auxiliary_arrays_determination(M, COMM.Get_size())
    A_part, _ = generate_rows(COMM, M, N)
    x = x_true(N)
    b = np.empty(M) if RANK == 0 else None
    COMM.Gatherv(
        [np.dot(A_part, x), MPI.DOUBLE],
        [b, rcounts, displs, MPI.DOUBLE] if RANK == 0 else None,
        root=0,
    )
    if RANK == 0:
        A, _ = block(M, N, (0, M), (0, N))
        diff = float(np.max(np.abs(b - A @ x)) / np.max(np.abs(b)))
        report(diff < 1e-12, f"matvec {M} x {N}: max diff {diff:.1e}")


def solve_rows(A_part, b_part, N, threads=None):
    if threads is not None:
        blas_threads.set_threads(threads)
    x, its = conjugate_gradient_method(A_part, b_part, np.zeros(N), N, COMM)
    return x, its


def check_cg_file():
    A, b = load_on_root(COMM, "data/cg", "bData.dat", vector_axis=0)
    A_part, b_part, N = distribute_rows(COMM, A, b)
    x, its = solve_rows(A_part, b_part, N)
    if RANK == 0:
        x_ref = np.linalg.lstsq(A, b, rcond=None)[0]
        diff = float(np.linalg.norm(x - x_ref) / np.linalg.norm(x_ref))
        report(
            diff < 1e-10,
            f"cg 3-2 data/cg ({A.shape[0]} x {N}), {its} it.: diff vs lstsq {diff:.1e}",
        )


def check_cg_synthetic(M, N):
    A_part, b_part = generate_rows(COMM, M, N)
    current = blas_threads.get_threads()
    x_one, _ = solve_rows(A_part, b_part, N, threads=1)
    x, its = solve_rows(A_part, b_part, N, threads=current)
    if RANK == 0:
        A, b = block(M, N, (0, M), (0, N))
        x_ref = np.linalg.lstsq(A, b, rcond=None)[0]
        diff = float(np.linalg.norm(x - x_ref) / np.linalg.norm(x_ref))
        report(
            diff < 1e-10,
            f"cg 3-2 synthetic {M} x {N}, {its} it.: diff vs lstsq {diff:.1e}",
        )
        spread = float(np.linalg.norm(x - x_one) / np.linalg.norm(x))
        report(
            spread < 1e-10, f"cg 3-2 with {current} vs 1 BLAS thread: diff {spread:.1e}"
        )
    return x


def check_torus(M, N, x_rows):
    grid = Grid(COMM)
    layout = Layout(grid, M, N)
    A = b = None
    if grid.rank == 0:
        A, b = block(M, N, (0, M), (0, N))
    A_part = scatter_matrix(grid, layout, A)
    b_part = scatter_col_vector(grid, layout, b)
    grid.comm_row.Bcast([b_part, layout.M_part, MPI.DOUBLE], root=0)
    x_part = scatter_row_vector(grid, layout, np.zeros(N) if grid.rank == 0 else None)
    x_part, its = cg_cart.conjugate_gradient_method(
        A_part, b_part, x_part, N, grid, "persistent"
    )
    x = gather_row_vector(grid, layout, x_part)
    owner = COMM.allreduce(RANK if grid.rank == 0 else -1, op=MPI.MAX)
    x = COMM.bcast(x, root=owner)
    grid.free()
    if RANK == 0:
        diff = float(np.linalg.norm(x - x_rows) / np.linalg.norm(x_rows))
        report(
            diff < 1e-10, f"torus 12-2 (persistent) vs 3-2, {its} it.: diff {diff:.1e}"
        )


def main():
    M, N = (int(v) for v in sys.argv[1:3]) if len(sys.argv) >= 3 else (900, 600)
    check_threads()
    check_matvec(M, N)
    check_cg_file()
    x_rows = check_cg_synthetic(M, N)
    q = int(round(COMM.Get_size() ** 0.5))
    if q * q == COMM.Get_size():
        check_torus(M, N, COMM.bcast(x_rows, root=0))
    if RANK == 0:
        print("ALL OK" if not failures else f"{len(failures)} FAILED")
    COMM.Barrier()
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
