#!/usr/bin/env python3
"""
Часть 1: гибридное умножение матрицы на вектор b = A x (лекция 13, «Преимущество функции dot»).

Строки A делятся между процессами MPI (каждый генерирует свои строки сам), x есть у всех, локальное
произведение A_part @ x считает OpenBLAS в OMP_NUM_THREADS потоков, части b собираются на процессе 0
через Gatherv. При M * N <= 4e6 процесс 0 проверяет результат по всей матрице.

Запуск: mpiexec -n 2 -genv OMP_NUM_THREADS 3 -genv I_MPI_PIN_DOMAIN omp python src/matvec_hybrid.py
        [--M 12000] [--N 8000] [--repeats 20]
"""

import argparse

import numpy as np
from mpi4py import MPI

try:
    import blas_threads
    from mpi_common import auxiliary_arrays_determination
    from synthetic import block, x_true
except ImportError:
    from . import blas_threads
    from .mpi_common import auxiliary_arrays_determination
    from .synthetic import block, x_true

CHECK_LIMIT = 4_000_000


def main():
    parser = argparse.ArgumentParser(
        description="Гибридное умножение матрицы на вектор"
    )
    parser.add_argument("--M", type=int, default=2000)
    parser.add_argument("--N", type=int, default=1500)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank, numprocs = comm.Get_rank(), comm.Get_size()
    M, N = args.M, args.N
    rcounts, displs = auxiliary_arrays_determination(M, numprocs)
    r0, M_part = int(displs[rank]), int(rcounts[rank])
    A_part, _ = block(M, N, (r0, r0 + M_part), (0, N))
    x = x_true(N)
    b = np.empty(M) if rank == 0 else None

    np.dot(A_part, x)
    comm.Barrier()
    t0 = MPI.Wtime()
    for _ in range(args.repeats):
        b_part = np.dot(A_part, x)
    local = MPI.Wtime() - t0
    comm.Gatherv(
        [b_part, M_part, MPI.DOUBLE],
        [b, rcounts, displs, MPI.DOUBLE] if rank == 0 else None,
        root=0,
    )
    worst = comm.reduce(local, op=MPI.MAX, root=0)
    threads = comm.gather(blas_threads.get_threads(), root=0)
    if rank != 0:
        return

    print(
        f"processes = {numprocs}, BLAS threads per process = {threads}, M = {M}, N = {N}"
    )
    print(
        f"A_part @ x: {worst / args.repeats * 1e3:.3f} ms (slowest process, mean of {args.repeats})"
    )
    if M * N <= CHECK_LIMIT:
        A, _ = block(M, N, (0, M), (0, N))
        diff = np.max(np.abs(b - A @ x)) / np.max(np.abs(b))
        print(
            f"max |b - A x| / max |b| = {diff:.2e}  Check with numpy.dot: {'OK' if diff < 1e-12 else 'MISMATCH'}"
        )


if __name__ == "__main__":
    main()
