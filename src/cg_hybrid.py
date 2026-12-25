#!/usr/bin/env python3
"""
Часть 2: метод сопряжённых градиентов для A^T A x = A^T b, программа 3-2 (лекция 3) в гибридном режиме
(лекция 13). Матрица разбита по строкам между процессами MPI, векторы длины N есть у всех целиком, за итерацию
один Allreduce. Внутри процесса A_part.T @ (A_part @ p) считает OpenBLAS в OMP_NUM_THREADS потоков — сама
программа от чистой MPI-версии не отличается, меняется только запуск.

Запуск:
  mpiexec -n 4 -genv OMP_NUM_THREADS 1 python src/cg_hybrid.py                  # чистый MPI
  mpiexec -n 1 -genv OMP_NUM_THREADS 6 python src/cg_hybrid.py                  # один процесс, 6 потоков
  mpiexec -n 2 -genv OMP_NUM_THREADS 3 -genv I_MPI_PIN_DOMAIN omp python src/cg_hybrid.py --M 12000 --N 8000
С --M и --N система генерируется по частям на процессах (synthetic.py), иначе читается из --data-dir.
"""

import argparse

import numpy as np
from mpi4py import MPI

try:
    import blas_threads
    from mpi_common import (
        CommTimer,
        auxiliary_arrays_determination,
        load_on_root,
        should_stop,
        write_vector,
    )
    from synthetic import block
except ImportError:
    from . import blas_threads
    from .mpi_common import (
        CommTimer,
        auxiliary_arrays_determination,
        load_on_root,
        should_stop,
        write_vector,
    )
    from .synthetic import block

__all__ = ["conjugate_gradient_method", "distribute_rows", "generate_rows", "main"]


def conjugate_gradient_method(
    A_part, b_part, x, N, comm, tol=0.0, maxiter=None, timer=None
):
    """Пример 3-2 из лекции 13. Возвращает x и число сделанных итераций."""
    timer = timer or CommTimer()
    maxiter = N if maxiter is None else maxiter
    x = x.copy()
    p = np.zeros(N, dtype=np.float64)
    r = np.empty(N, dtype=np.float64)
    q = np.empty(N, dtype=np.float64)
    pq = rr0 = 0.0
    s = 1
    while s <= maxiter:
        if s == 1:
            r_temp = np.dot(A_part.T, np.dot(A_part, x) - b_part)
            timer(
                comm.Allreduce, [r_temp, N, MPI.DOUBLE], [r, N, MPI.DOUBLE], op=MPI.SUM
            )
        else:
            r -= q / pq
        rr = np.dot(r, r)
        if s == 1:
            rr0 = rr
        # В лекции цикл идёт ровно N итераций; после сходимости r = 0, и p + r / (r, r) даёт деление на ноль.
        if should_stop(rr, rr0, tol):
            break
        p += r / rr
        q_temp = np.dot(A_part.T, np.dot(A_part, p))
        timer(comm.Allreduce, [q_temp, N, MPI.DOUBLE], [q, N, MPI.DOUBLE], op=MPI.SUM)
        pq = np.dot(p, q)
        x -= p / pq
        s += 1
    return x, s - 1


def distribute_rows(comm, A, b):
    rank, numprocs = comm.Get_rank(), comm.Get_size()
    sizes = np.zeros(2, dtype=np.int64)
    if rank == 0:
        sizes[:] = A.shape
    comm.Bcast(sizes, root=0)
    M, N = int(sizes[0]), int(sizes[1])
    rcounts, displs = auxiliary_arrays_determination(M, numprocs)
    M_part = int(rcounts[rank])
    A_part = np.empty((M_part, N))
    b_part = np.empty(M_part)
    comm.Scatterv(
        [A, rcounts * N, displs * N, MPI.DOUBLE] if rank == 0 else None,
        [A_part, M_part * N, MPI.DOUBLE],
        root=0,
    )
    comm.Scatterv(
        [b, rcounts, displs, MPI.DOUBLE] if rank == 0 else None,
        [b_part, M_part, MPI.DOUBLE],
        root=0,
    )
    return A_part, b_part, N


def generate_rows(comm, M, N):
    rcounts, displs = auxiliary_arrays_determination(M, comm.Get_size())
    r0 = int(displs[comm.Get_rank()])
    return block(M, N, (r0, r0 + int(rcounts[comm.Get_rank()])), (0, N))


def threads_report(comm):
    threads = comm.gather(blas_threads.get_threads(), root=0)
    return threads, blas_threads.threading_model()


def main():
    parser = argparse.ArgumentParser(
        description="Гибридный МСГ (программа 3-2, MPI + потоки BLAS)"
    )
    parser.add_argument("--data-dir", default="data/cg")
    parser.add_argument(
        "--M", type=int, help="размер синтетической системы (вместо --data-dir)"
    )
    parser.add_argument("--N", type=int)
    parser.add_argument("--tol", type=float, default=0.0)
    parser.add_argument("--maxiter", type=int, default=None)
    parser.add_argument("--output", default="Results_cg_hybrid.dat")
    args = parser.parse_args()
    if (args.M is None) != (args.N is None):
        parser.error("--M и --N задаются вместе")

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    synthetic = args.M is not None
    if synthetic:
        A = b = None
        A_part, b_part = generate_rows(comm, args.M, args.N)
        N = args.N
    else:
        A, b = load_on_root(comm, args.data_dir, "bData.dat", vector_axis=0)
        A_part, b_part, N = distribute_rows(comm, A, b)

    timer = CommTimer()
    comm.Barrier()
    t0 = MPI.Wtime()
    x, iterations = conjugate_gradient_method(
        A_part, b_part, np.zeros(N), N, comm, args.tol, args.maxiter, timer
    )
    loop = comm.reduce(MPI.Wtime() - t0, op=MPI.MAX, root=0)
    comm_time = comm.reduce(timer.total, op=MPI.MAX, root=0)
    threads, model = threads_report(comm)
    if rank != 0:
        return

    M = args.M if synthetic else A.shape[0]
    print(
        f"processes = {comm.Get_size()}, BLAS threads per process = {threads} ({model}), "
        f"M = {M}, N = {N}"
    )
    print(f"Iterations: {iterations}, CG loop time: {loop:.6f} s "
          f"({loop / max(iterations, 1) * 1e3:.3f} ms per iteration, Allreduce {comm_time:.6f} s)")  # fmt: skip
    write_vector(args.output, x)
    if not synthetic:
        x_ref = np.linalg.lstsq(A, b, rcond=None)[0]
        diff = np.linalg.norm(x - x_ref) / np.linalg.norm(x_ref)
        print(f"||x - x_ref|| / ||x_ref|| = {diff:.3e}  (x_ref = numpy lstsq(A, b))")
        if args.tol == 0.0:
            print(f"Check with numpy: {'OK' if diff < 1e-6 else 'MISMATCH'}")
    print(f"Result written to {args.output}")


if __name__ == "__main__":
    main()
