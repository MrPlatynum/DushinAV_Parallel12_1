#!/usr/bin/env python3
"""
Метод сопряжённых градиентов для A^T A x = A^T b на торе (ЛР6) с асинхронными суммами (часть 4,
пример 12-2 из лекции 12).

Матрица разбита на блоки по сетке q x q. Части векторов длины N (x, p, r, q) хранятся у всех процессов своего
столбца сетки, части векторов длины M (b, A x, A p) — у всех процессов своей строки. Суммы вдоль строк и
столбцов (--sums):
  sendrecv   — кольцо Sendrecv_replace, как в ЛР6;
  isend      — кольцо Isend/Irecv + Waitall на каждом шаге;
  persistent — кольцо на отложенных запросах Send_init/Recv_init + Startall (лекция 12);
  direct     — отложенные запросы сразу ко всем процессам строки/столбца, один Startall на сумму;
  allreduce  — Allreduce в коммуникаторах строк и столбцов.
Запуск: mpiexec -n 4 python src/cg_cart.py [--sums persistent] [--data-dir data/cg] [--tol 0] [--maxiter N]
"""

import argparse

import numpy as np
from mpi4py import MPI

try:
    from async_sums import DirectSum, IsendRingSum, PersistentRingSum
    from mpi_common import (
        CollectiveSum,
        CommTimer,
        Grid,
        Layout,
        RingSum,
        broadcast_sizes,
        gather_row_vector,
        load_on_root,
        scatter_col_vector,
        scatter_matrix,
        scatter_row_vector,
        should_stop,
        write_vector,
    )
except ImportError:
    from .async_sums import DirectSum, IsendRingSum, PersistentRingSum
    from .mpi_common import (
        CollectiveSum,
        CommTimer,
        Grid,
        Layout,
        RingSum,
        broadcast_sizes,
        gather_row_vector,
        load_on_root,
        scatter_col_vector,
        scatter_matrix,
        scatter_row_vector,
        should_stop,
        write_vector,
    )

__all__ = ["SUMS", "conjugate_gradient_method", "solve", "main"]

SUMS = ("sendrecv", "isend", "persistent", "direct", "allreduce")
TAG_ROW, TAG_COL = 1, 2


def _iterate(A_part, b_part, x_part, sum_row, sum_col, tol, maxiter):
    x_part = x_part.copy()
    p_part = np.zeros(A_part.shape[1])
    q_part = np.zeros(A_part.shape[1])
    pq = rr0 = 0.0
    s = 1
    while s <= maxiter:
        if s == 1:
            Ax_part = sum_row(np.dot(A_part, x_part))
            r_part = sum_col(np.dot(A_part.T, Ax_part - b_part))
        else:
            r_part -= q_part / pq
        rr = sum_row(np.dot(r_part, r_part))[0]
        if s == 1:
            rr0 = rr
        if should_stop(rr, rr0, tol):
            break
        p_part += r_part / rr
        Ap_part = sum_row(np.dot(A_part, p_part))
        q_part = sum_col(np.dot(A_part.T, Ap_part))
        pq = sum_row(np.dot(p_part, q_part))[0]
        x_part -= p_part / pq
        s += 1
    return x_part, s - 1


def make_sums(grid, method, timer):
    """Пара (сумма вдоль строки сетки, сумма вдоль столбца) для выбранного способа."""
    cart = grid.comm
    row_ring = (grid.neighbour_left, grid.neighbour_right, grid.col, grid.num_col)
    col_ring = (grid.neighbour_up, grid.neighbour_down, grid.row, grid.num_row)
    if method == "sendrecv":
        return RingSum(cart, *row_ring, timer), RingSum(cart, *col_ring, timer)
    if method == "isend":
        return (
            IsendRingSum(cart, *row_ring, timer, TAG_ROW),
            IsendRingSum(cart, *col_ring, timer, TAG_COL),
        )
    if method == "persistent":
        return (
            PersistentRingSum(cart, *row_ring, timer, TAG_ROW),
            PersistentRingSum(cart, *col_ring, timer, TAG_COL),
        )
    if method == "direct":
        return (
            DirectSum(cart, 1, grid.col, grid.num_col, timer, TAG_ROW),
            DirectSum(cart, 0, grid.row, grid.num_row, timer, TAG_COL),
        )
    if method == "allreduce":
        return CollectiveSum(grid.comm_row, timer), CollectiveSum(grid.comm_col, timer)
    raise ValueError(f"неизвестный способ суммирования: {method}")


def conjugate_gradient_method(
    A_part,
    b_part,
    x_part,
    N,
    grid,
    method="sendrecv",
    tol=0.0,
    maxiter=None,
    timer=None,
):
    """
    b_part нужен всем процессам строки сетки, x_part — всем процессам столбца. Возвращает (x_part, число
    итераций); x_part получается одинаковым у всех процессов столбца. Отложенные запросы создаются при
    первой сумме каждой длины и освобождаются в конце.
    """
    timer = timer or CommTimer()
    maxiter = N if maxiter is None else maxiter
    sum_row, sum_col = make_sums(grid, method, timer)
    try:
        return _iterate(A_part, b_part, x_part, sum_row, sum_col, tol, maxiter)
    finally:
        for s in (sum_row, sum_col):
            if hasattr(s, "free"):
                s.free()


def solve(grid, A=None, b=None, method="sendrecv", tol=0.0, maxiter=None):
    """A и b нужны только на процессе 0 топологии; x возвращается только на нём. Результат: (x, info)."""
    comm = grid.comm
    M, N = broadcast_sizes(comm, None if A is None else A.shape)
    layout = Layout(grid, M, N)
    A_part = scatter_matrix(grid, layout, A)
    b_part = scatter_col_vector(grid, layout, b)
    grid.comm_row.Bcast([b_part, layout.M_part, MPI.DOUBLE], root=0)
    x0 = np.zeros(N, dtype=np.float64) if grid.rank == 0 else None
    x_part = scatter_row_vector(grid, layout, x0)

    timer = CommTimer()
    comm.Barrier()
    t0 = MPI.Wtime()
    x_part, iterations = conjugate_gradient_method(
        A_part, b_part, x_part, N, grid, method, tol, maxiter, timer
    )
    loop = MPI.Wtime() - t0
    x = gather_row_vector(grid, layout, x_part)
    return x, {"iterations": iterations, "loop": loop, "comm": timer.total}


def main():
    parser = argparse.ArgumentParser(
        description="Метод сопряжённых градиентов на торе с асинхронными суммами"
    )
    parser.add_argument("--sums", choices=SUMS, default="persistent")
    parser.add_argument(
        "--data-dir", default="data/cg", help="каталог с in.dat, AData.dat, bData.dat"
    )
    parser.add_argument("--output", default="Results_cg_cart.dat")
    parser.add_argument(
        "--tol",
        type=float,
        default=0.0,
        help="остановка при ||r|| < tol * ||r0||; 0 — до N итераций",
    )
    parser.add_argument("--maxiter", type=int, default=None, help="по умолчанию N")
    args = parser.parse_args()
    if args.tol < 0:
        parser.error("tol должен быть неотрицательным")

    grid = Grid(MPI.COMM_WORLD)
    comm = grid.comm
    A, b = load_on_root(comm, args.data_dir, "bData.dat", vector_axis=0)
    x, info = solve(grid, A, b, args.sums, args.tol, args.maxiter)
    loop = comm.reduce(info["loop"], op=MPI.MAX, root=0)
    comm_time = comm.reduce(info["comm"], op=MPI.MAX, root=0)
    iterations = comm.gather(info["iterations"], root=0)
    grid.free()
    if grid.rank != 0:
        return

    x_ref = np.linalg.lstsq(A, b, rcond=None)[0]
    diff = np.linalg.norm(x - x_ref) / np.linalg.norm(x_ref)
    residual = np.linalg.norm(A @ x - b) / np.linalg.norm(b)
    write_vector(args.output, x)
    M, N = A.shape
    print(
        f"M = {M}, N = {N}, processes = {MPI.COMM_WORLD.Get_size()} "
        f"(torus {grid.num_row}x{grid.num_col}), sums: {args.sums}"
    )
    print(
        f"Iterations: {iterations[0]} (same on all processes: {len(set(iterations)) == 1})"
    )
    print(f"CG loop time: {loop:.6f} seconds (communication: {comm_time:.6f} s)")
    print(f"||Ax - b|| / ||b|| = {residual:.6e}")
    print(f"||x - x_ref|| / ||x_ref|| = {diff:.3e}  (x_ref = numpy lstsq(A, b))")
    if args.tol == 0.0:
        print(f"Check with numpy: {'OK' if diff < 1e-6 else 'MISMATCH'}")
    print(f"Result written to {args.output}")


if __name__ == "__main__":
    main()
