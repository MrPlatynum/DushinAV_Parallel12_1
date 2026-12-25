#!/usr/bin/env python3
"""
Один запуск замера (вызывается из benchmark.py):
  mpiexec -n P -genv OMP_NUM_THREADS T [-genv I_MPI_PIN_DOMAIN omp] python scripts/worker.py VERSION SIZES
VERSION: rows — программа 3-2 (cg_hybrid.py), torus — тор с отложенными запросами (cg_cart.py, пример 12-2).
SIZES: список MxN через запятую. Результат — одна строка JSON на процессе 0.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import blas_threads  # noqa: E402
import cg_cart  # noqa: E402
from cg_hybrid import conjugate_gradient_method, generate_rows  # noqa: E402
from mpi_common import (  # noqa: E402
    CommTimer,
    Grid,
    Layout,
    auxiliary_arrays_determination,
)  # noqa: E402
from synthetic import block  # noqa: E402

COMM = MPI.COMM_WORLD
TARGET_SECONDS = 0.4
REPEATS = 5


def worst(value):
    return COMM.allreduce(value, op=MPI.MAX)


def measure(run, max_iterations):
    """run(k) -> (iterations, comm_time). Медиана по REPEATS повторам; время повтора — максимум по процессам."""
    run(2)
    COMM.Barrier()
    t0 = MPI.Wtime()
    its, _ = run(3)
    per_iteration = worst(MPI.Wtime() - t0) / its
    k = int(min(max(TARGET_SECONDS / per_iteration, 3), max_iterations))
    times, comms = [], []
    for _ in range(REPEATS):
        COMM.Barrier()
        t0 = MPI.Wtime()
        its, comm_time = run(k)
        times.append(worst(MPI.Wtime() - t0) / its)
        comms.append(worst(comm_time) / its)
    return {
        "iteration_ms": 1e3 * float(np.median(times)),
        "iteration_ms_min": 1e3 * float(np.min(times)),
        "comm_ms": 1e3 * float(np.median(comms)),
        "iterations": k,
    }


def rows_size(M, N):
    A_part, b_part = generate_rows(COMM, M, N)
    x0 = np.zeros(N)

    def run(k):
        timer = CommTimer()
        _, its = conjugate_gradient_method(
            A_part, b_part, x0, N, COMM, maxiter=k, timer=timer
        )
        return its, timer.total

    result = {"cg": measure(run, N // 2)}

    def matvec(k):
        for _ in range(k):
            np.dot(A_part, x0)
        return k, 0.0

    result["matvec"] = measure(matvec, 10_000)
    return result


def torus_size(M, N, grid):
    layout = Layout(grid, M, N)
    rcounts_M, displs_M = auxiliary_arrays_determination(M, grid.num_row)
    rcounts_N, displs_N = auxiliary_arrays_determination(N, grid.num_col)
    i, j = grid.row, grid.col
    A_part, b_part = block(
        M,
        N,
        (displs_M[i], displs_M[i] + rcounts_M[i]),
        (displs_N[j], displs_N[j] + rcounts_N[j]),
    )
    x0 = np.zeros(layout.N_part)

    def run(k):
        timer = CommTimer()
        _, its = cg_cart.conjugate_gradient_method(
            A_part, b_part, x0, N, grid, "persistent", maxiter=k, timer=timer
        )
        return its, timer.total

    return {"cg": measure(run, N // 2)}


def main():
    version = sys.argv[1]
    sizes = [tuple(map(int, s.split("x"))) for s in sys.argv[2].split(",")]
    threads = COMM.gather(blas_threads.get_threads(), root=0)
    grid = Grid(COMM) if version == "torus" else None
    row = {
        "version": version,
        "p": COMM.Get_size(),
        "omp": os.environ.get("OMP_NUM_THREADS", "unset"),
        "pin": os.environ.get("I_MPI_PIN_DOMAIN", "auto"),
        "threads": threads,
        "sizes": {},
    }
    for M, N in sizes:
        key = f"{M}x{N}"
        row["sizes"][key] = rows_size(M, N) if grid is None else torus_size(M, N, grid)
    if grid is not None:
        grid.free()
    if COMM.Get_rank() == 0:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
