#!/usr/bin/env python3
"""
Часть 4, п. 1: влияние числа потоков OpenBLAS на один процесс (python scripts/threads_bench.py, около минуты).

Операции разной природы:
  dgemm      — A @ B, 2000 x 2000: ограничено счётом;
  matvec_L   — A @ x, 12000 x 8000 (768 МБ): ограничено памятью;
  matvec_S   — A @ x, 1500 x 1000 (12 МБ): помещается в кэш L3;
  cg_L, cg_S — итерация программы 3-2 на тех же матрицах.
Число потоков меняется без перезапуска (blas_threads.set_threads) и перебирается по кругу ROUNDS раз,
чтобы колебания частоты процессора доставались всем значениям поровну. Результат — JSON в stdout.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import blas_threads  # noqa: E402
from cg_hybrid import conjugate_gradient_method  # noqa: E402
from synthetic import block  # noqa: E402

THREADS = (1, 2, 3, 4, 6, 8, 12)
ROUNDS = 5
TARGET_SECONDS = 0.15


def timed(func, target=TARGET_SECONDS):
    func()
    k, t0 = 0, time.perf_counter()
    while True:
        func()
        k += 1
        elapsed = time.perf_counter() - t0
        if elapsed >= target:
            return elapsed / k


def main():
    comm = MPI.COMM_SELF
    rng = np.random.default_rng(0)
    G = rng.standard_normal((2000, 2000))
    A_L, b_L = block(12000, 8000, (0, 12000), (0, 8000))
    A_S, b_S = block(1500, 1000, (0, 1500), (0, 1000))
    x_L, x_S = np.ones(8000), np.ones(1000)

    def cg(A, b, iterations):
        def run():
            conjugate_gradient_method(
                A, b, np.zeros(A.shape[1]), A.shape[1], comm, maxiter=iterations
            )

        return run

    ops = {
        "dgemm": (lambda: G @ G, 1),
        "matvec_L": (lambda: A_L @ x_L, 1),
        "matvec_S": (lambda: A_S @ x_S, 1),
        "cg_L": (cg(A_L, b_L, 4), 4),
        "cg_S": (cg(A_S, b_S, 50), 50),
    }
    samples = {op: {t: [] for t in THREADS} for op in ops}
    for _ in range(ROUNDS):
        for t in THREADS:
            blas_threads.set_threads(t)
            assert blas_threads.get_threads() == t
            for op, (func, per_call) in ops.items():
                samples[op][t].append(timed(func) / per_call)
    result = {
        "model": blas_threads.threading_model(),
        "threads": list(THREADS),
        "ms": {
            op: {str(t): 1e3 * float(np.median(v)) for t, v in by_t.items()}
            for op, by_t in samples.items()
        },
        "ms_min": {
            op: {str(t): 1e3 * float(np.min(v)) for t, v in by_t.items()}
            for op, by_t in samples.items()
        },
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
