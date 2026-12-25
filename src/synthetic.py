"""
Генерация больших систем по частям: каждый процесс сам создаёт свой кусок матрицы (как в ЛР4),
поэтому замеры не упираются в чтение файла и рассылку с процесса 0.

Строки генерируются пачками по CHUNK, у каждой пачки свой генератор случайных чисел. Поэтому любой
прямоугольный кусок матрицы одинаков при любом разбиении — по строкам или на блоки.
"""

import numpy as np

CHUNK = 512


def x_true(N):
    return np.sin(2 * np.pi * np.arange(N) / N)


def block(M, N, rows, cols, seed=42, noise=0.01):
    """
    Блок A[rows, cols] и b[rows], где b = A x_true + шум. rows и cols — пары (начало, конец).
    Для b нужны строки целиком, поэтому генерируется вся ширина строк, а сохраняются только нужные столбцы.
    """
    r0, r1 = rows
    c0, c1 = cols
    A_block = np.empty((r1 - r0, c1 - c0))
    b_rows = np.empty(r1 - r0)
    xt = x_true(N)
    for c in range(r0 // CHUNK, -(-r1 // CHUNK)):
        start = c * CHUNK
        rng = np.random.default_rng([seed, c])
        chunk = rng.standard_normal((min(CHUNK, M - start), N))
        shift = noise * np.sqrt(N) * rng.standard_normal(chunk.shape[0])
        lo, hi = max(r0, start) - start, min(r1, start + chunk.shape[0]) - start
        dst = slice(start + lo - r0, start + hi - r0)
        A_block[dst] = chunk[lo:hi, c0:c1]
        b_rows[dst] = chunk[lo:hi] @ xt + shift[lo:hi]
    return A_block, b_rows
