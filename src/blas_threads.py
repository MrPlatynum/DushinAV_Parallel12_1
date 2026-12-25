"""
Число потоков, которыми numpy считает dot (лекция 13: «OpenMP внутри dot»).

numpy из pip собран с OpenBLAS (scipy-openblas). Его потоки — собственные потоки Windows, а не OpenMP,
но число потоков он берёт из OMP_NUM_THREADS (или OPENBLAS_NUM_THREADS) при загрузке numpy, а без них —
по числу логических процессоров. Здесь это число можно прочитать и поменять без перезапуска.
"""

import ctypes
import glob
import os

import numpy as np

__all__ = ["available", "get_threads", "set_threads", "threading_model"]

_MODELS = {0: "sequential", 1: "pthreads", 2: "openmp"}


def _load():
    libs = os.path.join(os.path.dirname(np.__file__) + ".libs", "*openblas*")
    for path in glob.glob(libs):
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for suffix in ("64_", ""):
            get = getattr(lib, f"scipy_openblas_get_num_threads{suffix}", None)
            if get is not None:
                get.restype = ctypes.c_int
                put = getattr(lib, f"scipy_openblas_set_num_threads{suffix}")
                put.argtypes = [ctypes.c_int]
                model = getattr(lib, f"scipy_openblas_get_parallel{suffix}")
                model.restype = ctypes.c_int
                return get, put, model
    return None


_API = _load()


def available():
    return _API is not None


def get_threads():
    return _API[0]() if _API else None


def set_threads(n):
    if _API is None:
        raise RuntimeError(
            "OpenBLAS из numpy не найден: число потоков задаётся только OMP_NUM_THREADS"
        )
    _API[1](int(n))


def threading_model():
    return _MODELS.get(_API[2](), "unknown") if _API else None
