#!/usr/bin/env python3
"""
Замеры ЛР12; сырые результаты — report/raw/<эксперимент>.json, графики и таблицы строит analyze.py.

python scripts/benchmark.py            # все эксперименты (около 15 минут)
python scripts/benchmark.py threads    # один процесс, 1–12 потоков (около минуты)
python scripts/benchmark.py configs    # все разбиения p x t <= 12 ядер, тор, привязка (около 14 минут)

Переменная окружения MPIEXEC — путь к mpiexec.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "report" / "raw"
SIZES = "12000x8000,4000x3000,1500x1000"
ROUNDS = 3

# (версия, процессы, потоки, привязка). Привязка omp — I_MPI_PIN_DOMAIN=omp: каждому процессу столько
# логических процессоров, сколько у него потоков; auto — как Intel MPI делает по умолчанию.
SPLITS = [(p, c // p) for c in (1, 2, 4, 6, 12) for p in range(1, c + 1) if c % p == 0]
CONFIGS = (
    [("rows", p, t, "omp") for p, t in SPLITS]
    + [("rows", 9, 1, "omp")]
    + [("torus", p, t, "omp") for p, t in ((1, 1), (4, 1), (4, 3), (9, 1))]
    + [("rows", p, t, "auto") for p, t in ((2, 6), (3, 4), (4, 3), (12, 1))]
    + [("rows", p, None, "auto") for p in (4, 12)]
)


def mpiexec():
    path = os.environ.get("MPIEXEC") or shutil.which("mpiexec")
    if path is None:
        sys.exit(
            "mpiexec не найден: добавьте MPI в PATH или задайте переменную MPIEXEC"
        )
    return path


def run_worker(version, p, t, pin):
    """t = None — OMP_NUM_THREADS не задан: OpenBLAS берёт по потоку на логический процессор."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "I_MPI_PIN_DOMAIN")
    }
    cmd = [mpiexec(), "-n", str(p)]
    if t is not None:
        cmd += ["-genv", "OMP_NUM_THREADS", str(t)]
    if pin == "omp":
        cmd += ["-genv", "I_MPI_PIN_DOMAIN", "omp"]
    cmd += [sys.executable, str(ROOT / "scripts" / "worker.py"), version, SIZES]
    out = subprocess.run(
        cmd, capture_output=True, text=True, check=True, env=env
    ).stdout
    return json.loads(out.strip().splitlines()[-1])


def save(name, data):
    RAW.mkdir(parents=True, exist_ok=True)
    (RAW / f"{name}.json").write_text(json.dumps(data, indent=1), encoding="utf-8")


def threads():
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "threads_bench.py")],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    data = json.loads(out.strip().splitlines()[-1])
    save("threads", data)
    for op, by_t in data["ms"].items():
        print(
            f"threads {op:9s} " + "  ".join(f"{t}:{v:.3g}" for t, v in by_t.items()),
            flush=True,
        )


def configs():
    """Конфигурации перебираются по кругу ROUNDS раз: дрейф скорости машины достаётся всем поровну."""
    rows = []
    for k in range(ROUNDS):
        for version, p, t, pin in CONFIGS:
            row = run_worker(version, p, t, pin)
            row["round"] = k
            rows.append(row)
            save("configs", rows)
            cg = "  ".join(
                f"{s}: {r['cg']['iteration_ms']:.3f}" for s, r in row["sizes"].items()
            )
            print(
                f"round {k} {version:5s} p={p:<2d} t={str(t):4s} pin={pin:4s} threads={row['threads']}  cg ms: {cg}",
                flush=True,
            )


EXPERIMENTS = {"threads": threads, "configs": configs}


def main():
    names = sys.argv[1:] or list(EXPERIMENTS)
    for name in names:
        if name not in EXPERIMENTS:
            sys.exit(f"неизвестный эксперимент {name}; есть: {', '.join(EXPERIMENTS)}")
        EXPERIMENTS[name]()


if __name__ == "__main__":
    main()
