#!/usr/bin/env python3
"""
Таблицы report/*.csv и графики report/*.png по report/raw/*.json (python scripts/analyze.py).
Время конфигурации — лучший из кругов замера (посторонняя нагрузка может только замедлить);
S и E — относительно 1 процесса с 1 потоком.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "report" / "raw"
OUT = ROOT / "report"
SIZE_NAMES = {"12000x8000": "L: 12000 x 8000, 768 МБ", "4000x3000": "M: 4000 x 3000, 96 МБ",
              "1500x1000": "S: 1500 x 1000, 12 МБ"}  # fmt: skip
OPS = {"dgemm": "A @ B, 2000 x 2000 (счёт)", "matvec_L": "A @ x, L (память)", "matvec_S": "A @ x, S (кэш)",
       "cg_L": "итерация МСГ, L", "cg_S": "итерация МСГ, S"}  # fmt: skip


def write_csv(name, header, rows):
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def threads():
    data = json.loads((RAW / "threads.json").read_text(encoding="utf-8"))
    ts = data["threads"]
    rows = []
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for op, label in OPS.items():
        ms = [data["ms"][op][str(t)] for t in ts]
        speedup = [ms[0] / v for v in ms]
        rows.append(
            [op]
            + [f"{v:.4g}" for v in ms]
            + [f"{max(speedup):.2f}", ts[int(np.argmax(speedup))]]
        )
        ax.plot(ts, speedup, "o-", label=label)
    ax.plot(ts, ts, ":", color="grey", label="линейное")
    ax.set_ylim(0, 6)
    ax.set_xlabel("потоков OpenBLAS в одном процессе")
    ax.set_ylabel("ускорение относительно 1 потока")
    ax.set_xticks(ts)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Один процесс: влияние числа потоков")
    fig.tight_layout()
    fig.savefig(OUT / "threads.png", dpi=130)
    plt.close(fig)
    write_csv(
        "threads",
        ["op"] + [f"ms_t{t}" for t in ts] + ["best_speedup", "best_threads"],
        rows,
    )


def load_configs():
    rows = json.loads((RAW / "configs.json").read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for row in rows:
        t = None if row["omp"] == "unset" else int(row["omp"])
        groups[(row["version"], row["p"], t, row["pin"])].append(row)
    table = {}
    for key, runs in groups.items():
        table[key] = {}
        for size in runs[0]["sizes"]:
            entry = {}
            for op in runs[0]["sizes"][size]:
                values = [r["sizes"][size][op]["iteration_ms"] for r in runs]
                comms = [r["sizes"][size][op]["comm_ms"] for r in runs]
                entry[op] = {"ms": float(np.min(values)), "spread": float(np.max(values) / np.min(values) - 1),
                             "comm": float(comms[int(np.argmin(values))])}  # fmt: skip
            table[key][size] = entry
        table[key]["threads"] = runs[0]["threads"]
    return table


def configs(table):
    sizes = list(SIZE_NAMES)
    base = {s: table[("rows", 1, 1, "omp")][s]["cg"]["ms"] for s in sizes}
    splits = sorted(
        k for k in table if k[0] == "rows" and k[3] == "omp" and k[2] is not None
    )
    rows = []
    for _, p, t, _ in splits:
        line = [p * t, p, t]
        for s in sizes:
            e = table[("rows", p, t, "omp")][s]
            S = base[s] / e["cg"]["ms"]
            line += [f"{e['cg']['ms']:.4g}", f"{S:.2f}", f"{S / (p * t):.2f}", f"{e['cg']['comm'] / e['cg']['ms']:.2f}",
                     f"{e['cg']['spread']:.2f}", f"{e['matvec']['ms']:.4g}"]  # fmt: skip
        rows.append(line)
    header = ["cores", "p", "t"]
    for s in sizes:
        k = s.split("x")[0]
        header += [
            f"cg_ms_{k}",
            f"S_{k}",
            f"E_{k}",
            f"comm_share_{k}",
            f"spread_{k}",
            f"matvec_ms_{k}",
        ]
    write_csv("configs", header, rows)

    cores = sorted({p * t for _, p, t, _ in splits})
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for col, s in enumerate(sizes):
        series = {
            "чистый MPI (t = 1)": [
                (c, table[("rows", c, 1, "omp")][s]["cg"]["ms"])
                for c in cores
                if ("rows", c, 1, "omp") in table
            ],
            "один процесс (p = 1)": [
                (c, table[("rows", 1, c, "omp")][s]["cg"]["ms"])
                for c in cores
                if ("rows", 1, c, "omp") in table
            ],
        }
        best = []
        for c in cores:
            options = [
                (table[("rows", p, t, "omp")][s]["cg"]["ms"], p, t)
                for _, p, t, _ in splits
                if p * t == c
            ]
            best.append(min(options))
        series["лучшее разбиение p x t"] = [(c, b[0]) for c, b in zip(cores, best)]
        for label, points in series.items():
            xs, ys = zip(*points)
            axes[0, col].plot(xs, ys, "o-", label=label)
            axes[1, col].plot(
                xs, [base[s] / y / x for x, y in points], "o-", label=label
            )
        for c, (ms, p, t) in zip(cores, best):
            axes[0, col].annotate(
                f"{p}x{t}",
                (c, ms),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize=7,
            )
        axes[0, col].set_title(SIZE_NAMES[s], fontsize=10)
        axes[0, col].set_ylabel("мс на итерацию МСГ")
        axes[1, col].set_ylabel("эффективность E = S / (p t)")
        axes[1, col].set_ylim(0, 1.3)
        for ax in axes[:, col]:
            ax.set_xlabel("ядер (логических процессоров) p x t")
            ax.set_xticks(cores)
            ax.grid(alpha=0.3)
        axes[0, col].set_ylim(bottom=0)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Программа 3-2: чистый MPI, один процесс с потоками и лучший гибрид")
    fig.tight_layout()
    fig.savefig(OUT / "configs.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, s in zip(axes, sizes):
        for c, color in ((6, "C0"), (12, "C1")):
            options = [(p, t) for _, p, t, _ in splits if p * t == c]
            labels = [f"{p}x{t}" for p, t in options]
            values = [table[("rows", p, t, "omp")][s]["cg"]["ms"] for p, t in options]
            ax.bar(
                [f"{c}: {lab}" for lab in labels],
                values,
                color=color,
                label=f"{c} логических процессоров",
            )
        ax.set_title(SIZE_NAMES[s], fontsize=10)
        ax.set_ylabel("мс на итерацию")
        ax.tick_params(axis="x", rotation=60, labelsize=8)
        ax.grid(alpha=0.3, axis="y")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8)
    fig.suptitle(
        "Разбиения p процессов x t потоков при фиксированном числе логических процессоров"
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT / "splits.png", dpi=130)
    plt.close(fig)


def topology(table):
    sizes = list(SIZE_NAMES)
    rows = []
    for p, t in ((1, 1), (4, 1), (4, 3), (9, 1)):
        line = [p, t]
        for s in sizes:
            torus = table[("torus", p, t, "omp")][s]["cg"]
            flat = table.get(("rows", p, t, "omp"), {}).get(s, {}).get("cg")
            line += [
                f"{torus['ms']:.4g}",
                f"{flat['ms']:.4g}" if flat else "",
                f"{torus['comm'] / torus['ms']:.2f}",
            ]
        rows.append(line)
    header = ["p", "t"]
    for s in sizes:
        k = s.split("x")[0]
        header += [f"torus_ms_{k}", f"rows_ms_{k}", f"torus_comm_share_{k}"]
    write_csv("topology", header, rows)


def pinning(table):
    sizes = list(SIZE_NAMES)
    rows = []
    for p, t in ((2, 6), (3, 4), (4, 3), (12, 1), (4, None), (12, None)):
        auto = table[("rows", p, t, "auto")]
        omp = table.get(("rows", p, t if t else 1, "omp"))
        line = [p, t if t else "unset", max(auto["threads"])]
        for s in sizes:
            line += [
                f"{auto[s]['cg']['ms']:.4g}",
                f"{omp[s]['cg']['ms']:.4g}" if omp else "",
            ]
        rows.append(line)
    header = ["p", "omp_num_threads", "blas_threads"]
    for s in sizes:
        k = s.split("x")[0]
        header += [f"auto_ms_{k}", f"omp_pin_ms_{k}"]
    write_csv("pinning", header, rows)


def main():
    threads()
    table = load_configs()
    configs(table)
    topology(table)
    pinning(table)
    print("Saved to", OUT)


if __name__ == "__main__":
    main()
