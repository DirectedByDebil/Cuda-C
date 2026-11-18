import argparse
import csv
import os
import sys
from collections import defaultdict

import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser(description="Построение графиков по CSV с результатами multi-GPU теплообмена.")
    p.add_argument("--csv", required=True, help="Путь к CSV-файлу с результатами")
    p.add_argument("-od", "--out-dir", required=True, help="Папка для сохранения графиков")

    return p.parse_args()

def load_csv(path):
    if not os.path.isfile(path):
        sys.exit(f"error: file not found: {path}")

    required = {"DIM", "nGPU", "frame_ms", "step_ms", "speedup", "efficiency"}
    rows = []

    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            sys.exit(f"error: empty csv or header: {path}")

        missing = required - set(reader.fieldnames)
        if missing:
            sys.exit(f"error: csv hasn't got columns: {sorted(missing)}")

        for line_no, r in enumerate(reader, start=2):
            try:
                row = {
                    "DIM":        int(r["DIM"]),
                    "nGPU":       int(r["nGPU"]),
                    "frame_ms":   float(r["frame_ms"]),
                    "step_ms":    float(r["step_ms"]),
                    "speedup":    float(r["speedup"]),
                    "efficiency": float(r["efficiency"]),
                }
            except (ValueError, KeyError) as e:
                print(f"ПРЕДУПРЕЖДЕНИЕ: пропущена строка {line_no}: {e}")
                continue

            if row["frame_ms"] <= 0:
                continue
            rows.append(row)

    if not rows:
        sys.exit(f"error: {path} hasn't got valid rows")
    return rows


def group_by_ngpu(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["nGPU"]].append(r)
    for ng in groups:
        groups[ng].sort(key=lambda r: r["DIM"])
    return dict(groups)


def plot_combined(groups, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax_frame, ax_step = axes[0]
    ax_speedup, ax_eff = axes[1]


    for ng in sorted(groups):
        sub = groups[ng]
        dims = [r["DIM"] for r in sub]
        ax_frame.plot(dims, [r["frame_ms"] for r in sub],
                      marker="o", label=f"{ng} GPU")
    ax_frame.set_xscale("log", base=2)
    ax_frame.set_yscale("log")
    ax_frame.set_xlabel("Размер сетки DIM (log₂)")
    ax_frame.set_ylabel("Время кадра, мс (log)")
    ax_frame.set_title("Время кадра от размера сетки")
    ax_frame.grid(True, which="both", ls="--", alpha=0.4)
    ax_frame.legend(title="Число GPU")


    for ng in sorted(groups):
        sub = groups[ng]
        dims = [r["DIM"] for r in sub]
        ax_step.plot(dims, [r["step_ms"] for r in sub],
                     marker="o", label=f"{ng} GPU")
    ax_step.set_xscale("log", base=2)
    ax_step.set_yscale("log")
    ax_step.set_xlabel("Размер сетки DIM (log₂)")
    ax_step.set_ylabel("Время шага, мс (log)")
    ax_step.set_title("Время одного шага от размера сетки")
    ax_step.grid(True, which="both", ls="--", alpha=0.4)
    ax_step.legend(title="Число GPU")


    for ng in sorted(groups):
        sub = groups[ng]
        dims = [r["DIM"] for r in sub]
        line, = ax_speedup.plot(
            dims, [r["speedup"] for r in sub],
            marker="o", label=f"{ng} GPU (изм.)"
        )
        ax_speedup.axhline(
            ng, ls="--", alpha=0.4, color=line.get_color(),
            label=f"{ng} GPU (идеал)"
        )
    ax_speedup.set_xscale("log", base=2)
    ax_speedup.set_xlabel("Размер сетки DIM (log₂)")
    ax_speedup.set_ylabel("Ускорение S = T₁ / Tₙ")
    ax_speedup.set_title("Ускорение от размера сетки")
    ax_speedup.grid(True, which="both", ls="--", alpha=0.4)
    ax_speedup.legend(fontsize=8, ncol=2, title="Число GPU")


    for ng in sorted(groups):
        sub = groups[ng]
        dims = [r["DIM"] for r in sub]
        ax_eff.plot(dims, [r["efficiency"] for r in sub],
                    marker="o", label=f"{ng} GPU")
    ax_eff.set_xscale("log", base=2)
    ax_eff.set_xlabel("Размер сетки DIM (log₂)")
    ax_eff.set_ylabel("Эффективность E = S / nGPU")
    ax_eff.set_title("Эффективность распараллеливания от размера сетки")
    ax_eff.set_ylim(0, 1.05)
    ax_eff.grid(True, which="both", ls="--", alpha=0.4)
    ax_eff.legend(title="Число GPU")

    fig.suptitle(
        "Теплообмен на нескольких GPU: время, ускорение, эффективность",
        fontsize=13
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    out = os.path.join(out_dir, "heat.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Сохранено: {out}")


def plot_bars_frame(rows, out_dir):
    dims = sorted({r["DIM"] for r in rows})
    ngpus = sorted({r["nGPU"] for r in rows})

    lookup = {(r["DIM"], r["nGPU"]): r["frame_ms"] for r in rows}

    n_groups = len(ngpus)
    width = 0.8 / max(n_groups, 1)

    fig, ax = plt.subplots(figsize=(10, 5))

    for i, ng in enumerate(ngpus):
        values = [lookup.get((d, ng), 0.0) for d in dims]
        x_pos = [j + (i - (n_groups - 1) / 2.0) * width
                 for j in range(len(dims))]
        ax.bar(x_pos, values, width=width, label=f"{ng} GPU")

    ax.set_yscale("log")
    ax.set_xticks(range(len(dims)))
    ax.set_xticklabels([str(d) for d in dims])
    ax.set_xlabel("Размер сетки DIM")
    ax.set_ylabel("Время кадра, мс (log)")
    ax.set_title("Время кадра по размерам сетки и числу GPU")
    ax.grid(True, which="both", axis="y", ls="--", alpha=0.4)
    ax.legend(title="Число GPU")
    fig.tight_layout()

    out = os.path.join(out_dir, "frame_ms_bars.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Сохранено: {out}")


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rows = load_csv(args.csv)
    print(f"Загружено {len(rows)} строк из {args.csv}")
    print(f"Значения nGPU: {sorted({r['nGPU'] for r in rows})}")
    print(f"Значения DIM:  {sorted({r['DIM'] for r in rows})}")

    groups = group_by_ngpu(rows)

    plot_combined(groups, args.out_dir)
    plot_bars_frame(rows, args.out_dir)


if __name__ == "__main__":
    main()