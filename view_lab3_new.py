import argparse
import csv
import os
import sys
from collections import defaultdict

import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser(description="Графики по CSV multi-GPU N-body")
    p.add_argument("--csv", required=True, help="Путь к CSV")
    p.add_argument("-od", "--out-dir", required=True,
                   help="Папка для сохранения графиков")
    return p.parse_args()


def load_csv(path):
    if not os.path.isfile(path):
        sys.exit(f"error: file not found: {path}")

    rows = []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            sys.exit(f"error: empty csv or missing header: {path}")
        cols = set(reader.fieldnames)

        must = {"variant", "type", "N", "BS", "avg_ms", "ms_per_pair", "tflops"}
        if not must.issubset(cols):
            must2 = {"N", "nGPU", "frame_ms", "step_ms"}
            if not must2.issubset(cols):
                sys.exit(f"error: csv doesn't match any known schema; "
                         f"have {sorted(cols)}")

        for line_no, r in enumerate(reader, start=2):
            try:
                variant = (r.get("variant") or "multi").strip()
                type_   = (r.get("type")    or "unknown").strip()

                N = int(r["N"])

                gpus_raw = r.get("gpus") or r.get("nGPU")
                if gpus_raw is None or gpus_raw == "":
                    continue
                gpus = int(gpus_raw)

                frame_raw = r.get("avg_ms") or r.get("frame_ms")
                if frame_raw is None or frame_raw == "":
                    continue
                avg_ms = float(frame_raw)

                step_raw = r.get("step_ms")
                step_ms = float(step_raw) if (step_raw not in (None, "")) else avg_ms

                bs_raw = r.get("BS")
                BS = int(bs_raw) if (bs_raw not in (None, "")) else 0

                mpp_raw = r.get("ms_per_pair")
                if mpp_raw in (None, ""):
                    ms_per_pair = avg_ms / (N * N) if N > 0 else 0.0
                else:
                    ms_per_pair = float(mpp_raw)

                tf_raw = r.get("tflops")
                if tf_raw in (None, ""):
                    pairs = N * N
                    tflops = (pairs * 18) / (avg_ms * 1e-3) / 1e12 if avg_ms > 0 else 0.0
                else:
                    tflops = float(tf_raw)

                sp_raw = r.get("speedup")
                ef_raw = r.get("efficiency")
                speedup_csv    = float(sp_raw) if (sp_raw not in (None, "")) else None
                efficiency_csv = float(ef_raw) if (ef_raw not in (None, "")) else None

                row = {
                    "variant":     variant,
                    "gpus":        gpus,
                    "type":        type_,
                    "N":           N,
                    "BS":          BS,
                    "avg_ms":      avg_ms,
                    "step_ms":     step_ms,
                    "ms_per_pair": ms_per_pair,
                    "tflops":      tflops,
                    "speedup_csv":    speedup_csv,
                    "efficiency_csv": efficiency_csv,
                }
            except (ValueError, KeyError) as e:
                print(f"WARNING: skipped line {line_no}: {e}")
                continue
            if row["avg_ms"] <= 0:
                continue
            rows.append(row)

    if not rows:
        sys.exit(f"error: {path} has no valid rows")
    return rows


def group_by_variant(rows):
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        out[r["variant"]][r["gpus"]].append(r)
    for v in out:
        for g in out[v]:
            out[v][g].sort(key=lambda r: r["N"])
    return {v: dict(g) for v, g in out.items()}


def group_by_type(rows):
    out = defaultdict(lambda: defaultdict(list))
    for r in rows:
        out[r["type"]][r["gpus"]].append(r)
    for t in out:
        for g in out[t]:
            out[t][g].sort(key=lambda r: r["N"])
    return {t: dict(g) for t, g in out.items()}


def group_by_gpu(rows):
    out = defaultdict(list)
    for r in rows:
        out[r["gpus"]].append(r)
    for g in out:
        out[g].sort(key=lambda r: (r["type"], r["N"]))
    return dict(out)


def attach_speedup_eff(groups):
    for key, by_gpu in groups.items():
        base = {r["N"]: r["avg_ms"] for r in by_gpu.get(1, [])}
        for gpus, sub in by_gpu.items():
            for r in sub:
                if r["speedup_csv"] is not None:
                    r["speedup"] = r["speedup_csv"]
                    r["efficiency"] = (r["efficiency_csv"]
                                       if r["efficiency_csv"] is not None
                                       else r["speedup_csv"] / gpus)
                    continue
                b = base.get(r["N"])
                if b and r["avg_ms"] > 0:
                    r["speedup"] = b / r["avg_ms"]
                    r["efficiency"] = r["speedup"] / gpus
                else:
                    r["speedup"] = 0.0
                    r["efficiency"] = 0.0


def _dedup_max_y(xs, ys):
    """Для каждого уникального x оставить только точку с максимальным y."""
    best = {}
    for x, y in zip(xs, ys):
        if x not in best or y > best[x]:
            best[x] = y
    xs_out = sorted(best)
    ys_out = [best[x] for x in xs_out]
    return xs_out, ys_out


def plot_combined(variant_groups, out_dir):
    variants   = sorted(variant_groups)
    gpu_counts = sorted({g for by_gpu in variant_groups.values() for g in by_gpu})

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    ax_time, ax_speed, ax_eff = axes[0]
    ax_tflops, ax_mspp, ax_sum = axes[1]

    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    markers = ["o", "s", "^", "D", "v", "P"]
    linestyles = ["-", "--", "-.", ":"]

    # ---------- 1. Время ----------
    for vi, variant in enumerate(variants):
        color = palette[vi % len(palette)]
        ls = linestyles[vi % len(linestyles)]
        for gi, gpus in enumerate(gpu_counts):
            sub = variant_groups[variant].get(gpus)
            if not sub: continue
            xs = [r["N"] for r in sub]
            ys = [r["avg_ms"] for r in sub]
            xs, ys = _dedup_max_y(xs, ys)
            ax_time.plot(xs, ys,
                         marker=markers[gi % len(markers)], ls=ls,
                         color=color, alpha=0.85,
                         label=f"{variant}, {gpus} GPU")
    ax_time.set_xscale("log", base=2); ax_time.set_yscale("log")
    ax_time.set_xlabel("N (log₂)"); ax_time.set_ylabel("Время, мс (log)")
    ax_time.set_title("Полное время N-body")
    ax_time.grid(True, which="major", ls="--", alpha=0.4)
    ax_time.legend(fontsize=7, ncol=2)

    # ---------- 2. Ускорение ----------
    for vi, variant in enumerate(variants):
        color = palette[vi % len(palette)]
        ls = linestyles[vi % len(linestyles)]
        for gi, gpus in enumerate(gpu_counts):
            if gpus == 1: continue
            sub = variant_groups[variant].get(gpus)
            if not sub: continue
            xs = [r["N"] for r in sub]
            ys = [r["speedup"] for r in sub]
            xs, ys = _dedup_max_y(xs, ys)
            ax_speed.plot(xs, ys,
                          marker=markers[gi % len(markers)], ls=ls,
                          color=color, alpha=0.85,
                          label=f"{variant}, {gpus} GPU")
    ax_speed.axhline(2, ls=":", color="gray", alpha=0.45, label="идеал 2×")
    ax_speed.axhline(4, ls=":", color="gray", alpha=0.45, label="идеал 4×")
    ax_speed.set_xscale("log", base=2)
    ax_speed.set_ylim(0.9, 4.3)
    ax_speed.set_xlabel("N (log₂)"); ax_speed.set_ylabel("Speedup S = T₁/Tₙ")
    ax_speed.set_title("Ускорение")
    ax_speed.grid(True, which="major", ls="--", alpha=0.4)
    ax_speed.legend(fontsize=7, ncol=2)

    # ---------- 3. Эффективность ----------
    for vi, variant in enumerate(variants):
        color = palette[vi % len(palette)]
        ls = linestyles[vi % len(linestyles)]
        for gi, gpus in enumerate(gpu_counts):
            if gpus == 1: continue
            sub = variant_groups[variant].get(gpus)
            if not sub: continue
            xs = [r["N"] for r in sub]
            ys = [r["efficiency"] for r in sub]
            xs, ys = _dedup_max_y(xs, ys)
            ax_eff.plot(xs, ys,
                        marker=markers[gi % len(markers)], ls=ls,
                        color=color, alpha=0.85,
                        label=f"{variant}, {gpus} GPU")
    ax_eff.axhline(1.0, ls=":", color="gray", alpha=0.5, label="идеал 1.0")
    ax_eff.set_xscale("log", base=2)
    ax_eff.set_ylim(0, 1.15)
    ax_eff.set_xlabel("N (log₂)"); ax_eff.set_ylabel("Efficiency E = S/nGPU")
    ax_eff.set_title("Эффективность распараллеливания")
    ax_eff.grid(True, which="major", ls="--", alpha=0.4)
    ax_eff.legend(fontsize=7, ncol=2)

    # ---------- 4. TFLOP/s ----------
    for vi, variant in enumerate(variants):
        color = palette[vi % len(palette)]
        ls = linestyles[vi % len(linestyles)]
        for gi, gpus in enumerate(gpu_counts):
            sub = variant_groups[variant].get(gpus)
            if not sub: continue
            xs = [r["N"] for r in sub]
            ys = [r["tflops"] for r in sub]
            xs, ys = _dedup_max_y(xs, ys)
            ax_tflops.plot(xs, ys,
                           marker=markers[gi % len(markers)], ls=ls,
                           color=color, alpha=0.85,
                           label=f"{variant}, {gpus} GPU")
    ax_tflops.set_xscale("log", base=2)
    ax_tflops.set_yscale("linear")
    ax_tflops.set_ylim(0, 1.8)
    ax_tflops.set_xlabel("N (log₂)"); ax_tflops.set_ylabel("TFLOP/s")
    ax_tflops.set_title("Производительность")
    ax_tflops.grid(True, which="major", ls="--", alpha=0.4)
    ax_tflops.legend(fontsize=7, ncol=2)

    # ---------- 5. Время на пару ----------
    for vi, variant in enumerate(variants):
        color = palette[vi % len(palette)]
        ls = linestyles[vi % len(linestyles)]
        for gi, gpus in enumerate(gpu_counts):
            sub = variant_groups[variant].get(gpus)
            if not sub: continue
            xs = [r["N"] for r in sub]
            ys = [r["ms_per_pair"] * 1e9 for r in sub]
            xs, ys = _dedup_max_y(xs, ys)
            ax_mspp.plot(xs, ys,
                         marker=markers[gi % len(markers)], ls=ls,
                         color=color, alpha=0.85,
                         label=f"{variant}, {gpus} GPU")
    ax_mspp.set_xscale("log", base=2); ax_mspp.set_yscale("log")
    ax_mspp.set_xlabel("N (log₂)"); ax_mspp.set_ylabel("Время на пару, нс (log)")
    ax_mspp.set_title("Стоимость одной пары")
    ax_mspp.grid(True, which="major", ls="--", alpha=0.4)
    ax_mspp.legend(fontsize=7, ncol=2)

    # ---------- 6. Speedup при 4 GPU ----------
    for vi, variant in enumerate(variants):
        color = palette[vi % len(palette)]
        ls = linestyles[vi % len(linestyles)]
        sub = variant_groups[variant].get(4, [])
        if not sub: continue
        xs = [r["N"] for r in sub]
        ys = [r["speedup"] for r in sub]
        xs, ys = _dedup_max_y(xs, ys)
        ax_sum.plot(xs, ys, marker="o", ls=ls, color=color, label=variant)
        if ys:
            imax = max(range(len(ys)), key=lambda i: ys[i])
            ax_sum.annotate(f"{ys[imax]:.2f}×",
                            xy=(xs[imax], ys[imax]),
                            xytext=(5, 5), textcoords="offset points",
                            fontsize=8, color=color)
    ax_sum.axhline(4, ls=":", color="gray", alpha=0.5, label="идеал 4×")
    ax_sum.set_xscale("log", base=2)
    ax_sum.set_ylim(0.5, 4.3)
    ax_sum.set_xlabel("N (log₂)"); ax_sum.set_ylabel("Ускорение на 4 GPU")
    ax_sum.set_title("Ускорение при 4 GPU")
    ax_sum.grid(True, which="major", ls="--", alpha=0.4)
    ax_sum.legend(fontsize=8)

    fig.suptitle("N-body multi-GPU: время, ускорение, эффективность, TFLOP/s",
                 fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = os.path.join(out_dir, "nbody.png")
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"Saved: {out}")



def plot_bars_time(rows, out_dir):
    ns = sorted({r["N"] for r in rows})
    combos = sorted({(r["variant"], r["gpus"]) for r in rows})
    lookup = {(r["variant"], r["gpus"], r["N"]): r["avg_ms"] for r in rows}

    n_groups = len(combos)
    width = 0.8 / max(n_groups, 1)

    fig, ax = plt.subplots(figsize=(12, 5))
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    variants = sorted({c[0] for c in combos})
    var_color = {v: palette[i % len(palette)] for i, v in enumerate(variants)}
    gpu_max = max(g for _, g in combos)

    for i, (variant, gpus) in enumerate(combos):
        values = [lookup.get((variant, gpus, n), 0.0) for n in ns]
        x_pos  = [j + (i - (n_groups - 1) / 2.0) * width for j in range(len(ns))]
        alpha  = 0.35 + 0.65 * (gpus / gpu_max)
        ax.bar(x_pos, values, width=width, color=var_color[variant],
               alpha=alpha, label=f"{variant}, {gpus} GPU")

    ax.set_yscale("log")
    ax.set_xticks(range(len(ns)))
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("N"); ax.set_ylabel("Время, мс (log)")
    ax.set_title("Время N-body")
    ax.grid(True, which="both", axis="y", ls="--", alpha=0.4)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    out = os.path.join(out_dir, "nbody_time_bars.png")
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"Saved: {out}")


def plot_speedup_vs_gpus(type_groups, out_dir):
    types = sorted(type_groups)
    all_ns = sorted({r["N"] for bt in type_groups.values()
                     for sub in bt.values() for r in sub})
    rep_ns = all_ns[:1] + all_ns[len(all_ns)//2:len(all_ns)//2+1] + all_ns[-1:]

    fig, axes = plt.subplots(1, len(rep_ns), figsize=(5*len(rep_ns), 4.5),
                             squeeze=False)
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for ai, n in enumerate(rep_ns):
        ax = axes[0][ai]
        for ti, t in enumerate(types):
            color = palette[ti % len(palette)]
            by_gpu = type_groups[t]
            gpus_list, sp_list = [], []
            for gpus in sorted(by_gpu):
                if gpus == 1: continue
                for r in by_gpu[gpus]:
                    if r["N"] == n:
                        gpus_list.append(gpus)
                        sp_list.append(r["speedup"])
                        break
            if gpus_list:
                ax.plot(gpus_list, sp_list, marker="o", color=color, label=t)
        all_g = sorted({g for bt in type_groups.values() for g in bt})
        ax.plot(all_g, all_g, ls=":", color="gray", alpha=0.6, label="идеал")
        ax.set_xlabel("Число GPU"); ax.set_ylabel("Speedup S")
        ax.set_title(f"N = {n}")
        ax.grid(True, which="both", ls="--", alpha=0.4)
        ax.legend(fontsize=8)

    fig.suptitle("Масштабируемость N-body",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(out_dir, "nbody_speedup_vs_gpus.png")
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"Saved: {out}")


def plot_by_type(type_groups, out_dir):
    types    = sorted(type_groups)
    gpu_all  = sorted({g for bt in type_groups.values() for g in bt})

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax_frame, ax_step = axes[0]
    ax_speed, ax_eff  = axes[1]

    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    markers = ["o", "s", "^", "D", "v", "P"]

    for ti, t in enumerate(types):
        color = palette[ti % len(palette)]
        for gi, g in enumerate(gpu_all):
            sub = type_groups[t].get(g, [])
            if not sub: continue
            ax_frame.plot([r["N"] for r in sub], [r["avg_ms"] for r in sub],
                          marker=markers[gi % len(markers)],
                          color=color, alpha=0.85,
                          label=f"{t}, {g} GPU")
    ax_frame.set_xscale("log", base=2); ax_frame.set_yscale("log")
    ax_frame.set_xlabel("N (log₂)"); ax_frame.set_ylabel("Полное время, мс (log)")
    ax_frame.set_title("Полное время")
    ax_frame.grid(True, which="both", ls="--", alpha=0.4)
    ax_frame.legend(fontsize=7, ncol=2)

    for ti, t in enumerate(types):
        color = palette[ti % len(palette)]
        for gi, g in enumerate(gpu_all):
            sub = type_groups[t].get(g, [])
            if not sub: continue
            ax_step.plot([r["N"] for r in sub], [r["step_ms"] for r in sub],
                         marker=markers[gi % len(markers)],
                         color=color, alpha=0.85,
                         label=f"{t}, {g} GPU")
    ax_step.set_xscale("log", base=2); ax_step.set_yscale("log")
    ax_step.set_xlabel("N (log₂)"); ax_step.set_ylabel("Время ядра, мс (log)")
    ax_step.set_title("Время работы GPU-ядра")
    ax_step.grid(True, which="both", ls="--", alpha=0.4)
    ax_step.legend(fontsize=7, ncol=2)

    for ti, t in enumerate(types):
        color = palette[ti % len(palette)]
        for gi, g in enumerate(gpu_all):
            if g == 1: continue
            sub = type_groups[t].get(g, [])
            if not sub: continue
            ax_speed.plot([r["N"] for r in sub], [r["speedup"] for r in sub],
                          marker=markers[gi % len(markers)],
                          color=color, alpha=0.85,
                          label=f"{t}, {g} GPU")
            ax_speed.axhline(g, ls=":", color=color, alpha=0.35)
    ax_speed.set_xscale("log", base=2)
    ax_speed.set_xlabel("N (log₂)"); ax_speed.set_ylabel("Speedup S = T₁/Tₙ")
    ax_speed.set_title("Ускорение")
    ax_speed.grid(True, which="both", ls="--", alpha=0.4)
    ax_speed.legend(fontsize=7, ncol=2)

    for ti, t in enumerate(types):
        color = palette[ti % len(palette)]
        for gi, g in enumerate(gpu_all):
            if g == 1: continue
            sub = type_groups[t].get(g, [])
            if not sub: continue
            ax_eff.plot([r["N"] for r in sub], [r["efficiency"] for r in sub],
                        marker=markers[gi % len(markers)],
                        color=color, alpha=0.85,
                        label=f"{t}, {g} GPU")
    ax_eff.set_xscale("log", base=2)
    ax_eff.set_xlabel("N (log₂)"); ax_eff.set_ylabel("Efficiency E = S/nGPU")
    ax_eff.set_title("Эффективность распараллеливания")
    ax_eff.set_ylim(0, 1.1)
    ax_eff.grid(True, which="both", ls="--", alpha=0.4)
    ax_eff.legend(fontsize=7, ncol=2)

    fig.suptitle("N-body multi-GPU по типам данных", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = os.path.join(out_dir, "nbody_by_type.png")
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"Saved: {out}")


def plot_bars_time_by_type(rows, out_dir):
    ns     = sorted({r["N"] for r in rows})
    types  = sorted({r["type"] for r in rows})
    gpus   = sorted({r["gpus"] for r in rows})
    lookup = {(r["type"], r["gpus"], r["N"]): r["avg_ms"] for r in rows}

    n_sub = len(types) * len(gpus)
    width = 0.8 / max(n_sub, 1)

    fig, ax = plt.subplots(figsize=(12, 5))
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    type_color = {t: palette[i % len(palette)] for i, t in enumerate(types)}

    i = 0
    for t in types:
        for g in gpus:
            values = [lookup.get((t, g, n), 0.0) for n in ns]
            x_pos  = [j + (i - (n_sub - 1) / 2.0) * width for j in range(len(ns))]
            alpha  = 0.35 + 0.65 * (g / max(gpus))
            ax.bar(x_pos, values, width=width, color=type_color[t],
                   alpha=alpha, label=f"{t}, {g} GPU")
            i += 1

    ax.set_yscale("log")
    ax.set_xticks(range(len(ns)))
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("N"); ax.set_ylabel("Полное время, мс (log)")
    ax.set_title("Полное время N-body")
    ax.grid(True, which="both", axis="y", ls="--", alpha=0.4)
    ax.legend(fontsize=6, ncol=3)
    fig.tight_layout()
    out = os.path.join(out_dir, "nbody_time_bars_by_type.png")
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"Saved: {out}")


def plot_by_gpu_count(gpu_groups, out_dir):
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for gpus in sorted(gpu_groups):
        sub_rows = gpu_groups[gpus]
        by_type = defaultdict(list)
        for r in sub_rows:
            by_type[r["type"]].append(r)
        for t in by_type:
            by_type[t].sort(key=lambda r: r["N"])

        types = sorted(by_type)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        ax_frame, ax_step = axes[0]
        ax_speed, ax_eff  = axes[1]

        for ti, t in enumerate(types):
            color = palette[ti % len(palette)]
            sub = by_type[t]
            ax_frame.plot([r["N"] for r in sub], [r["avg_ms"] for r in sub],
                          marker="o", color=color, alpha=0.85, label=t)
        ax_frame.set_xscale("log", base=2); ax_frame.set_yscale("log")
        ax_frame.set_xlabel("N (log₂)"); ax_frame.set_ylabel("Полное время, мс (log)")
        ax_frame.set_title(f"Полное время, {gpus} GPU")
        ax_frame.grid(True, which="both", ls="--", alpha=0.4)
        ax_frame.legend(fontsize=8)

        for ti, t in enumerate(types):
            color = palette[ti % len(palette)]
            sub = by_type[t]
            ax_step.plot([r["N"] for r in sub], [r["step_ms"] for r in sub],
                         marker="s", color=color, alpha=0.85, label=t)
        ax_step.set_xscale("log", base=2); ax_step.set_yscale("log")
        ax_step.set_xlabel("N (log₂)"); ax_step.set_ylabel("Время ядра, мс (log)")
        ax_step.set_title(f"Время ядра, {gpus} GPU")
        ax_step.grid(True, which="both", ls="--", alpha=0.4)
        ax_step.legend(fontsize=8)

        for ti, t in enumerate(types):
            color = palette[ti % len(palette)]
            sub = by_type[t]
            ax_speed.plot([r["N"] for r in sub], [r["speedup"] for r in sub],
                          marker="^", color=color, alpha=0.85, label=t)
        ax_speed.axhline(gpus, ls=":", color="gray", alpha=0.5,
                         label=f"идеал {gpus}×")
        ax_speed.set_xscale("log", base=2)
        ax_speed.set_xlabel("N (log₂)"); ax_speed.set_ylabel("Speedup S = T₁/Tₙ")
        ax_speed.set_title(f"Ускорение, {gpus} GPU")
        ax_speed.grid(True, which="both", ls="--", alpha=0.4)
        ax_speed.legend(fontsize=8)

        for ti, t in enumerate(types):
            color = palette[ti % len(palette)]
            sub = by_type[t]
            ax_eff.plot([r["N"] for r in sub], [r["efficiency"] for r in sub],
                        marker="D", color=color, alpha=0.85, label=t)
        ax_eff.set_xscale("log", base=2)
        ax_eff.set_xlabel("N (log₂)"); ax_eff.set_ylabel("Efficiency E = S/nGPU")
        ax_eff.set_title(f"Эффективность, {gpus} GPU")
        ax_eff.set_ylim(0, 1.1)
        ax_eff.grid(True, which="both", ls="--", alpha=0.4)
        ax_eff.legend(fontsize=8)

        fig.suptitle(f"N-body multi-GPU: {gpus} GPU", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        out = os.path.join(out_dir, f"nbody_{gpus}gpu.png")
        fig.savefig(out, dpi=150); plt.close(fig)
        print(f"Saved: {out}")


def plot_bars_time_by_gpu(gpu_groups, out_dir):
    gpus_all = sorted(gpu_groups)
    types_all = sorted({r["type"] for rows in gpu_groups.values() for r in rows})
    ns = sorted({r["N"] for rows in gpu_groups.values() for r in rows})

    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    type_color = {t: palette[i % len(palette)] for i, t in enumerate(types_all)}

    fig, axes = plt.subplots(1, len(gpus_all), figsize=(6*len(gpus_all), 5),
                             squeeze=False)
    for ai, g in enumerate(gpus_all):
        ax = axes[0][ai]
        lookup = {(r["type"], r["N"]): r["avg_ms"] for r in gpu_groups[g]}
        n_sub = len(types_all)
        width = 0.8 / max(n_sub, 1)
        for ti, t in enumerate(types_all):
            values = [lookup.get((t, n), 0.0) for n in ns]
            x_pos  = [j + (ti - (n_sub - 1) / 2.0) * width for j in range(len(ns))]
            ax.bar(x_pos, values, width=width, color=type_color[t],
                   alpha=0.85, label=t)
        ax.set_yscale("log")
        ax.set_xticks(range(len(ns)))
        ax.set_xticklabels([str(n) for n in ns])
        ax.set_xlabel("N"); ax.set_ylabel("Время, мс (log)")
        ax.set_title(f"{g} GPU")
        ax.grid(True, which="both", axis="y", ls="--", alpha=0.4)
        ax.legend(fontsize=7)

    fig.suptitle("Время N-body по числу GPU", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(out_dir, "nbody_time_bars_by_gpu.png")
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"Saved: {out}")


args = parse_args()
os.makedirs(args.out_dir, exist_ok=True)

rows = load_csv(args.csv)
variants = sorted({r["variant"] for r in rows})
print(f"Loaded {len(rows)} rows from {args.csv}")
print(f"variants: {variants}")
print(f"types:    {sorted({r['type'] for r in rows})}")
print(f"gpus:     {sorted({r['gpus'] for r in rows})}")
print(f"N:        {sorted({r['N']    for r in rows})}")

by_variant = group_by_variant(rows)
attach_speedup_eff(by_variant)
plot_combined(by_variant, args.out_dir)
plot_bars_time(rows, args.out_dir)

for v in variants:
    sub_rows = [r for r in rows if r["variant"] == v]
    sub_dir = os.path.join(args.out_dir, v)
    os.makedirs(sub_dir, exist_ok=True)
    print(f"--- variant = {v} -> {sub_dir} ---")

    by_type_v = group_by_type(sub_rows)
    attach_speedup_eff(by_type_v)
    plot_speedup_vs_gpus(by_type_v, sub_dir)
    plot_by_type(by_type_v, sub_dir)
    plot_bars_time_by_type(sub_rows, sub_dir)

    by_gpu_v = group_by_gpu(sub_rows)
    for g, sub in by_gpu_v.items():
        for r in sub:
            t = r["type"]
            for rr in by_type_v.get(t, {}).get(g, []):
                if rr["N"] == r["N"]:
                    r["speedup"]    = rr["speedup"]
                    r["efficiency"] = rr["efficiency"]
                    break
    plot_by_gpu_count(by_gpu_v, sub_dir)
    plot_bars_time_by_gpu(by_gpu_v, sub_dir)


