"""Plots from the result CSVs in results/ into docs/img/.

    .venv/bin/python bench/plot.py omp-scaling [--dir results/omp_scaling] [--out docs/img]
    .venv/bin/python bench/plot.py gpu-merge [--dir results/gpu_merge] [--out docs/img]

omp-scaling (ROADMAP M4, data from bench/sweep_omp_scaling.sh):
  omp_merge_speedup.png  CREW MERGE speedup over SEQUENTIAL MERGE vs threads
  omp_merge_gbps.png     memory-bandwidth probe, and CREW MERGE GB/s vs the copy ceiling
Ceilings come from the copy probe at the closest working-set size
("bandwidth-sizes" and "close-active").
  omp_merge_sizes.png    CREW MERGE GB/s vs threads for each input size ("close-active":
                         close placement, OMP_WAIT_POLICY=active)

gpu-merge (ROADMAP M5, data from bench/sweep_gpu_merge.sh, CPU baselines from
results/omp_scaling):
  gpu_merge_time.png       GPU time vs p (kernels, kernel 1 alone, with transfers),
                           next to SEQUENTIAL MERGE and the best OpenMP CREW MERGE
  gpu_merge_gbps.png       GPU CREW MERGE GB/s vs p, by input size, vs the copy ceiling
  gpu_merge_breakdown.png  where the time goes: CPU vs GPU, kernels vs transfers
"""
import argparse
import glob
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Validated categorical order (dataviz reference palette, light mode). Colors
# follow the configuration, never its rank; markers are a second encoding.
CONFIGS = {  # file name -> (label, color, marker)
    "close": ("close (P-cores first)", "#257de0", "o"),
    "spread": ("spread", "#f47230", "s"),
    "unbound": ("unbound (OS decides)", "#00b894", "^"),
    "pcores": ("P-cores only", "#f2a600", "D"),
    "ecores": ("E-cores only", "#ee7fac", "v"),
    "close-active": ("close, OMP_WAIT_POLICY=active", "#008a17", "P"),
}
SIZES_CONFIG = "close-active"
ALL_CORE_CONFIGS = ["close", "spread", "unbound", "close-active"]
KERNELS = {"read": "#257de0", "copy": "#f47230", "memcpy": "#00b894", "write": "#f2a600"}
TEXT, TEXT2, GRID, CEILING = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
P_CORES, ALL_CORES = 8, 24


def style():
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT2,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlesize": 11,
        "axes.titlecolor": TEXT, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "legend.frameon": False, "legend.labelcolor": TEXT, "lines.linewidth": 2,
        "savefig.dpi": 150, "figure.facecolor": "white",
    })


def load(folder):
    frames = []
    for path in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        df = pd.read_csv(path)
        df["config"] = os.path.splitext(os.path.basename(path))[0]
        frames.append(df)
    if not frames:
        raise SystemExit(f"no CSV files in {folder}")
    df = pd.concat(frames, ignore_index=True)
    bad = df[df["check"] != "ok"]
    if len(bad):
        raise SystemExit(f"{len(bad)} rows failed their check; not plotting:\n{bad}")
    df["source"] = df["dataset"].map(
        lambda d: "spotify" if "spotify" in d else "random" if "random" in d else "synthetic")
    return df


def core_guides(ax):
    for x, label in ((P_CORES, "8 P-cores"), (ALL_CORES, "24 cores")):
        ax.axvline(x, color=CEILING, lw=0.8, ls=":", zorder=0)
        ax.annotate(label, (x, 1), xycoords=("data", "axes fraction"), xytext=(3, -2),
                    textcoords="offset points", va="top", fontsize=8, color=TEXT2)


def end_label(ax, x, y, text, color=TEXT2):
    ax.annotate(text, (x, y), xytext=(5, 0), textcoords="offset points", va="center",
                fontsize=8, color=color)


def size_label(n):
    return f"{n / 1e6:.3g} M"


def merge_rows(df, source, variant, n=None):
    rows = df[(df["implementation"] == "omp") & (df["source"] == source)
              & (df["variant"] == f"crew-merge-{variant}")]
    n = rows["n"].max() if n is None else n
    return rows[rows["n"] == n], n


def seq_row(df, source, variant, n):
    rows = df[(df["implementation"] == "seq") & (df["source"] == source)
              & (df["variant"] == f"merge-{variant}") & (df["n"] == n)]
    if len(rows) != 1:
        raise SystemExit(f"expected one seq row for {source} {variant} n={n}, got {len(rows)}")
    return rows.iloc[0]


def copy_ceiling(df, n):
    """For each p, the best copy bandwidth measured with p threads on all 24
    cores (any placement), on the working set closest in size to a merge of n
    keys: copying n keys reads and writes the same bytes as merging them, and
    smaller arrays are partly served from the caches. Returns (rows, probe n)."""
    bw = df[(df["implementation"] == "bandwidth") & (df["variant"] == "copy")
            & df["config"].isin(ALL_CORE_CONFIGS + ["bandwidth-sizes"])]
    best = min(bw["n"].unique(), key=lambda m: abs(math.log(m / n)))
    r = bw[bw["n"] == best].groupby("threads", as_index=False)["gbps"].max()
    return r, best


def panels(df):
    """(title, source, variant) for the two headline inputs, with the variant
    that wins sequentially on each."""
    out = []
    for source, title in (("spotify", "Spotify A + B"), ("random", "Random keys")):
        best = min(("branchless", "branchy"),
                   key=lambda v: seq_row(df, source, v, merge_rows(df, source, v)[1])["median_ms"])
        out.append((title, source, best))
    return out


def plot_speedup(df, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, (title, source, variant) in zip(axes, panels(df)):
        rows, n = merge_rows(df, source, variant)
        seq = seq_row(df, source, variant, n)
        for cfg, (label, color, marker) in CONFIGS.items():
            r = rows[rows["config"] == cfg].sort_values("threads")
            if r.empty:
                continue
            sp = seq["median_ms"] / r["median_ms"]
            ax.plot(r["threads"], sp, color=color, marker=marker, ms=4, label=label)
        # Bandwidth bound: a merge that reads and writes every key once can't
        # beat (copy bandwidth with p threads) / (sequential merge's GB/s).
        ceil, _ = copy_ceiling(df, n)
        ax.plot(ceil["threads"], ceil["gbps"] / seq["gbps"], color=CEILING, ls="--", lw=1.5)
        last = ceil.iloc[-1]
        end_label(ax, last["threads"], last["gbps"] / seq["gbps"], "copy-bandwidth\nceiling")
        ax.axhline(1, color="#bdbdbd", lw=1, zorder=0)
        core_guides(ax)
        ax.set_title(f"{title}, n = {size_label(n)} ({variant})", loc="left")
        ax.set_xlabel("threads (PRAM processors)")
        ax.set_xlim(0, 54)
        ax.text(0.99, 0.03, f"SEQUENTIAL MERGE ({variant}, 1 P-core): {seq['median_ms']:.1f} ms",
                transform=ax.transAxes, ha="right", fontsize=8, color=TEXT2)
    axes[0].set_ylabel("speedup over SEQUENTIAL MERGE")
    axes[0].set_ylim(bottom=0)
    axes[1].legend(loc="lower right", bbox_to_anchor=(1, 0.08), fontsize=8)
    fig.suptitle("CREW MERGE on 24 cores: speedup stops at the memory-bandwidth ceiling",
                 x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "omp_merge_speedup.png"))
    plt.close(fig)


def plot_gbps(df, out):
    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    bw = df[(df["implementation"] == "bandwidth") & (df["config"] == "close-active")]
    for kernel, color in KERNELS.items():
        r = bw[bw["variant"] == kernel].sort_values("threads")
        r = r[r["threads"] <= ALL_CORES]
        ax0.plot(r["threads"], r["gbps"], color=color, marker="o", ms=3, label=kernel)
        end_label(ax0, r["threads"].iloc[-1], r["gbps"].iloc[-1], kernel)
    ax0.set_title("Bandwidth probe (1 GiB arrays, close, active)", loc="left")
    ax0.set_ylabel("GB/s (bytes read + written / time)")
    ax0.legend(loc="lower right", fontsize=8)
    ax0.set_xlim(0, 28)

    for ax, (title, source, variant) in zip((ax1, ax2), panels(df)):
        rows, n = merge_rows(df, source, variant)
        for cfg, (label, color, marker) in CONFIGS.items():
            r = rows[rows["config"] == cfg].sort_values("threads")
            if not r.empty:
                ax.plot(r["threads"], r["gbps"], color=color, marker=marker, ms=4, label=label)
        ceil, probe_n = copy_ceiling(df, n)
        ax.plot(ceil["threads"], ceil["gbps"], color=CEILING, ls="--", lw=1.5)
        end_label(ax, ceil["threads"].iloc[-1], ceil["gbps"].iloc[-1],
                  f"best copy,\n{probe_n * 8 / 2**20:.0f} MiB\narrays")
        seq = seq_row(df, source, variant, n)
        ax.axhline(seq["gbps"], color="#bdbdbd", lw=1, zorder=0)
        ax.annotate("SEQUENTIAL MERGE", (1, seq["gbps"]), xytext=(0, 3),
                    textcoords="offset points", fontsize=8, color=TEXT2)
        ax.set_title(f"CREW MERGE, {title} ({size_label(n)}, {variant})", loc="left")
        ax.set_xlim(0, 54)
    ax2.legend(loc="lower right", bbox_to_anchor=(1, 0.04), fontsize=8)
    for ax in (ax0, ax1, ax2):
        core_guides(ax)
        ax.set_xlabel("threads")
    ax0.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "omp_merge_gbps.png"))
    plt.close(fig)


def plot_sizes(df, out):
    runs = df[(df["config"] == SIZES_CONFIG) & (df["implementation"] == "omp")
              & (df["threads"] <= ALL_CORES)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    ramp = ["#9dc8f7", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]   # blue, light -> dark
    for ax, (title, source, variant) in zip(axes, panels(df)):
        rows = runs[(runs["source"] == source) & (runs["variant"] == f"crew-merge-{variant}")]
        sizes = sorted(rows["n"].unique())
        for n, color in zip(sizes, ramp[-len(sizes):]):
            r = rows[rows["n"] == n].sort_values("threads")
            ax.plot(r["threads"], r["gbps"], color=color, marker="o", ms=3,
                    label=f"n = {size_label(n)}")
        # Only the DRAM ceiling: copy probes on cache-sized arrays run for
        # microseconds and measure the fork/join overhead as much as the caches.
        ceil, probe_n = copy_ceiling(df, 2**27)
        ceil = ceil[ceil["threads"] <= ALL_CORES]
        ax.plot(ceil["threads"], ceil["gbps"], color=CEILING, ls="--", lw=1.5,
                label="best copy, 1 GiB arrays (DRAM)")
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], loc="upper left", fontsize=8)
        ax.axvline(P_CORES, color=CEILING, lw=0.8, ls=":", zorder=0)
        ax.set_title(f"{title} ({variant}), by input size n", loc="left")
        ax.set_xlabel("threads (close, OMP_WAIT_POLICY=active)")
        ax.set_xlim(0, 28)
    axes[0].set_ylabel("CREW MERGE GB/s")
    axes[0].set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "omp_merge_sizes.png"))
    plt.close(fig)


# --- gpu-merge -------------------------------------------------------------

GPU_SERIES = {  # what -> (label, color, marker), fixed order of the palette
    "kernel_ms": ("kernels (V + merge)", "#257de0", "o"),
    "total_ms": ("with transfers (h2d + kernels + d2h)", "#f47230", "s"),
    "v_ms": ("kernel 1 alone (pivots + V)", "#00b894", "^"),
}
PHASES = [  # breakdown segments: column, label, color
    ("h2d_ms", "copy A, B to GPU", "#f2a600"),
    ("v_ms", "kernel 1: pivots + V", "#00b894"),
    ("merge_ms", "kernel 2: Q(i) + merge", "#257de0"),
    ("d2h_ms", "copy C back", "#ee7fac"),
]
CPU_BAR = "#8c8c8c"


def p_label(p):
    p = int(p)
    return f"{p >> 20}M" if p >= 2**20 else f"{p >> 10}K" if p >= 2**10 else str(p)


def p_axis(ax, lo=2**5, hi=2**24):
    ticks = [2**e for e in range(int(math.log2(lo)), int(math.log2(hi)) + 1, 3)]
    ax.set_xscale("log", base=2)
    ax.set_xticks(ticks, [p_label(t) for t in ticks])
    ax.set_xlim(lo / 1.4, hi * 1.4)


def gpu_series(gpu, source, n=None):
    """The p series (256 threads per block, or one block below p = 256) for the
    largest n of source, or for n."""
    rows = gpu[(gpu["variant"] == "crew-merge") & (gpu["source"] == source)]
    n = rows["n"].max() if n is None else n
    rows = rows[(rows["n"] == n)
                & ((rows["threads_per_block"] == 256) | ((rows["blocks"] == 1) & (rows["p"] < 256)))]
    return rows.sort_values("p"), n


def best_cpu(omp, source, n):
    """(best SEQUENTIAL MERGE row, best OpenMP CREW MERGE row) for n keys of
    source, over both per-key variants and every thread placement and count."""
    rows = omp[(omp["source"] == source) & (omp["n"] == n)]
    seq = rows[(rows["implementation"] == "seq") & rows["variant"].str.startswith("merge-")]
    par = rows[rows["implementation"] == "omp"]
    if seq.empty or par.empty:
        raise SystemExit(f"no CPU baseline for {source} n={n} in results/omp_scaling")
    return seq.loc[seq["median_ms"].idxmin()], par.loc[par["median_ms"].idxmin()]


def gpu_copy_ceiling(gpu, n):
    """The GPU copy probe on the array size closest to a merge of n keys
    (copying n keys moves the bytes merging them does). Returns (GB/s, probe n)."""
    bw = gpu[gpu["variant"] == "bw-copy"]
    best = min(bw["n"].unique(), key=lambda m: abs(math.log(m / n)))
    return bw[bw["n"] == best]["gbps"].max(), best


def ref_line(ax, y, text, x):
    ax.axhline(y, color=CEILING, lw=1.2, ls="--", zorder=0)
    ax.annotate(text, (x, y), xytext=(0, 4), textcoords="offset points", fontsize=8,
                color=TEXT2)


def plot_gpu_time(gpu, omp, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, (source, title) in zip(axes, (("spotify", "Spotify A + B"), ("random", "Random keys"))):
        rows, n = gpu_series(gpu, source)
        for col, (label, color, marker) in GPU_SERIES.items():
            r = rows[rows[col] > 0] if col == "v_ms" else rows
            ax.plot(r["p"], r[col], color=color, marker=marker, ms=4, label=label)
        seq, par = best_cpu(omp, source, n)
        ref_line(ax, seq["median_ms"], f"SEQUENTIAL MERGE, 1 P-core ({seq['median_ms']:.1f} ms)",
                 2**5)
        ref_line(ax, par["median_ms"],
                 f"OpenMP CREW MERGE, best ({par['threads']} threads, {par['median_ms']:.2f} ms)",
                 2**5)
        best = rows.loc[rows["kernel_ms"].idxmin()]
        last = best["p"] == rows["p"].max()     # at the right edge: label above, to the left
        ax.annotate(f"{best['kernel_ms']:.2f} ms\n({int(best['blocks'])}x{int(best['threads_per_block'])})",
                    (best["p"], best["kernel_ms"]), xytext=(0, 10 if last else -14),
                    textcoords="offset points", ha="right" if last else "center",
                    va="bottom" if last else "top", fontsize=8, color=TEXT)
        p_axis(ax)
        ax.set_yscale("log")
        ax.set_title(f"{title}, n = {size_label(n)}", loc="left")
        ax.set_xlabel("p = CUDA threads (PRAM processors), 256 per block")
    axes[0].set_ylabel("median time (ms, log scale)")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.suptitle("CREW MERGE on the RTX 5070 Laptop: fast kernels, slow PCIe",
                 x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "gpu_merge_time.png"))
    plt.close(fig)


def plot_gpu_gbps(gpu, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    ramp = ["#9dc8f7", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]   # blue, light -> dark
    for ax, (source, title) in zip(axes, (("spotify", "Spotify A + B"), ("random", "Random keys"))):
        rows = gpu[(gpu["variant"] == "crew-merge") & (gpu["source"] == source)]
        sizes = sorted(rows["n"].unique())
        for n, color in zip(sizes, ramp[-len(sizes):]):
            r, _ = gpu_series(gpu, source, n)
            ax.plot(r["p"], r["gbps"], color=color, marker="o", ms=3, label=f"n = {size_label(n)}")
        ceil, probe_n = gpu_copy_ceiling(gpu, max(sizes))
        ref_line(ax, ceil, f"copy probe, {probe_n * 8 / 2**20:.0f} MiB arrays ({ceil:.0f} GB/s)",
                 2**5)
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles[::-1], labels[::-1], loc="upper left", fontsize=8,
                  bbox_to_anchor=(0, 0.92))
        p_axis(ax)
        ax.set_title(f"{title}, by input size n", loc="left")
        ax.set_xlabel("p = CUDA threads, 256 per block")
    axes[0].set_ylabel("GPU CREW MERGE GB/s (16 bytes per key / kernel time)")
    axes[0].set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "gpu_merge_gbps.png"))
    plt.close(fig)


def plot_gpu_breakdown(gpu, omp, out):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2))
    for ax, (source, title) in zip(axes, (("spotify", "Spotify A + B"), ("random", "Random keys"))):
        rows, n = gpu_series(gpu, source)
        rows = gpu[(gpu["variant"] == "crew-merge") & (gpu["source"] == source) & (gpu["n"] == n)]
        best = rows.loc[rows["total_ms"].idxmin()]
        seq, par = best_cpu(omp, source, n)
        launch = f"{int(best['blocks'])}x{int(best['threads_per_block'])}"
        bars = [
            ("SEQUENTIAL MERGE, 1 P-core", [(seq["median_ms"], CPU_BAR)], seq["median_ms"]),
            (f"OpenMP CREW MERGE, {par['threads']} threads", [(par["median_ms"], CPU_BAR)],
             par["median_ms"]),
            (f"GPU CREW MERGE {launch}, kernels",
             [(best[c], col) for c, _, col in PHASES if c in ("v_ms", "merge_ms")],
             best["kernel_ms"]),
            (f"GPU CREW MERGE {launch}, with copies", [(best[c], col) for c, _, col in PHASES],
             best["total_ms"]),
        ]
        for y, (label, segs, total) in enumerate(bars[::-1]):
            left = 0
            for w, color in segs:
                ax.barh(y, w, left=left, color=color, height=0.6, edgecolor="white", linewidth=2)
                left += w
            ax.annotate(f"{total:.2f} ms", (left, y), xytext=(4, 0), textcoords="offset points",
                        va="center", fontsize=8, color=TEXT)
        ax.set_yticks(range(len(bars)), [b[0] for b in bars[::-1]])
        ax.set_title(f"{title}, n = {size_label(n)} (medians)", loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(b[2] for b in bars) * 1.15)
    axes[1].set_xlabel("ms")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in PHASES]
    fig.legend(handles, [lbl for _, lbl, _ in PHASES], loc="lower center", fontsize=8, ncol=4)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(os.path.join(out, "gpu_merge_breakdown.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("plot", choices=["omp-scaling", "gpu-merge"])
    ap.add_argument("--dir", help="CSV folder (default results/omp_scaling or results/gpu_merge)")
    ap.add_argument("--omp-dir", default=os.path.join(ROOT, "results", "omp_scaling"),
                    help="CPU baselines for gpu-merge")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "img"))
    args = ap.parse_args()
    style()
    os.makedirs(args.out, exist_ok=True)
    if args.plot == "omp-scaling":
        df = load(args.dir or args.omp_dir)
        plot_speedup(df, args.out)
        plot_gbps(df, args.out)
        plot_sizes(df, args.out)
        names = ("omp_merge_speedup", "omp_merge_gbps", "omp_merge_sizes")
    else:
        gpu = load(args.dir or os.path.join(ROOT, "results", "gpu_merge"))
        omp = load(args.omp_dir)
        plot_gpu_time(gpu, omp, args.out)
        plot_gpu_gbps(gpu, args.out)
        plot_gpu_breakdown(gpu, omp, args.out)
        names = ("gpu_merge_time", "gpu_merge_gbps", "gpu_merge_breakdown")
    for name in names:
        print(os.path.join(args.out, name + ".png"))


if __name__ == "__main__":
    main()
