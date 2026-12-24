"""Plots from the result CSVs in results/ into docs/img/.

    .venv/bin/python bench/plot.py omp-scaling [--dir results/omp_scaling] [--out docs/img]
    .venv/bin/python bench/plot.py gpu-merge [--dir results/gpu_merge] [--out docs/img]
    .venv/bin/python bench/plot.py gpu-sort [--dir results/gpu_sort] [--out docs/img]
    .venv/bin/python bench/plot.py gpu-sort-v1 [--dir results/gpu_sort_v1] [--out docs/img]
    .venv/bin/python bench/plot.py omp-sort [--dir results/omp_sort] [--out docs/img]
    .venv/bin/python bench/plot.py gpu-libsort [--dir results/gpu_libsort] [--out docs/img]
    .venv/bin/python bench/plot.py summary [--results results] [--out docs/img]
    .venv/bin/python bench/plot.py all [--results results] [--out docs/img]

--results changes the folder every default CSV folder is under (for a rerun of
bench/run_benchmarks.py into another folder). "all" draws every plot below.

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

gpu-sort (ROADMAP M6, data from bench/sweep_gpu_sort.sh, the GPU copy ceiling
from results/gpu_merge/bandwidth.csv):
  gpu_sort_time.png    left: all flights, time vs p (kernels, local sort, merge
                       rounds, with transfers) next to the sequential sorts;
                       right: best GPU time vs n next to the sequential sorts
  gpu_sort_rounds.png  per-round breakdown at a few launches: stacked phases,
                       and each round's time against the copy-bandwidth floor
                       (dashed: the same launches on random keys)

gpu-sort-v1 (ROADMAP M7, data from bench/sweep_gpu_sort_v1.sh):
  gpu_sort_v1_time.png    kernel time vs p for each variant (all flights, dashed:
                          random keys), and vs threads per block at p = 4M
  gpu_sort_v1_phases.png  stacked phases at each variant's best launch, and the
                          best variant time over v0's best at each n

omp-sort (ROADMAP M7, data from bench/sweep_omp_sort.sh, the CPU copy ceiling
from results/omp_scaling):
  omp_sort_speedup.png  speedup over SEQUENTIAL QUICKSORT vs threads: all flights
                        by thread placement, and by input size (+ random keys)
  omp_sort_phases.png   local QUICKSORT vs merge rounds vs threads, and each
                        round's time against the copy-bandwidth floor

gpu-libsort (ROADMAP M8, data from bench/sweep_gpu_libsort.sh, the CPU rows
from results/omp_sort):
  gpu_libsort.png  GPU kernel time vs n for CREW SORT and the library sorts, and
                   the speedup over MERGESORT of every method at 60.4 M keys
                   (GPU with copies), on the flights and on random keys

summary (ROADMAP M9, from results/{omp_sort,gpu_libsort,omp_scaling,gpu_merge}):
  summary_time.png     every method's time vs n, log-log, end to end (GPU with
                       copies; dotted: the CUDA CREW algorithm's kernels alone):
                       left, sorting the first n flights; right, merging n = r + s
                       random keys (hollow markers: Spotify A + B)
  summary_speedup.png  the same series as speedups over the fastest sequential
                       method at the same n (sort: MERGESORT or QUICKSORT; merge:
                       the faster SEQUENTIAL MERGE variant)
Parallel methods are the fastest configuration measured at each n (OpenMP: any
thread count and placement; GPU merge: any launch; GPU sorts: M8's launches).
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
        if "check" not in df.columns:   # not timed runs (gpu_sort/balance.csv, bench/crew_balance.py)
            continue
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


def ref_line(ax, y, text, x, below=False):
    ax.axhline(y, color=CEILING, lw=1.2, ls="--", zorder=0)
    ax.annotate(text, (x, y), xytext=(0, -4 if below else 4), textcoords="offset points",
                va="top" if below else "baseline", fontsize=8, color=TEXT2)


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


# --- gpu-sort --------------------------------------------------------------

SEQ_SORTS = {  # variant -> (label, color, line style, label above the line?)
    "mergesort": ("MERGESORT, 1 P-core", "#666666", "--", False),
    "quicksort": ("QUICKSORT, 1 P-core", "#8c8c8c", "-.", True),
    "qsort": ("C qsort, 1 P-core", "#b3b3b3", ":", False),
}
SORT_SERIES = {  # column -> (label, color, marker)
    "total_ms": ("GPU with transfers", "#f47230", "s"),
    "kernel_ms": ("GPU kernels (local sort + rounds)", "#257de0", "o"),
    "local_sort_ms": ("local QUICKSORT kernel", "#f2a600", "D"),
    "rounds_ms": ("all merge rounds (V + merge)", "#00b894", "^"),
}
SORT_PHASES = [  # stacked segments: column, label, color
    ("h2d_ms", "copy keys to GPU", "#f2a600"),
    ("local_sort_ms", "local QUICKSORT", "#ee7fac"),
    ("rounds_ms", "merge rounds (one segment each)", "#257de0"),
    ("d2h_ms", "copy keys back", "#8c8c8c"),
]


def sort_rows(folder):
    """(GPU rows on the flights, GPU rows on random keys, sequential rows)."""
    df = load(folder)
    flights = df["dataset"].str.contains("flights")
    gpu = df[df["implementation"] == "cuda"].copy()
    seq = df[(df["implementation"] == "seq") & flights]
    if gpu.empty or seq.empty:
        raise SystemExit(f"need GPU rows and seq rows in {folder}")
    gpu["rounds_ms"] = gpu["v_ms"] + gpu["merge_ms"]
    gpu["round_list"] = gpu["round_ms"].map(
        lambda s: [float(x) for x in str(s).split(";") if x not in ("", "nan")])
    gpu["launch"] = (gpu["blocks"].astype(int).astype(str) + "x"
                     + gpu["threads_per_block"].astype(int).astype(str))
    return gpu[gpu["dataset"].str.contains("flights")], gpu[gpu["source"] == "random"], seq


def sort_series(gpu, n):
    """The p series at n: 256 threads per block (p = 256 is 1x256)."""
    r = gpu[(gpu["n"] == n) & (gpu["threads_per_block"] == 256)]
    return r.sort_values("p")


def seq_sort(seq, variant, n):
    r = seq[(seq["variant"] == variant) & (seq["n"] == n)]
    if len(r) != 1:
        raise SystemExit(f"expected one seq {variant} row at n={n}, got {len(r)}")
    return r.iloc[0]["median_ms"]


def plot_sort_time(gpu, seq, out):
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 4.8))
    n = gpu["n"].max()
    rows = sort_series(gpu, n)
    for col, (label, color, marker) in SORT_SERIES.items():
        ax0.plot(rows["p"], rows[col], color=color, marker=marker, ms=4, label=label)
    for v, (label, color, ls, above) in SEQ_SORTS.items():
        t = seq_sort(seq, v, n)
        ax0.axhline(t, color=color, ls=ls, lw=1.2, zorder=0)
        ax0.annotate(f"{label} ({t / 1e3:.2f} s)", (rows["p"].max() * 1.3, t),
                     xytext=(0, 3 if above else -3), textcoords="offset points", ha="right",
                     va="bottom" if above else "top", fontsize=8, color=TEXT2)
    best = rows.loc[rows["kernel_ms"].idxmin()]
    ax0.annotate(f"{best['kernel_ms']:.0f} ms ({best['launch']})", (best["p"], best["kernel_ms"]),
                 xytext=(0, -12), textcoords="offset points", ha="center", va="top", fontsize=8,
                 color=TEXT)
    p_axis(ax0, 2**8, 2**24)
    ax0.set_yscale("log")
    ax0.set_xlabel("p = CUDA threads (PRAM processors), 256 per block")
    ax0.set_ylabel("median time (ms, log scale)")
    ax0.set_title(f"All flights, n = {size_label(n)}", loc="left")
    ax0.legend(loc="lower left", fontsize=8)

    sizes = sorted(gpu["n"].unique())
    best_k = [gpu[gpu["n"] == m]["kernel_ms"].min() for m in sizes]
    best_t = [gpu[gpu["n"] == m]["total_ms"].min() for m in sizes]
    ax1.plot(sizes, best_t, color=SORT_SERIES["total_ms"][1], marker="s", ms=4,
             label="GPU with transfers, best launch")
    ax1.plot(sizes, best_k, color=SORT_SERIES["kernel_ms"][1], marker="o", ms=4,
             label="GPU kernels, best launch")
    for v, (label, color, ls, _) in SEQ_SORTS.items():
        ax1.plot(sizes, [seq_sort(seq, v, m) for m in sizes], color=color, ls=ls, lw=1.5,
                 marker=".", label=label)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks(sizes, [size_label(m) for m in sizes])
    ax1.minorticks_off()
    ax1.set_xlabel("n (first n flights)")
    ax1.set_title("Best launch at each n vs the sequential sorts", loc="left")
    ax1.legend(loc="upper left", fontsize=8)
    fig.suptitle("CREW SORT on the RTX 5070 Laptop (flights by arrival delay)",
                 x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "gpu_sort_time.png"))
    plt.close(fig)


ROUND_LAUNCHES = ["32x128", "256x256", "4096x256", "16384x256", "65536x256"]


def plot_sort_rounds(gpu, rnd, bw, out):
    n = gpu["n"].max()
    rows = gpu[gpu["n"] == n].set_index("launch")
    rnd = rnd[rnd["n"] == n].set_index("launch")
    launches = [l for l in ROUND_LAUNCHES if l in rows.index]
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.2, 1]})
    for y, l in enumerate(launches[::-1]):
        r = rows.loc[l]
        left = 0
        for col, _, color in SORT_PHASES:
            if col == "rounds_ms":
                for u, w in enumerate(r["round_list"]):
                    ax0.barh(y, w, left=left, color=color if u % 2 == 0 else "#519ced",
                             height=0.6, linewidth=0)
                    left += w
                # V is inside each round's time; the rounds' sum is kernel - local sort.
            else:
                ax0.barh(y, r[col], left=left, color=color, height=0.6, linewidth=0)
                left += r[col]
        ax0.annotate(f"{r['total_ms']:.0f} ms", (left, y), xytext=(4, 0), textcoords="offset points",
                     va="center", fontsize=8, color=TEXT)
    ax0.set_yticks(range(len(launches)),
                   [f"{l}\np = {p_label(rows.loc[l, 'p'])}, {int(rows.loc[l, 'rounds'])} rounds"
                    for l in launches[::-1]])
    ax0.grid(axis="y", visible=False)
    ax0.set_xlabel("ms (medians)")
    ax0.set_title(f"Where the time goes, n = {size_label(n)}", loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in SORT_PHASES]
    ax0.legend(handles, [lbl for _, lbl, _ in SORT_PHASES], loc="lower right", fontsize=8)

    ramp = ["#9dc8f7", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]   # blue, light -> dark
    for l, color in zip(launches, ramp[-len(launches):]):
        rl = rows.loc[l, "round_list"]
        ax1.plot(range(1, len(rl) + 1), rl, color=color, marker="o", ms=3,
                 label=f"{l} (p = {p_label(rows.loc[l, 'p'])})")
        if l in rnd.index:   # the same launch on random keys, for contrast
            rr = rnd.loc[l, "round_list"]
            ax1.plot(range(1, len(rr) + 1), rr, color=color, ls="--", lw=1.2)
    ceil, probe_n = gpu_copy_ceiling(bw, n)
    floor = 16 * n / (ceil * 1e9) * 1e3
    ref_line(ax1, floor, f"copy-bandwidth floor: 16 bytes x n at {ceil:.0f} GB/s ({floor:.2f} ms)", 1)
    ax1.set_xlabel("merge round (sequences of 2^(round-1) chunks merged in pairs)")
    ax1.set_ylabel("round time, V + merge (ms)")
    ax1.set_ylim(bottom=0)
    ax1.set_title("Each round reads and writes all n keys (dashed: random keys)", loc="left")
    ax1.legend(loc="lower right", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "gpu_sort_rounds.png"))
    plt.close(fig)


# --- gpu-sort-v1 -----------------------------------------------------------

V1_VARIANTS = {  # variant column -> (label, color, marker); palette order, fixed
    "crew-sort": ("v0 (M6)", "#257de0", "o"),
    "crew-sort-net": ("net: network for chunks <= 32", "#f47230", "s"),
    "crew-sort-block": ("block: in-block rounds, global memory", "#00b894", "^"),
    "crew-sort-shared": ("shared: in-block rounds, shared memory", "#f2a600", "D"),
    "crew-sort-shared-net": ("shared-net: shared + network", "#ee7fac", "v"),
}
V1_PHASES = [  # stacked segments: column, label, color
    ("h2d_ms", "copy keys to GPU", "#f2a600"),
    ("local_sort_ms", "local sort (+ in-block rounds)", "#ee7fac"),
    ("v_ms", "global rounds: pivots + V", "#519ced"),
    ("merge_ms", "global rounds: Q(i) + merge", "#257de0"),
    ("d2h_ms", "copy keys back", "#8c8c8c"),
]


def v1_rows(folder):
    """(GPU rows on the flights, GPU rows on random keys), all variants."""
    df = load(folder)
    gpu = df[df["implementation"] == "cuda"].copy()
    if gpu.empty:
        raise SystemExit(f"no GPU rows in {folder}")
    gpu["launch"] = (gpu["blocks"].astype(int).astype(str) + "x"
                     + gpu["threads_per_block"].astype(int).astype(str))
    # In-block rounds have no global kernels, so their round_ms entries are empty.
    gpu["block_rounds"] = gpu["round_ms"].map(
        lambda s: sum(x in ("", "nan") for x in str(s).split(";")))
    return gpu[gpu["dataset"].str.contains("flights")], gpu[gpu["source"] == "random"]


def v1_series(gpu, variant, n, threads=256):
    r = gpu[(gpu["variant"] == variant) & (gpu["n"] == n) & (gpu["threads_per_block"] == threads)]
    return r.sort_values("p")


def plot_v1_time(gpu, rnd, out):
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 4.8))
    n = gpu["n"].max()
    for v, (label, color, marker) in V1_VARIANTS.items():
        r = v1_series(gpu, v, n)
        if r.empty:
            continue
        ax0.plot(r["p"], r["kernel_ms"], color=color, marker=marker, ms=5, label=label)
        rr = v1_series(rnd, v, n)
        if not rr.empty:
            ax0.plot(rr["p"], rr["kernel_ms"], color=color, ls="--", lw=1.2)
    p_axis(ax0, 2**12, 2**24)
    ax0.set_yscale("log")
    yt = [80, 100, 150, 200, 300, 400, 600]
    ax0.set_yticks(yt, [str(t) for t in yt])
    ax0.minorticks_off()
    ax0.set_xlabel("p = CUDA threads (PRAM processors), 256 per block")
    ax0.set_ylabel("kernel time, median (ms, log scale)")
    ax0.set_title(f"All flights, n = {size_label(n)} (dashed: random keys)", loc="left")
    ax0.legend(loc="upper right", fontsize=8)

    ps = sorted(gpu[gpu["threads_per_block"] != 256]["p"].unique())
    p_shape = 2**22 if 2**22 in ps or not ps else ps[len(ps) // 2]
    for v, (label, color, marker) in V1_VARIANTS.items():
        r = gpu[(gpu["variant"] == v) & (gpu["n"] == n) & (gpu["p"] == p_shape)]
        r = r.sort_values("threads_per_block")
        if not r.empty:
            ax1.plot(r["threads_per_block"], r["kernel_ms"], color=color, marker=marker, ms=5,
                     label=label)
    ticks = [32, 64, 128, 256, 512, 1024]
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ticks, [str(t) for t in ticks])
    ax1.minorticks_off()
    ax1.set_xlabel("threads per block (in-block rounds = log2 of it)")
    ax1.set_ylabel("kernel time, median (ms)")
    ax1.set_ylim(bottom=0)
    ax1.set_title(f"Block shape at p = {p_label(p_shape)}, all flights", loc="left")
    fig.suptitle("CREW SORT v1 variants on the RTX 5070 Laptop", x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "gpu_sort_v1_time.png"))
    plt.close(fig)


def plot_v1_phases(gpu, rnd, out):
    n = gpu["n"].max()
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.3, 1]})
    names = [v for v in V1_VARIANTS if not gpu[(gpu["variant"] == v) & (gpu["n"] == n)].empty]
    for y, v in enumerate(names[::-1]):
        rows = gpu[(gpu["variant"] == v) & (gpu["n"] == n)]
        r = rows.loc[rows["kernel_ms"].idxmin()]
        left = 0
        for col, _, color in V1_PHASES:
            ax0.barh(y, r[col], left=left, color=color, height=0.6, edgecolor="white",
                     linewidth=1)
            left += r[col]
        ax0.annotate(f"{r['total_ms']:.1f} ms (kernels {r['kernel_ms']:.1f})", (left, y),
                     xytext=(4, 0), textcoords="offset points", va="center", fontsize=8,
                     color=TEXT)
    def label(v):
        r = gpu[(gpu["variant"] == v) & (gpu["n"] == n)].sort_values("kernel_ms").iloc[0]
        name = "v0" if v == "crew-sort" else v.replace("crew-sort-", "")
        inb = f", {int(r['block_rounds'])} of {int(r['rounds'])} rounds in-block" \
            if r["block_rounds"] else f", {int(r['rounds'])} rounds"
        return f"{name}\n{r['launch']}{inb}"
    ax0.set_yticks(range(len(names)), [label(v) for v in names[::-1]])
    ax0.grid(axis="y", visible=False)
    ax0.set_xlabel("ms (medians)")
    ax0.set_xlim(right=ax0.get_xlim()[1] * 1.25)
    ax0.set_title(f"Where the time goes at each variant's best launch, n = {size_label(n)}",
                  loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in V1_PHASES]
    ax0.legend(handles, [lbl for _, lbl, _ in V1_PHASES], loc="upper center",
               bbox_to_anchor=(0.45, -0.13), ncol=3, fontsize=8)

    sizes = sorted(gpu["n"].unique())
    best_v0 = {m: gpu[(gpu["variant"] == "crew-sort") & (gpu["n"] == m)]["kernel_ms"].min()
               for m in sizes}
    for v, (label, color, marker) in V1_VARIANTS.items():
        if v == "crew-sort":
            continue
        ys = [best_v0[m] / gpu[(gpu["variant"] == v) & (gpu["n"] == m)]["kernel_ms"].min()
              for m in sizes]
        ax1.plot(sizes, ys, color=color, marker=marker, ms=5, label=label)
        rv0 = rnd[(rnd["variant"] == "crew-sort") & (rnd["n"] == n)]["kernel_ms"].min()
        rv = rnd[(rnd["variant"] == v) & (rnd["n"] == n)]["kernel_ms"].min()
        if rv == rv and rv0 == rv0:   # not NaN
            ax1.plot([n * 1.12], [rv0 / rv], color=color, marker=marker, ms=6, ls="",
                     markerfacecolor="white")
    ax1.axhline(1, color=CEILING, lw=1.2, ls="--", zorder=0)
    ax1.annotate("v0 (M6)", (sizes[0], 1), xytext=(0, 4), textcoords="offset points",
                 fontsize=8, color=TEXT2)
    ax1.set_xscale("log")
    ax1.set_xticks(sizes, [size_label(m) for m in sizes])
    ax1.minorticks_off()
    ax1.set_xlabel("n (first n flights; hollow markers: 60.4 M random keys)")
    ax1.set_ylabel("speedup of best kernel time over v0's best")
    ax1.set_title("Best launch vs best launch, at each n", loc="left")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "gpu_sort_v1_phases.png"))
    plt.close(fig)


# --- omp-sort --------------------------------------------------------------

THREAD_TICKS = [1, 4, 8, 12, 16, 20, 24, 32, 48]


def omp_sort_rows(folder):
    """(OpenMP CREW SORT rows, sequential rows), each with a "flights" column."""
    df = load(folder)
    df["flights"] = df["dataset"].str.contains("flights")
    omp = df[df["implementation"] == "omp"].copy()
    seq = df[df["implementation"] == "seq"]
    if omp.empty or seq.empty:
        raise SystemExit(f"need omp rows and seq rows in {folder}")
    omp["rounds_ms"] = omp["v_ms"] + omp["merge_ms"]
    omp["round_list"] = omp["round_ms"].map(
        lambda s: [float(x) for x in str(s).split(";") if x not in ("", "nan")])
    return omp, seq


def seq_sort_at(seq, variant, n, flights=True):
    return seq_sort(seq[seq["flights"] == flights], variant, n)


def thread_axis(ax):
    ax.set_xticks(THREAD_TICKS)
    ax.set_xlim(0, 50)


def plot_omp_sort_speedup(omp, seq, out):
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    flights = omp[omp["flights"] & (omp["variant"] == "crew-sort-branchy")]
    n = flights["n"].max()
    qs = seq_sort_at(seq, "quicksort", n)
    full = flights[flights["n"] == n]
    for cfg, (label, color, marker) in CONFIGS.items():
        r = full[full["config"] == cfg].sort_values("threads")
        if not r.empty:
            ax0.plot(r["threads"], qs / r["median_ms"], color=color, marker=marker, ms=4,
                     label=label)
    best = full.loc[full["median_ms"].idxmin()]
    ax0.annotate(f"{qs / best['median_ms']:.1f}x, {best['median_ms']:.0f} ms\n"
                 f"({best['config']}, {best['threads']} threads)",
                 (best["threads"], qs / best["median_ms"]), xytext=(10, 12),
                 textcoords="offset points", ha="left", va="bottom", fontsize=8, color=TEXT)
    for v, (label, color, ls, _) in SEQ_SORTS.items():
        if v == "quicksort":
            continue
        y = qs / seq_sort_at(seq, v, n)
        above = v == "mergesort"   # the faster one on top, qsort's label under its line
        ax0.axhline(y, color=color, ls=ls, lw=1.2, zorder=0)
        ax0.annotate(label, (49, y), xytext=(0, 3 if above else -3), textcoords="offset points",
                     ha="right", va="baseline" if above else "top", fontsize=8, color=TEXT2)
    core_guides(ax0)
    thread_axis(ax0)
    ax0.set_title(f"All flights, n = {size_label(n)}, by thread placement", loc="left")
    ax0.set_xlabel("threads (PRAM processors)")
    ax0.set_ylabel("speedup over SEQUENTIAL QUICKSORT (1 P-core)")
    ax0.legend(loc="lower right", bbox_to_anchor=(1, 0.1), fontsize=8)

    runs = omp[omp["config"].isin([SIZES_CONFIG, "sizes"]) & omp["flights"]
               & (omp["variant"] == "crew-sort-branchy")]
    sizes = sorted(runs["n"].unique())
    ramp = ["#9dc8f7", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]   # blue, light -> dark
    for m, color in zip(sizes, ramp[-len(sizes):]):
        r = runs[runs["n"] == m].sort_values("threads")
        ax1.plot(r["threads"], seq_sort_at(seq, "quicksort", m) / r["median_ms"], color=color,
                 marker="o", ms=3, label=f"flights, n = {size_label(m)}")
    rnd = omp[~omp["flights"] & (omp["variant"] == "crew-sort-branchy")].sort_values("threads")
    if not rnd.empty:
        m = rnd["n"].max()
        ax1.plot(rnd["threads"], seq_sort_at(seq, "quicksort", m, False) / rnd["median_ms"],
                 color="#f47230", ls="--", marker="s", ms=3,
                 label=f"random keys, n = {size_label(m)}")
    core_guides(ax1)
    thread_axis(ax1)
    ax1.set_title("By input size (close, OMP_WAIT_POLICY=active)", loc="left")
    ax1.set_xlabel("threads")
    handles, labels = ax1.get_legend_handles_labels()
    ax1.legend(handles[::-1], labels[::-1], loc="lower right", fontsize=8)
    ax0.set_ylim(bottom=0)
    fig.suptitle("CREW SORT on 24 cores (OpenMP), flights by arrival delay",
                 x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "omp_sort_speedup.png"))
    plt.close(fig)


OMP_ROUND_THREADS = [4, 8, 16, 24, 48]


def plot_omp_sort_phases(omp, seq, bw, out):
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 4.8))
    rows = omp[(omp["config"] == SIZES_CONFIG) & omp["flights"]
               & (omp["variant"] == "crew-sort-branchy")]
    n = rows["n"].max()
    rows = rows[rows["n"] == n].sort_values("threads")
    ax0.plot(rows["threads"], rows["median_ms"], color="#257de0", marker="o", ms=4,
             label="CREW SORT, total")
    ax0.plot(rows["threads"], rows["local_sort_ms"], color="#f2a600", marker="D", ms=4,
             label="local QUICKSORT step")
    r = rows[rows["rounds"] > 0]
    ax0.plot(r["threads"], r["rounds_ms"], color="#00b894", marker="^", ms=4,
             label="all merge rounds (pivots + merges)")
    qs = seq_sort_at(seq, "quicksort", n)
    ideal = rows[rows["threads"] <= ALL_CORES]
    ax0.plot(ideal["threads"], qs / ideal["threads"], color=CEILING, ls=":", lw=1.5,
             label="SEQUENTIAL QUICKSORT / threads")
    ms = seq_sort_at(seq, "mergesort", n)
    ax0.axhline(ms, color=SEQ_SORTS["mergesort"][1], ls="--", lw=1.2, zorder=0)
    ax0.annotate(f"MERGESORT, 1 P-core ({ms / 1e3:.2f} s)", (49, ms), xytext=(0, 3),
                 textcoords="offset points", ha="right", fontsize=8, color=TEXT2)
    core_guides(ax0)
    thread_axis(ax0)
    ax0.set_yscale("log")
    ax0.set_xlabel("threads (close, OMP_WAIT_POLICY=active)")
    ax0.set_ylabel("median time (ms, log scale)")
    ax0.set_title(f"Where the time goes, all flights (n = {size_label(n)})", loc="left")
    ax0.legend(loc="upper right", bbox_to_anchor=(1, 0.84), fontsize=8)

    by_p = rows.set_index("threads")
    shown = [p for p in OMP_ROUND_THREADS if p in by_p.index]
    ramp = ["#9dc8f7", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]   # blue, light -> dark
    for p, color in zip(shown, ramp[-len(shown):]):
        rl = by_p.loc[p, "round_list"]
        ax1.plot(range(1, len(rl) + 1), rl, color=color, marker="o", ms=3,
                 label=f"{p} threads")
    ceil, probe_n = copy_ceiling(bw, n)
    best = ceil["gbps"].max()
    floor = 16 * n / (best * 1e9) * 1e3
    ref_line(ax1, floor, f"copy-bandwidth floor: 16 bytes x n at {best:.0f} GB/s "
             f"({floor:.1f} ms)", 1, below=True)
    ax1.set_xlabel("merge round (sequences of 2^(round-1) chunks merged in pairs)")
    ax1.set_ylabel("round time, pivots + merges (ms)")
    ax1.set_ylim(bottom=0)
    ax1.set_title("Each round reads and writes all n keys", loc="left")
    ax1.legend(loc="lower right", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "omp_sort_phases.png"))
    plt.close(fig)


# --- gpu-libsort -----------------------------------------------------------

LIB_SERIES = {  # variant column -> (label, color, marker); the CREW SORT colors as in gpu-sort-v1
    "crew-sort": ("CREW SORT v0 (M6)", "#257de0", "o"),
    "crew-sort-shared-net": ("CREW SORT shared-net (M7)", "#ee7fac", "v"),
    "thrust-merge": ("Thrust sort + comparator (merge)", "#f2a600", "D"),
    "cub-merge": ("CUB DeviceMergeSort", "#008a17", "P"),
    "thrust": ("Thrust sort (radix)", "#f47230", "s"),
    "cub-radix": ("CUB DeviceRadixSort", "#00b894", "^"),
}


def libsort_rows(folder, omp_folder):
    """(GPU rows from <folder>/{crew,libs}.csv, OpenMP rows, sequential rows),
    each with a "flights" column."""
    gpu = load(folder)
    omp = load(omp_folder)
    for d in (gpu, omp):
        d["flights"] = d["dataset"].str.contains("flights")
    seq = omp[omp["implementation"] == "seq"]
    omp = omp[omp["implementation"] == "omp"]
    if gpu.empty or seq.empty or omp.empty:
        raise SystemExit(f"need GPU rows in {folder}, omp and seq rows in {omp_folder}")
    # The latest row per (variant, input), in case a part was rerun.
    gpu = gpu.drop_duplicates(["variant", "dataset", "n"], keep="last")
    return gpu, omp, seq


def plot_libsort(gpu, omp, seq, out):
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.1]})
    fl = gpu[gpu["flights"]]
    sizes = sorted(fl["n"].unique())
    for v, (label, color, marker) in LIB_SERIES.items():
        r = fl[fl["variant"] == v].sort_values("n")
        if not r.empty:
            ax0.plot(r["n"], r["kernel_ms"], color=color, marker=marker, ms=5, label=label)
    # The copies alone (h2d + d2h), the same for every GPU sort: from the radix rows.
    cp = fl[fl["variant"] == "cub-radix"].sort_values("n")
    ax0.plot(cp["n"], cp["h2d_ms"] + cp["d2h_ms"], color=CEILING, ls="--", lw=1.2,
             label="copies alone (h2d + d2h)")
    ax0.set_xscale("log")
    ax0.set_yscale("log")
    ax0.set_xticks(sizes, [size_label(m) for m in sizes])
    ax0.minorticks_off()
    yt = [0.2, 0.5, 1, 2, 5, 10, 20, 50, 100]
    ax0.set_yticks(yt, [f"{t:g}" for t in yt])
    ax0.set_xlabel("n (first n flights)")
    ax0.set_ylabel("GPU kernel time, median (ms, log scale)")
    ax0.set_title("GPU sorts on the flights: kernels only", loc="left")
    ax0.legend(loc="upper left", fontsize=8)

    n = max(sizes)
    rows = []   # (label, ms on the flights, ms on random keys, color)
    for v, label in (("quicksort", "QUICKSORT, 1 P-core"), ("mergesort", "MERGESORT, 1 P-core")):
        rows.append((label, seq_sort_at(seq, v, n), seq_sort_at(seq, v, n, False), "#b3b3b3"))
    ob = {f: omp[(omp["flights"] == f) & (omp["n"] == n)] for f in (True, False)}
    ob = {f: d.loc[d["median_ms"].idxmin()] for f, d in ob.items() if not d.empty}
    rows.append((f"OpenMP CREW SORT, best ({int(ob[True]['threads'])} threads)",
                 ob[True]["median_ms"], ob[False]["median_ms"] if False in ob else None, "#8c8c8c"))
    for v, (label, color, _) in LIB_SERIES.items():
        r = gpu[(gpu["variant"] == v) & (gpu["n"] == n)]
        f, rr = r[r["flights"]], r[~r["flights"]]
        if not f.empty:
            rows.append((label + ", with copies", f["total_ms"].iloc[0],
                         rr["total_ms"].iloc[0] if not rr.empty else None, color))
    base = seq_sort_at(seq, "mergesort", n)
    base_r = seq_sort_at(seq, "mergesort", n, False)
    ys = range(len(rows))[::-1]
    for y, (label, t, tr, color) in zip(ys, rows):
        ax1.barh(y + 0.18, base / t, height=0.36, color=color)
        ax1.annotate(f"{base / t:.1f}x  ({t:,.0f} ms)" if t >= 10 else f"{base / t:.1f}x  ({t:.1f} ms)",
                     (base / t, y + 0.18), xytext=(4, 0), textcoords="offset points",
                     va="center", fontsize=8, color=TEXT)
        if tr is not None:
            ax1.barh(y - 0.18, base_r / tr, height=0.36, color=color, alpha=0.45)
            ax1.annotate(f"{base_r / tr:.1f}x", (base_r / tr, y - 0.18), xytext=(4, 0),
                         textcoords="offset points", va="center", fontsize=7, color=TEXT2)
    ax1.set_yticks(list(ys), [r[0] for r in rows], fontsize=8)
    ax1.grid(axis="y", visible=False)
    ax1.set_xlim(right=ax1.get_xlim()[1] * 1.18)
    ax1.set_xlabel("speedup over MERGESORT on the same input (1 P-core)")
    ax1.set_title(f"n = {size_label(n)}, end to end (dark: flights, light: random keys)",
                  loc="left")
    fig.suptitle("CREW SORT against library GPU sorts, RTX 5070 Laptop", x=0.01, ha="left",
                 color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "gpu_libsort.png"))
    plt.close(fig)


# --- summary (M9) -------------------------------------------------------------

SUMMARY_SORTS = [  # (variant or key, label, color, marker, line style)
    ("mergesort", "MERGESORT, 1 P-core", "#666666", ".", "--"),
    ("quicksort", "QUICKSORT, 1 P-core", "#b3b3b3", ".", "-."),
    ("omp", "OpenMP CREW SORT, fastest p", "#f47230", "s", "-"),
    ("crew-sort", "CUDA CREW SORT v0", "#257de0", "o", "-"),
    ("crew-sort-shared-net", "CUDA CREW SORT shared-net", "#ee7fac", "v", "-"),
    ("cub-merge", "CUB DeviceMergeSort", "#008a17", "P", "-"),
    ("cub-radix", "CUB DeviceRadixSort", "#00b894", "^", "-"),
]
SUMMARY_MERGES = [  # (key, label, color, marker, line style)
    ("seq", "SEQUENTIAL MERGE, 1 P-core", "#666666", ".", "--"),
    ("omp", "OpenMP CREW MERGE, fastest p", "#f47230", "s", "-"),
    ("cuda", "CUDA CREW MERGE", "#257de0", "o", "-"),
]
KERNELS_ONLY = ":"   # line style of the GPU kernels-only series (marker: diamond)


def fastest(rows, by, col):
    """For each value of by, the row with the smallest col."""
    return rows.loc[rows.groupby(by)[col].idxmin()].sort_values(by)


def summary_sorts(results):
    """{key: rows by n} on the flights, end to end ("ms") and, for the GPU,
    kernels only ("kernel_ms"); "copies": h2d + d2h alone (from the radix rows)."""
    gpu, omp, seq = libsort_rows(os.path.join(results, "gpu_libsort"),
                                 os.path.join(results, "omp_sort"))
    gpu, omp, seq = gpu[gpu["flights"]], omp[omp["flights"]], seq[seq["flights"]]
    out = {}
    for v in ("mergesort", "quicksort"):
        out[v] = seq[seq["variant"] == v].assign(ms=lambda d: d["median_ms"]).sort_values("n")
    out["omp"] = fastest(omp, "n", "median_ms").assign(ms=lambda d: d["median_ms"])
    for v in ("crew-sort", "crew-sort-shared-net", "cub-merge", "cub-radix"):
        out[v] = gpu[gpu["variant"] == v].assign(ms=lambda d: d["total_ms"]).sort_values("n")
    r = out["cub-radix"]
    out["copies"] = r.assign(ms=r["h2d_ms"] + r["d2h_ms"])
    out["base"] = fastest(seq, "n", "median_ms").assign(ms=lambda d: d["median_ms"])
    return out


def summary_merges(results):
    """{(key, source): rows by n}: random keys and Spotify A + B, end to end
    ("ms"); "cuda" also has kernel_ms (each the fastest launch for that column);
    "copies": h2d + d2h at the fastest end-to-end launch."""
    cpu = load(os.path.join(results, "omp_scaling"))
    gpu = load(os.path.join(results, "gpu_merge"))
    seq = cpu[(cpu["implementation"] == "seq") & cpu["variant"].str.startswith("merge-")]
    crew = gpu[gpu["variant"] == "crew-merge"]
    out = {}
    for source in ("random", "spotify"):
        s = fastest(seq[seq["source"] == source], "n", "median_ms")
        out[("seq", source)] = s.assign(ms=s["median_ms"])
        out[("base", source)] = out[("seq", source)]
        o = cpu[(cpu["implementation"] == "omp") & (cpu["source"] == source)]
        out[("omp", source)] = fastest(o, "n", "median_ms").assign(ms=lambda d: d["median_ms"])
        c = crew[crew["source"] == source]
        t = fastest(c, "n", "total_ms")
        out[("cuda", source)] = t.assign(ms=t["total_ms"])
        out[("cuda-kernels", source)] = fastest(c, "n", "kernel_ms").assign(ms=lambda d: d["kernel_ms"])
        out[("copies", source)] = t.assign(ms=t["h2d_ms"] + t["d2h_ms"])
    return out


def size_axis(ax, sizes):
    ax.set_xscale("log")
    ax.set_xticks(sizes, [size_label(m) for m in sizes])
    ax.minorticks_off()


def log_ticks(ax, lo, hi):
    ticks = [m * 10**e for e in range(-2, 6) for m in (1, 2, 5) if lo <= m * 10**e <= hi]
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()


def end_labels(ax, items, gap=1.13):
    """Labels right of each series' last point, (x, y, text, color), moved apart
    on a log y axis so that neighbours are at least a factor gap apart."""
    items = sorted(items, key=lambda t: t[1])
    ys = [t[1] for t in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] * gap)
    for (x, y, text, color), ya in zip(items, ys):
        ax.annotate(text, (x, y), xytext=(x * 1.1, ya), textcoords="data", va="center",
                    fontsize=8, color=color)


def speedup(rows, base):
    """rows joined with base on n: (n, base ms / ms), only where both exist."""
    j = rows[["n", "ms"]].merge(base[["n", "ms"]], on="n", suffixes=("", "_base"))
    return j["n"], j["ms_base"] / j["ms"]


def plot_summary_time(sorts, merges, out):
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 5.2))
    for key, label, color, marker, ls in SUMMARY_SORTS:
        r = sorts[key]
        ax0.plot(r["n"], r["ms"], color=color, marker=marker, ms=5, ls=ls, label=label)
    r = sorts["crew-sort-shared-net"]
    ax0.plot(r["n"], r["kernel_ms"], color="#ee7fac", marker="D", ms=4, ls=KERNELS_ONLY, lw=1.5,
             label="CUDA CREW SORT shared-net, kernels only")
    r = sorts["copies"]
    ax0.plot(r["n"], r["ms"], color=CEILING, ls="--", lw=1.2, label="PCIe copies alone (h2d + d2h)")
    size_axis(ax0, sorted(sorts["mergesort"]["n"].unique()))
    ax0.set_yscale("log")
    log_ticks(ax0, 0.1, 5000)
    ax0.set_ylim(0.02, 6000)
    ax0.set_xlabel("n (first n flights)")
    ax0.set_ylabel("median time (ms, log scale)")
    ax0.set_title("Sorting the flights by arrival delay", loc="left")
    ax0.legend(loc="lower right", fontsize=8)

    for key, label, color, marker, ls in SUMMARY_MERGES:
        r = merges[(key, "random")]
        ax1.plot(r["n"], r["ms"], color=color, marker=marker, ms=5, ls=ls, label=label)
        s = merges[(key, "spotify")]
        ax1.plot(s["n"], s["ms"], color=color, marker="o" if marker == "." else marker, ms=7,
                 ls="none", mfc="white")
    r, s = merges[("cuda-kernels", "random")], merges[("cuda-kernels", "spotify")]
    ax1.plot(r["n"], r["ms"], color="#257de0", marker="D", ms=4, ls=KERNELS_ONLY, lw=1.5,
             label="CUDA CREW MERGE, kernels only")
    ax1.plot(s["n"], s["ms"], color="#257de0", marker="D", ms=6, ls="none", mfc="white")
    r = merges[("copies", "random")]
    ax1.plot(r["n"], r["ms"], color=CEILING, ls="--", lw=1.2, label="PCIe copies alone (h2d + d2h)")
    ax1.plot([], [], color=TEXT2, marker="o", ms=7, ls="none", mfc="white",
             label="hollow markers: Spotify A + B (real data)")
    size_axis(ax1, sorted(merges[("seq", "random")]["n"].unique()))
    ax1.set_yscale("log")
    log_ticks(ax1, 0.05, 1000)
    ax1.set_xlabel("n = r + s (lines: random keys)")
    ax1.set_title("Merging two sorted lists", loc="left")
    ax1.legend(loc="upper left", fontsize=8)
    fig.suptitle("Every method, end to end (data starts and ends in host memory): "
                 "Core Ultra 9 275HX + RTX 5070 Laptop", x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "summary_time.png"))
    plt.close(fig)


def plot_summary_speedup(sorts, merges, out):
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 5.2))
    kernels = sorts["crew-sort-shared-net"].assign(ms=lambda d: d["kernel_ms"])
    series = [(sorts[k], label, color, marker, ls) for k, label, color, marker, ls in SUMMARY_SORTS[2:]]
    series.append((kernels, "CUDA CREW SORT shared-net, kernels only", "#ee7fac", "D", KERNELS_ONLY))
    labels = []
    for rows, label, color, marker, ls in series:
        n, x = speedup(rows, sorts["base"])
        ax0.plot(n, x, color=color, marker=marker, ms=4 if ls == KERNELS_ONLY else 5, ls=ls,
                 lw=1.5 if ls == KERNELS_ONLY else 2, label=label)
        labels.append((n.iloc[-1], x.iloc[-1], f"{x.iloc[-1]:.1f}x", color))
    end_labels(ax0, labels)
    base = sorts["base"]
    names = sorted(base["variant"].unique())
    size_axis(ax0, sorted(base["n"].unique()))
    ax0.set_yscale("log")
    log_ticks(ax0, 5, 200)
    ax0.set_ylim(5, 250)
    ax0.set_xlabel("n (first n flights)")
    ax0.set_ylabel("speedup over the fastest sequential method (log scale)")
    ax0.set_title(f"Sort: over {' / '.join(v.upper() for v in names)} on 1 P-core, same n",
                  loc="left")
    ax0.legend(loc="upper left", fontsize=8)

    labels = []
    merge_series = SUMMARY_MERGES[1:] + [
        ("cuda-kernels", "CUDA CREW MERGE, kernels only", "#257de0", "D", KERNELS_ONLY)]
    for key, label, color, marker, ls in merge_series:
        thin = ls == KERNELS_ONLY
        n, x = speedup(merges[(key, "random")], merges[("base", "random")])
        ax1.plot(n, x, color=color, marker=marker, ms=4 if thin else 5, ls=ls, lw=1.5 if thin else 2,
                 label=label)
        labels.append((n.iloc[-1], x.iloc[-1], f"{x.iloc[-1]:.2g}x", color))
        n, x = speedup(merges[(key, "spotify")], merges[("base", "spotify")])
        ax1.plot(n, x, color=color, marker=marker, ms=6 if thin else 7, ls="none", mfc="white")
    end_labels(ax1, labels)
    ax1.plot([], [], color=TEXT2, marker="o", ms=7, ls="none", mfc="white",
             label="hollow markers: Spotify A + B (real data)")
    size_axis(ax1, sorted(merges[("base", "random")]["n"].unique()))
    ax1.set_yscale("log")
    log_ticks(ax1, 0.5, 100)
    ax1.set_ylim(0.5, 120)
    ax1.axhline(1, color=CEILING, lw=1, ls="--", zorder=0)
    ax1.annotate("as fast as sequential", (1, 1), xycoords=("axes fraction", "data"),
                 xytext=(-3, -3), textcoords="offset points", ha="right", va="top",
                 fontsize=8, color=TEXT2)
    ax1.set_xlabel("n = r + s (lines: random keys)")
    ax1.set_title("Merge: over the faster SEQUENTIAL MERGE on 1 P-core, same input", loc="left")
    ax1.legend(loc="upper right", fontsize=8)
    for ax in (ax0, ax1):
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi * 1.5)   # room for the end labels
    fig.suptitle("Speedups, end to end (GPU with copies) unless marked kernels only",
                 x=0.01, ha="left", color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "summary_speedup.png"))
    plt.close(fig)


# --- main ----------------------------------------------------------------------

PLOTS = ["omp-scaling", "gpu-merge", "gpu-sort", "gpu-sort-v1", "omp-sort", "gpu-libsort", "summary"]


def make(plot, folder, results, omp_dir, out):
    """Draw one plot from the CSVs in folder (default: results/<plot with _>);
    returns the names of the files written to out."""
    folder = folder or os.path.join(results, plot.replace("-", "_"))
    if plot == "omp-scaling":
        df = load(folder)
        plot_speedup(df, out)
        plot_gbps(df, out)
        plot_sizes(df, out)
        return ("omp_merge_speedup", "omp_merge_gbps", "omp_merge_sizes")
    if plot == "gpu-merge":
        gpu = load(folder)
        omp = load(omp_dir)
        plot_gpu_time(gpu, omp, out)
        plot_gpu_gbps(gpu, out)
        plot_gpu_breakdown(gpu, omp, out)
        return ("gpu_merge_time", "gpu_merge_gbps", "gpu_merge_breakdown")
    if plot == "gpu-sort":
        gpu, rnd, seq = sort_rows(folder)
        bw = load(os.path.join(results, "gpu_merge"))
        plot_sort_time(gpu, seq, out)
        plot_sort_rounds(gpu, rnd, bw, out)
        return ("gpu_sort_time", "gpu_sort_rounds")
    if plot == "gpu-sort-v1":
        gpu, rnd = v1_rows(folder)
        plot_v1_time(gpu, rnd, out)
        plot_v1_phases(gpu, rnd, out)
        return ("gpu_sort_v1_time", "gpu_sort_v1_phases")
    if plot == "omp-sort":
        omp, seq = omp_sort_rows(folder)
        bw = load(omp_dir)
        plot_omp_sort_speedup(omp, seq, out)
        plot_omp_sort_phases(omp, seq, bw, out)
        return ("omp_sort_speedup", "omp_sort_phases")
    if plot == "gpu-libsort":
        gpu, omp, seq = libsort_rows(folder, os.path.join(results, "omp_sort"))
        plot_libsort(gpu, omp, seq, out)
        return ("gpu_libsort",)
    # summary: reads several folders under results/, so no --dir
    sorts, merges = summary_sorts(results), summary_merges(results)
    plot_summary_time(sorts, merges, out)
    plot_summary_speedup(sorts, merges, out)
    return ("summary_time", "summary_speedup")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("plot", choices=PLOTS + ["all"])
    ap.add_argument("--results", default=os.path.join(ROOT, "results"),
                    help="the folder every default CSV folder is under (default results/)")
    ap.add_argument("--dir", help="CSV folder (default <results>/<plot name with _>; not with all)")
    ap.add_argument("--omp-dir", help="CPU baselines for gpu-merge and the CPU copy ceiling "
                                      "for omp-sort (default <results>/omp_scaling)")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "img"))
    args = ap.parse_args()
    if args.dir and args.plot in ("all", "summary"):
        ap.error(f"--dir does not apply to {args.plot}; use --results")
    style()
    os.makedirs(args.out, exist_ok=True)
    omp_dir = args.omp_dir or os.path.join(args.results, "omp_scaling")
    for plot in PLOTS if args.plot == "all" else [args.plot]:
        for name in make(plot, args.dir, args.results, omp_dir, args.out):
            print(os.path.join(args.out, name + ".png"))


if __name__ == "__main__":
    main()
