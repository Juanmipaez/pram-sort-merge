"""Plots from the result CSVs in results/ into docs/img/.

    .venv/bin/python bench/plot.py omp-scaling [--dir results/omp_scaling] [--out docs/img]

omp-scaling (ROADMAP M4, data from bench/sweep_omp_scaling.sh):
  omp_merge_speedup.png  CREW MERGE speedup over SEQUENTIAL MERGE vs threads
  omp_merge_gbps.png     memory-bandwidth probe, and CREW MERGE GB/s vs the copy ceiling
Ceilings come from the copy probe at the closest working-set size
("bandwidth-sizes" and "close-active").
  omp_merge_sizes.png    CREW MERGE GB/s vs threads for each input size ("close-active":
                         close placement, OMP_WAIT_POLICY=active)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("plot", choices=["omp-scaling"])
    ap.add_argument("--dir", default=os.path.join(ROOT, "results", "omp_scaling"))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "img"))
    args = ap.parse_args()
    style()
    os.makedirs(args.out, exist_ok=True)
    df = load(args.dir)
    plot_speedup(df, args.out)
    plot_gbps(df, args.out)
    plot_sizes(df, args.out)
    for name in ("omp_merge_speedup", "omp_merge_gbps", "omp_merge_sizes"):
        print(os.path.join(args.out, name + ".png"))


if __name__ == "__main__":
    main()
