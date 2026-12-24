"""The final comparison table (ROADMAP M8): every sort in the project on the
same keys, from the result CSVs of this machine. Prints Markdown.

    .venv/bin/python bench/final_table.py [--gpu DIR] [--omp DIR] [-o FILE]

Rows, one per method; columns, one per input (the first 1 M .. 60.4 M flights,
60.4 M random keys), each a median in ms:
  - sequential QUICKSORT, MERGESORT and C qsort, one P-core: <omp>/seq.csv
  - OpenMP CREW SORT: the fastest row over every <omp>/*.csv for that input
    (any thread count, binding or merge variant), with its thread count
  - CUDA CREW SORT v0 and shared-net, and the library sorts: <gpu>/crew.csv and
    <gpu>/libs.csv (bench/sweep_gpu_libsort.sh), as "kernels (with copies)"
The last column is the speedup over MERGESORT on all 60.4 M flights (GPU: with
copies, since the CPU sorts start and end in host memory).
"""
import argparse
import glob
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLIGHTS = "data/flights/keys.u64"
RANDOM = "data/synthetic/random_a_100M.u64"
FULL = 60435613
INPUTS = [  # (dataset, n, column header)
    (FLIGHTS, 1_000_000, "1 M"),
    (FLIGHTS, 4_000_000, "4 M"),
    (FLIGHTS, 10_000_000, "10 M"),
    (FLIGHTS, 25_000_000, "25 M"),
    (FLIGHTS, FULL, "60.4 M"),
    (RANDOM, FULL, "random 60.4 M"),
]
SEQ = [("quicksort", "QUICKSORT"), ("mergesort", "MERGESORT"), ("qsort", "C `qsort`")]
GPU = [  # (variant column, label)
    ("crew-sort", "CUDA CREW SORT v0 (M6)"),
    ("crew-sort-shared-net", "CUDA CREW SORT shared-net (M7)"),
    ("thrust", "Thrust `sort` (radix)"),
    ("thrust-merge", "Thrust `sort` + comparator (merge)"),
    ("cub-radix", "CUB `DeviceRadixSort`"),
    ("cub-merge", "CUB `DeviceMergeSort`"),
]


def read(path):
    d = pd.read_csv(path)
    bad = d[d["check"] != "ok"]
    if len(bad):
        sys.exit(f"{path}: {len(bad)} row(s) failed their check")
    return d


def pick(d, dataset, n):
    return d[(d.dataset == dataset) & (d.n == n)]


def fmt(ms):
    return f"{ms:,.1f}" if ms >= 10 else f"{ms:.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gpu", default="results/gpu_libsort")
    ap.add_argument("--omp", default="results/omp_sort")
    ap.add_argument("-o", "--out", help="write the table here as well")
    a = ap.parse_args()
    os.chdir(ROOT)

    seq = read(os.path.join(a.omp, "seq.csv"))
    omp = pd.concat([read(f) for f in sorted(glob.glob(os.path.join(a.omp, "*.csv")))
                     if os.path.basename(f) != "seq.csv"], ignore_index=True)
    gpu = pd.concat([read(os.path.join(a.gpu, f)) for f in ("crew.csv", "libs.csv")], ignore_index=True)

    base = pick(seq[seq.variant == "mergesort"], FLIGHTS, FULL).median_ms
    base = float(base.iloc[0]) if len(base) else None

    header = ["method"] + [h for _, _, h in INPUTS] + ["× MERGESORT (60.4 M)"]
    rows = []
    for variant, label in SEQ:
        cells, full = [], None
        for ds, n, _ in INPUTS:
            r = pick(seq[seq.variant == variant], ds, n)
            cells.append(fmt(r.median_ms.iloc[0]) if len(r) else "")
            if ds == FLIGHTS and n == FULL and len(r):
                full = r.median_ms.iloc[0]
        rows.append([label] + cells + [f"{base / full:.2f}×" if base and full else ""])

    cells, full = [], None
    for ds, n, _ in INPUTS:
        r = pick(omp, ds, n)
        if len(r):
            best = r.loc[r.median_ms.idxmin()]
            cells.append(f"{fmt(best.median_ms)} (p={best.threads})")
            if ds == FLIGHTS and n == FULL:
                full = best.median_ms
        else:
            cells.append("")
    rows.append(["OpenMP CREW SORT, fastest p"] + cells
                + [f"{base / full:.2f}×" if base and full else ""])

    for variant, label in GPU:
        cells, full = [], None
        for ds, n, _ in INPUTS:
            r = pick(gpu[gpu.variant == variant], ds, n)
            if len(r):
                r = r.iloc[-1]   # the latest run, if a part was rerun
                cells.append(f"{fmt(r.kernel_ms)} ({fmt(r.total_ms)})")
                if ds == FLIGHTS and n == FULL:
                    full = r.total_ms
            else:
                cells.append("")
        rows.append([label] + cells + [f"{base / full:.1f}×" if base and full else ""])

    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    lines += ["", "Medians in ms. GPU: kernels (with h2d + d2h copies). "
              f"Sources: {a.omp}/, {a.gpu}/."]
    text = "\n".join(lines) + "\n"
    sys.stdout.write(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
