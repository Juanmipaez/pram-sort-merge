"""How evenly CREW SORT's merge rounds split the work among the processors.

    .venv/bin/python bench/crew_balance.py FILE --p 4096,65536 [--n N] [-o CSV]

For each p and each merge round of CREW SORT (the spec in CLAUDE.md, chunks
clamped to n as in src/crew_sort_cuda.cu), computes the length of the segment
of C that each processor writes, and reports the longest one against n/p.
A round on the GPU lasts as long as its slowest processor, so max / (n/p) is
how much longer the round takes than an even split would, if every processor
merged at the same speed.

Processor i of a merge (i >= 2) starts writing at Q(i), which is the rank in C
of the pivot V[2i-2] (the number of keys of A and B below it); processor 1
starts at 0. So the segment lengths are the gaps between the ranks of V[2],
V[4], ..., V[2np-2]. A group whose A has no partner copies its chunks, one per
processor. Nothing here runs on the GPU or is timed: it only needs the keys.
Appends one row per (p, round) to CSV (default: print only).
"""
import argparse
import csv
import math
import os
import sys

import numpy as np


def parse_count(s):
    mult = {"k": 10**3, "M": 10**6}.get(s[-1], 1)
    return int(float(s[:-1] if mult > 1 else s) * mult)


def chunk_start(t, m, n):
    return min(t * m, n)


def round_segments(x, n, m, p, w):
    """Segment lengths of every processor in the round that merges sequences
    of w chunks (x holds those sorted sequences). Returns an int64 array of p."""
    seg = np.empty(p, dtype=np.int64)
    for g in range(0, p, 2 * w):
        mid, end = min(g + w, p), min(g + 2 * w, p)
        k0, k1, k2 = chunk_start(g, m, n), chunk_start(mid, m, n), chunk_start(end, m, n)
        r, s, np_ = k1 - k0, k2 - k1, end - g
        if mid >= p or r == 0 or s == 0:          # copy: one chunk per processor
            t = np.arange(g, end)
            seg[g:end] = np.minimum((t + 1) * m, n) - np.minimum(t * m, n)
            continue
        a, b = x[k0:k1], x[k1:k2]
        ca, cb = math.ceil(r / np_), math.ceil(s / np_)
        i = np.arange(1, np_)
        piv = np.sort(np.concatenate((a[np.minimum(i * ca, r) - 1], b[np.minimum(i * cb, s) - 1])))
        v_even = piv[1::2]                          # V[2], V[4], ..., V[2np-2] (1-based)
        starts = np.searchsorted(a, v_even) + np.searchsorted(b, v_even)
        bounds = np.concatenate(([0], starts, [r + s]))
        seg[g:end] = np.diff(bounds)
    return seg


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("file")
    ap.add_argument("--p", required=True, help="comma-separated processor counts")
    ap.add_argument("--n", type=parse_count)
    ap.add_argument("-o", "--csv")
    args = ap.parse_args()

    keys = np.fromfile(args.file, dtype=np.uint64, count=args.n or -1)
    n = len(keys)
    rows = []
    for p in (int(v) for v in args.p.split(",")):
        m = math.ceil(n / p)
        x = keys.copy()
        for t in range(p):                          # the local sorts
            lo, hi = chunk_start(t, m, n), chunk_start(t + 1, m, n)
            x[lo:hi].sort()
        w, u = 1, 1
        while w < p:
            seg = round_segments(x, n, m, p, w)
            rows.append({"dataset": args.file, "n": n, "p": p, "round": u, "mean_segment": n / p,
                         "max_segment": int(seg.max()), "max_over_mean": seg.max() / (n / p)})
            print(f"p={p} round {u}: longest segment {seg.max()} keys, "
                  f"{seg.max() / (n / p):.2f} x n/p", file=sys.stderr)
            for g in range(0, p, 2 * w):            # this round's merges, for the next one
                lo, hi = chunk_start(g, m, n), chunk_start(min(g + 2 * w, p), m, n)
                x[lo:hi].sort(kind="stable")        # timsort: a linear merge of two runs
            w, u = 2 * w, u + 1
    if args.csv:
        new = not os.path.exists(args.csv)
        with open(args.csv, "a", newline="") as f:
            out = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                out.writeheader()
            out.writerows(rows)


if __name__ == "__main__":
    main()
