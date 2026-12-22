"""Synthetic keys: data/synthetic/<pattern>_<n>.u64

    python scripts/gen_synthetic.py random 1000000
    python scripts/gen_synthetic.py few-unique 200_000_000 --seed 7

The original indices (the low 32 bits of each key) are start, start+1, ...
For the two inputs of a merge, give B a --start past A's last index (and a
different --seed): then no key of B can equal a key of A, as CREW MERGE
requires.
"""
import argparse
import os

import numpy as np

import keys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATTERNS = ("random", "sorted", "reversed", "few-unique")
UNIQUE = 16


def values(pattern, n, seed):
    rng = np.random.default_rng(seed)
    if pattern == "few-unique":
        return rng.integers(0, UNIQUE, n, dtype=np.uint32)
    v = rng.integers(0, 2**32, n, dtype=np.uint32)
    if pattern != "random":
        v.sort()
    if pattern == "reversed":
        v = v[::-1]
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pattern", choices=PATTERNS)
    ap.add_argument("n", type=int)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--start", type=int, default=0, help="first original index (default 0)")
    ap.add_argument("-o", "--out", help="output file (default: data/synthetic/...)")
    args = ap.parse_args()
    if args.n < 0 or args.start < 0 or args.start + args.n > keys.MAX_INDEX + 1:
        ap.error("n or start out of range")

    out = args.out
    if out is None:
        folder = os.path.join(ROOT, "data", "synthetic")
        os.makedirs(folder, exist_ok=True)
        out = os.path.join(folder, f"{args.pattern}_{args.n}.u64")
    keys.write_u64(out, keys.pack(values(args.pattern, args.n, args.seed), args.start))
    print(out)


if __name__ == "__main__":
    main()
