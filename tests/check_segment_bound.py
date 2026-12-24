"""Brute-force check of the CREW MERGE segment bound in docs/algorithms.md.

    python3 tests/check_segment_bound.py [N]      (default N = 14, about 2 s; N = 18 takes about a minute)

For every r + s <= N, every interleaving of A and B, and every p from 1 to
r + s + 2, computes the segment of C each processor writes, straight from the
spec in CLAUDE.md (1-based, independent of the C code), and checks

    longest segment <= ceil(r/p) + ceil(s/p) + max(ceil(r/p), ceil(s/p)).

It also checks along the way that no slot of V is written twice and that the
segments cover C exactly once. Only r, s >= 1 is tried: with an empty list,
CREW MERGE is a copy in chunks of ceil(n/p). Standard library only.
"""
import itertools
import sys
from bisect import bisect_right


def segment_lengths(a, b, p):
    """Length of the segment of C each processor 1..p writes."""
    r, s = len(a), len(b)
    ca, cb = -(-r // p), -(-s // p)
    pa = {i: min(i * ca, r) for i in range(1, p)}
    pb = {i: min(i * cb, s) for i in range(1, p)}
    a_piv = [a[pa[i] - 1] for i in range(1, p)]
    b_piv = [b[pb[i] - 1] for i in range(1, p)]
    v = [None] * (2 * p - 1)                    # V[1..2p-2]
    for i in range(1, p):
        j = bisect_right(b_piv, a_piv[i - 1]) + 1   # smallest j with a'_i < b'_j, or p
        assert v[i + j - 1] is None
        v[i + j - 1] = (a_piv[i - 1], i, "A")
        j = bisect_right(a_piv, b_piv[i - 1]) + 1
        assert v[i + j - 1] is None
        v[i + j - 1] = (b_piv[i - 1], i, "B")
    q = {1: (1, 1), p + 1: (r + 1, s + 1)}
    for i in range(2, p + 1):
        key, k, origin = v[2 * i - 2]
        if origin == "A":
            q[i] = (pa[k], bisect_right(b, key) + 1)
        else:
            q[i] = (bisect_right(a, key) + 1, pb[k])
    lengths = []
    for i in range(1, p + 1):
        (x, y), (x2, y2) = q[i], q[i + 1]
        assert x2 >= x and y2 >= y, "segments overlap"
        lengths.append((x2 - x) + (y2 - y))
    assert sum(lengths) == r + s, "segments don't cover C"
    return lengths


def main():
    n_max = int(sys.argv[1]) if len(sys.argv) > 1 else 14
    cases = reached = 0
    for n in range(2, n_max + 1):
        for r in range(1, n):
            s = n - r
            for p in range(1, n + 3):
                ma, mb = -(-r // p), -(-s // p)
                bound = ma + mb + max(ma, mb)
                longest = 0
                for in_a in itertools.combinations(range(n), r):
                    in_a = set(in_a)
                    a = [k for k in range(n) if k in in_a]
                    b = [k for k in range(n) if k not in in_a]
                    longest = max(longest, max(segment_lengths(a, b, p)))
                if longest > bound:
                    sys.exit(f"check_segment_bound: FAILED at r = {r}, s = {s}, p = {p}: "
                             f"longest segment {longest} > bound {bound}")
                cases += 1
                reached += longest == bound
    print(f"check_segment_bound: ok, r + s <= {n_max}: {cases} (r, s, p) cases over every "
          f"interleaving, bound reached exactly in {reached}")


if __name__ == "__main__":
    main()
