"""Checks `build/omp merge --trace-json` (and `build/cuda merge --trace-json` if
there is a GPU) against CREW MERGE recomputed here from the spec in CLAUDE.md.

Standard library only, so `make test` needs no venv. Run from the repo root:

    python3 tests/test_trace_json.py

For every case it writes A and B as .u64 files, runs the program, and checks
that the JSON's pivots, V, Q(i), segments and C (with each key's source and
processor) are what the spec gives, 1-based, and that C is the sorted union.
"""
import json
import os
import random
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OMP = os.path.join(ROOT, "build", "omp")
CUDA = os.path.join(ROOT, "build", "cuda")
# Cases also run on the GPU, with their launch (blocks, threads per block).
GPU_CASES = {"r=13 s=16 random": (2, 3), "r=32 s=31 few-unique": (4, 8),
             "r=5 s=0 random": (1, 3), "r=2 s=31 random": (3, 4)}


def write_keys(path, keys):
    with open(path, "wb") as f:
        f.write(struct.pack(f"<{len(keys)}Q", *keys))


def key(pair):
    value, index = pair
    return value << 32 | index


def first_above(xs, x):
    """Smallest 1-based j with x < xs[j-1], or len(xs) + 1."""
    for j, y in enumerate(xs, 1):
        if x < y:
            return j
    return len(xs) + 1


def expected(a, b, p):
    """Pivots, V, Q and segments from the spec (1-based; lists as given)."""
    r, s = len(a), len(b)
    if r == 0 or s == 0:
        n = r + s
        chunk = -(-n // p)
        segs = [(min((i - 1) * chunk, n) + 1, min(i * chunk, n) + 1) for i in range(1, p + 1)]
        return [], [], [], segs
    ca, cb = -(-r // p), -(-s // p)
    pa = [min(i * ca, r) for i in range(1, p)]
    pb = [min(i * cb, s) for i in range(1, p)]
    ap = [a[x - 1] for x in pa]
    bp = [b[y - 1] for y in pb]
    v = [None] * (2 * p - 1)                     # V[1..2p-2]
    for i in range(1, p):
        v[i + first_above(bp, ap[i - 1]) - 1] = (ap[i - 1], i, "A")
        v[i + first_above(ap, bp[i - 1]) - 1] = (bp[i - 1], i, "B")
    q = [(1, 1)]
    for i in range(2, p + 1):
        value, k, origin = v[2 * i - 2]
        if origin == "A":
            q.append((pa[k - 1], first_above(b, value)))
        else:
            q.append((first_above(a, value), pb[k - 1]))
    q.append((r + 1, s + 1))
    segs = [(q[i][0] + q[i][1] - 1, q[i + 1][0] + q[i + 1][1] - 1) for i in range(p)]
    return list(zip(pa, pb)), v[1:], q, segs


def check(t, a, b, p, block_dim):
    """Raises AssertionError with a message if the trace t is wrong."""
    r, s = len(a), len(b)
    assert t["format"] == "crew-merge-trace" and t["version"] == 1
    assert (t["r"], t["s"], t["p"], t["block_dim"]) == (r, s, p, block_dim)
    assert t["copy"] == (r == 0 or s == 0)
    assert t["check"] is True
    ta, tb = [key(x) for x in t["a"]], [key(x) for x in t["b"]]
    assert ta == sorted(a) and tb == sorted(b), "A or B not the sorted input"
    pivots, v, q, segs = expected(ta, tb, p)
    assert [(x["a"], x["b"]) for x in t["pivots"]] == pivots, "pivots"
    assert [x["i"] for x in t["pivots"]] == list(range(1, len(pivots) + 1))
    assert [(key(x["key"]), x["k"], x["list"]) for x in t["v"]] == v, "V"
    assert [tuple(x) for x in t["q"]] == q, "Q"
    assert [x["i"] for x in t["processors"]] == list(range(1, p + 1))
    assert [tuple(x["c"]) for x in t["processors"]] == segs, "segments"
    c = t["c"]
    assert [key(x["key"]) for x in c] == sorted(ta + tb), "C is not the sorted union"
    for k, x in enumerate(c, 1):
        src = ta if x["from"] == "a" else tb
        assert x["from"] in "ab" and key(x["key"]) == src[x["pos"] - 1], f"c{k} source"
        k0, k1 = segs[x["proc"] - 1]
        assert k0 <= k < k1, f"c{k} processor"
    # Each processor takes a and b in order, from Q(i) on.
    for i, (k0, k1) in enumerate(segs, 1):
        seg = c[k0 - 1:k1 - 1]
        for lst in "ab":
            pos = [x["pos"] for x in seg if x["from"] == lst]
            assert pos == list(range(pos[0], pos[0] + len(pos))) if pos else True, f"P{i} order"
            if pos and q:
                assert pos[0] == q[i - 1][0 if lst == "a" else 1], f"P{i} start"


def gpu_present():
    if not os.path.exists(CUDA):
        return False
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return out.returncode == 0 and "GPU" in out.stdout


def cases():
    rng = random.Random(11)
    for r in (0, 1, 2, 5, 13, 32):
        for s in (0, 1, 3, 16, 31):
            if r + s == 0:
                continue
            for pattern in ("random", "few-unique"):
                hi = 2**32 if pattern == "random" else 4
                a = [rng.randrange(hi) << 32 | i for i in range(r)]
                b = [rng.randrange(hi) << 32 | (1000 + i) for i in range(s)]
                rng.shuffle(a)
                yield f"r={r} s={s} {pattern}", a, b


def run(cmd):
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise AssertionError(f"exit {out.returncode}: {out.stderr.strip()}")
    return json.loads(out.stdout)


def main():
    if not os.path.exists(OMP):
        sys.exit("build/omp is missing: run make")
    gpu = gpu_present()
    n_ok = n_bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        pa, pb = os.path.join(tmp, "a.u64"), os.path.join(tmp, "b.u64")
        for name, a, b in cases():
            write_keys(pa, a)
            write_keys(pb, b)
            runs = [(f"omp p={p}", [OMP, "merge", "branchless", pa, pb, "--threads", str(p),
                                    "--trace-json", "-"], p, 0)
                    for p in (1, 2, 3, 4, 7, 8, 33)]
            # build/cuda takes seconds to start, so only a few GPU cases.
            if gpu and name in GPU_CASES:
                bl, th = GPU_CASES[name]
                runs.append((f"cuda {bl}x{th}", [CUDA, "merge", pa, pb, "--launch", f"{bl}x{th}",
                                                 "--trace-json", "-"], bl * th, th))
            for label, cmd, p, block_dim in runs:
                try:
                    check(run(cmd), a, b, p, block_dim)
                    n_ok += 1
                except (AssertionError, json.JSONDecodeError, KeyError, TypeError) as e:
                    n_bad += 1
                    print(f"FAIL {name} {label}: {e}")
    gpu_note = "" if gpu else " (no GPU: build/cuda skipped)"
    print(f"test_trace_json: {n_ok} traces ok, {n_bad} failed{gpu_note}")
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
