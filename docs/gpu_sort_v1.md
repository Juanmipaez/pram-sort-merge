# CREW SORT v1 on the GPU: rounds inside the block, and a network for small chunks

M6 ([gpu_sort.md](gpu_sort.md)) ended with a diagnosis: at the best launch, the merge rounds are
about 90% of the kernel time, and each one costs at least a full pass over global memory
(2.83 ms at the copy bandwidth). M7 tries two changes, as four variants of `build/cuda sort --variant`
(code in `src/crew_sort_cuda.cu`). Each variant adds one change, so each change is measured on its own:

| variant | what changes against the one above it |
|---|---|
| `v0` | M6: per-thread QUICKSORT kernel, then two kernels per merge round |
| `net` | v0, with a bitonic network in registers for the local sort of chunks of ≤ 32 keys |
| `block` | v0, with the local sort and the *in-block rounds* in one kernel: the rounds whose merge groups (2w processors) fit in a block use `__syncthreads()` as the barrier instead of a kernel boundary. Keys stay in global memory |
| `shared` | block, with the block's keys copied to shared memory once, sorted and merged there, and copied back |
| `shared-net` | shared, with the network for the local sort |

With T threads per block, log₂ T rounds happen inside the block (8 of them at 256 threads). The
rest run as in v0. All variants give the same output and the same trace, which `make test` checks.

**Short version.** `shared-net` sorts all 60.4 M flights in **83.0 ms** of kernel time and
**117.2 ms** with the copies (16384×256, p = 4M), against 110.6 / 145.0 ms for v0's best launch.
That is 1.33× faster on the kernels and 1.24× faster counting the copies. Against the sequential sorts, it is now
**22.1× faster than MERGESORT** and 38.7× faster than QUICKSORT, copies included (M6: 17.6× and 30.8×).
Almost all of the gain comes from *shared memory*, not from removing the kernel boundaries. Doing the
first 8 rounds with `__syncthreads()` but in global memory (`block`) costs the same as doing them
with kernel launches (49.0 vs 48.6 ms for the local sort plus those rounds). The kernel boundary was
never the cost; the pass over memory was. With the keys in shared memory, the same 8 rounds and the
local sort take 20.7 ms. The network alone cuts v0's local sort from 10.4 to 3.1 ms. The catch is that
shared memory holds only about 5,800 keys per block, so `shared` only runs at large p
(p ≥ 4M at 60.4 M keys with 256 threads per block). There, it wins at every size.

All numbers below come from `results/gpu_sort_v1/*.csv` (2026-12-23, settings in `machine.txt`), made
by `bench/sweep_gpu_sort_v1.sh`. GPU times are medians of 9 runs after a warm-up. The sequential
baselines are those of M6 (`results/gpu_sort/seq.csv`, same machine, same day). "Kernels" is everything
between the two copies. Every one of the 383 runs was checked (sorted, and the same count and hash
as the input), and all passed. v0 reproduces M6: 166.85 ms at p = 16K (M6: 166.8), 113.62 ms at
16384×256 (M6: 113.58).

![Kernel time vs p for each variant, and vs block shape](img/gpu_sort_v1_time.png)

## Each change on its own, at the best launch

At 16384×256 (p = 4,194,304, 15 keys per thread, 22 rounds), the launch where all four v1 variants are
fastest, on all 60.4 M flights:

| variant | local sort (+ in-block rounds) | rounds 9–22 (global) | kernels | with transfers |
|---|---|---|---|---|
| v0 | 10.39 + rounds 1–8: 38.16 = **48.56** | 65.01 | 113.62 ms | 147.65 ms |
| net | 3.05 + rounds 1–8: 38.16 = 41.21 | 65.01 | 106.35 ms | 140.68 ms |
| block | **49.04** (8 in-block) | 61.44 | 110.92 ms | 144.85 ms |
| shared | **20.71** (8 in-block) | 65.07 | 85.78 ms | 120.18 ms |
| shared-net | **17.99** (8 in-block) | 65.03 | 83.02 ms | 117.16 ms |

(For v0 and net, "rounds 1–8" is the sum of the first 8 entries of `round_ms`, so the rows compare
the same work. For net, the rounds are its own measurement, 103.32 ms in all; the table reuses v0's
split for rounds 1–8, since net only changes the local sort.)

- **The kernel boundary costs nothing measurable.** `block` replaces 16 kernel launches by
  `__syncthreads()` and keeps the keys in global memory. Its local sort plus 8 rounds take 49.04 ms,
  against 48.56 for v0's. Each of those rounds still reads and writes all n keys in DRAM, about 4.8 ms
  a round, as in v0. (`block`'s global rounds, 61.44 vs 65.01 ms, are within its own noise: its 9 runs span
  109.6–114.9 ms.)
- **Shared memory is the change that matters: −27.9 ms.** `shared` reads the block's keys from global
  memory once, does the local sort and 8 rounds in shared memory, and writes them back once. The
  in-block part costs about 10.3 ms more than v0's local sort, or about 1.3 ms per round. That is below
  the 2.83 ms it takes just to read and write the keys once at the copy bandwidth: those rounds no longer
  touch DRAM at all.
- **The network helps v0 more than it helps `shared`.** In v0 it cuts the local sort from 10.39 to
  3.05 ms (3.4×; −7.3 ms), because the per-thread QUICKSORT works on global memory. In `shared`, the
  QUICKSORT already works on shared memory, so the network saves only 2.7 ms (20.71 → 17.99).
- The rounds left in global memory (9–22) take the same time in every variant (61.4–65.1 ms). M7
  changes only the first rounds.

So, compared with v0 at its best launch (65536×64, 110.58 ms; at p = 4M the shape barely matters,
see below), `shared-net` takes 27.6 ms off the kernels, 25% of them.

![Where the time goes, and the gain at each n](img/gpu_sort_v1_phases.png)

## Where shared memory fits, and where it doesn't

`shared` keeps two buffers of the block's T·m keys in shared memory plus V (32 bytes per thread), and a block
can use at most 101,376 bytes on this GPU. So it needs T·m ≤ about 5,800 keys: m ≤ 22 at 256 threads per block.
At 60.4 M keys that means p ≥ 4M (m = 15). Below that, `build/cuda` skips the launch with a message,
which is why the `shared` lines in the left plot start at p = 4M. At p = 8M and 16M it still wins
over v0 (107.85 vs 143.00 ms, and 146.39 vs 194.96 ms), but those launches have more rounds and
are slower overall.

The best p of v0 was already p = 4M (n/15). So at 60.4 M keys, the shared-memory limit doesn't push
the sort to a worse p. At smaller n, it doesn't either. Each size's best `shared-net` launch is the
same p as v0's best, or the next power of two:

| n | v0, best launch | kernels | with transfers | shared-net, best launch | kernels | with transfers | gain, kernels | vs MERGESORT, with transfers |
|---|---|---|---|---|---|---|---|---|
| 1 M | 512×256 | 1.21 ms | 1.79 ms | 512×256 (m = 8) | 0.90 ms | 1.49 ms | 1.34× | 22.1× |
| 4 M | 1024×256 | 6.73 ms | 8.98 ms | 1024×256 (m = 16) | 4.29 ms | 6.54 ms | 1.57× | 23.0× |
| 10 M | 2048×256 | 17.65 ms | 23.59 ms | 2048×256 (m = 20) | 11.03 ms | 16.72 ms | 1.60× | 23.8× |
| 25 M | 8192×256 | 47.04 ms | 61.58 ms | 8192×256 (m = 12) | 35.48 ms | 49.92 ms | 1.33× | 20.6× |
| 60.4 M | 65536×64 | 110.58 ms | 145.02 ms | 16384×256 (m = 15) | 83.02 ms | 117.16 ms | 1.33× | 22.1× |

(At 1–25 M only 256 threads per block were measured. MERGESORT: 32.98, 150.2, 397.4, 1,030 and
2,586 ms, from M6.)

The gain follows the share of rounds that move into the block: 8 of 18 rounds at 4 M (p = 256K) and
8 of 19 at 10 M, against 8 of 21 at 25 M and 8 of 22 at 60.4 M. At 25 M, p = 1M would give
m = 24, two keys too many for shared memory (106,496 bytes), so the sort has to go to p = 2M and one more round. At
1 M the copies and the launches dominate anyway: the whole sort takes 1.5 ms.

**Not measured:** at 60.4 M, p = 2M with 128 threads per block (m = 29, which fits). The block-shape
part of the sweep only covers p = 1M, 4M and 16M.

## Block shape

With in-block rounds, the block size is no longer just an occupancy setting: T threads per block
means log₂ T rounds inside the block. The right plot above shows p = 4M. All five shapes
from 32 to 1024 give v0 110.6–117.8 ms and `block` 110.1–113.0 ms. `shared` and `shared-net` fit up
to 256 threads (512 would need 136 KB) and get a little better with each in-block round: `shared-net`
takes 89.9 ms at 32 threads (5 rounds in the block), 84.9 at 64, 84.6 at 128 and 83.0 at 256 (8 rounds).

Two other things show up in `shapes.csv`:

- At p = 1M, 32 threads per block is the best shape for *every* variant, v0 included
  (128.96 ms against 157.25 at 256 threads). M6 didn't measure that shape at p = 1M. `block` with 1024
  threads (10 rounds in the block) takes 135.36 ms.
- The network kernels use 95–96 registers per thread, so they run at most 640 threads per block
  (the sweep found this: `net` at 1024 threads failed to launch, and `build/cuda` now skips such
  launches with a message). The registers also cost occupancy. At p = 16M, `shared-net` is slower than
  `shared` (151.78 vs 146.39 ms at 256 threads; 180.61 vs 150.82 at 512). With 4 keys per thread, the
  network has little to do, and fewer threads fit on each SM.

## Where `block` loses

Below p = 4M, `block` is slower than v0, and the difference is large where the chunks are big:
at p = 16K (3,689 keys per thread) its local sort plus 8 rounds take 151.9 ms, against 124.4 ms for
v0 (69.4 + 55.0). At p = 4K it is 85 ms slower. The global rounds after them take the same time as
v0's (42.49 vs 42.47 ms at p = 16K), so the loss is inside the fused kernel. I can't say why with the
data here. Occupancy can't be the reason at p = 16K, where every thread fits on the GPU at once. The fused
kernel does use 64 registers per thread, against 28 for v0's local sort kernel and 44 for its merge
kernel (`cuobjdump --dump-resource-usage`), so the compiler may make the QUICKSORT part slower there. Nsight Compute isn't
installed, so this isn't confirmed. It doesn't matter for the best launches. `block` exists as the
step between v0 and `shared`, and it shows that the barrier itself was never the cost.

`shared` doesn't have this problem where it runs, because it only runs at small m.

## Flights and random keys

The same sweep on 60.4 M random keys (dashed lines, left plot) gives the same picture: `shared-net`
86.07 ms against 118.21 for v0 at 16384×256 (1.37×; on the flights, at the same launch, also 1.37×:
83.02 vs 113.62). The v1 variants don't change the uneven segments that the flights' tied delays cause
([gpu_sort.md](gpu_sort.md)), because the in-block rounds split the work with the same CREW MERGE.
They do the rounds faster, on both inputs.

## What to keep

- **Keep `shared-net`** as the GPU CREW SORT for M8's comparison (and `shared` as a fallback: it is
  within 4% and uses fewer registers). It is the fastest variant at every size measured.
- **`net` on its own helps only for chunks of ≤ 32 keys**: −7.3 ms at the best launch. Above 32 keys
  it runs the same QUICKSORT as v0, but inside the 96-register kernel, and that can be slower: at
  p = 32K (1,845 keys per thread) its local sort takes 55.9 ms against 43.6 for v0. So the network
  should be chosen only when m ≤ 32 (an automatic switch would be a small change).
- **`block` is an ablation, not an improvement.** It shows that the kernel boundary isn't the cost,
  and it is slower than v0 when chunks are large.

What is left: the 14 rounds still in global memory take 65 ms, about 4.65 ms each, 1.6× the copy floor
(2.83 ms). Going further would mean bigger in-block sorts, for example several blocks' worth through
shared memory in stages, or fewer passes overall. That is what library sorts do, and M8 compares
against them.

## How it was measured

- `bench/sweep_gpu_sort_v1.sh` (parts `full`, `shapes`, `sizes`, `random`; 17 minutes). Each launch
  runs all five variants (`--variant v0,net,block,shared,shared-net`) in one `build/cuda sort`
  call. The charger is checked before each call. A variant that can't run a launch (shared memory or
  registers) is skipped with a message and has no row.
- The p series is 2¹²…2²⁴ with 256 threads per block at 60.4 M keys, and 2¹⁰…2²⁴ at 1, 4, 10 and 25 M.
  The block shapes are 32 to 1024 threads at p = 1M, 4M and 16M. `--n N` takes the first N flights in
  file order, as in M6. The random keys are the first 60,435,613 of
  `data/synthetic/random_a_100M.u64` (seed 11, the same file as M5/M6).
- GPU timing as in M6: `cudaEvent`s, `--reps 9` after at least 1 s of warm-up, keys in page-locked
  memory, loading never timed. For `block`, `shared` and `shared-net`, `local_sort_ms` includes the
  in-block rounds, and their `round_ms` entries are empty.
- CUDA 13.5, driver 620.85.02, `sm_120`, `nvcc -O3`. Laptop on AC, `balanced` platform profile, no other
  GPU process, load average 0.83 at the start. The GPU warmed from 52 °C to 74 °C during the run.
- **Noise.** For half the rows, the slowest of the 9 kernel times is within 0.6% of the median. For
  45 of 383 rows it is more than 3% above, and for 13 rows more than 10% (single slow runs, mostly at 4 M
  and 25 M). One of them is a best launch: v0 at 25 M, 8192×256, 46.94–54.14 ms around a median of
  47.04. The fastest run is always close to the median, so the medians hold.
  `shared-net`'s best launch varied by −0.06% / +0.09%. v0's best, 65536×64, varied by up to +5.2%, and
  at p = 4M v0's shapes from 32 to 512 threads are a tie (110.6–113.8 ms), as in M6.
