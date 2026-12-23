# CREW SORT on the GPU (CUDA)

CREW SORT ([spec](../CLAUDE.md), code in `src/crew_sort_cuda.cu`) on the flights, sorted by arrival
delay: the first 1 M, 4 M, 10 M and 25 M flights, and all 60,435,613 of them (2009–2018). Same GPU as
[gpu_merge.md](gpu_merge.md): an RTX 5070 Laptop (Blackwell, 36 SMs, 8 GB, PCIe Gen5 x8).

**Short version.** All 60.4 M flights sort in **112.7 ms** of kernel time and **147.0 ms** with the
copies over PCIe (32768×128, p = 4M threads). That is 17.6× faster than the fastest sequential sort
measured here (MERGESORT on one P-core, 2.59 s) and 30.8× faster than QUICKSORT (4.53 s), counting the
copies. Unlike a single merge, the sort is worth sending to the GPU. The keys cross PCIe once in each
direction (23% of the time), and then 22 merge rounds run on the device. The best p is about
n/15, far more threads than the GPU can hold at once. Each round reads and writes all n keys and
takes 4.6 ms at best, 1.6× the floor set by the GPU's copy bandwidth (2.83 ms). So the number of
rounds, log₂ p, is the cost to cut. The flights' many tied delays make CREW MERGE split the work
unevenly: the busiest processor gets 1.5× its share. Depending on p, the merge rounds on the flights
are up to 1.45× slower or 1.3× faster than on random keys.

All numbers below come from `results/gpu_sort/*.csv` (2026-12-23, settings in `machine.txt`), made by
`bench/sweep_gpu_sort.sh`. GPU times are medians of 9 runs. Sequential times are medians of 5 runs
pinned to a P-core (`taskset -c 2`). "Kernels" means the local sort plus every round's two kernels
(pivots + V, then Q(i) + merge). "With transfers" adds copying the keys to the GPU and back. Every run
was checked (sorted, and the same count and hash as the input), and all passed.

![CREW SORT time vs p and vs n](img/gpu_sort_time.png)

## How the work maps onto the GPU

Processor t is the CUDA thread with global index t. It owns the chunk of m = ⌈n/p⌉ keys starting at
t·m (clamped to n, not padded; see the note in `src/crew_sort_cuda.cu`), and:

1. **Local sort kernel.** Each thread sorts its chunk with the iterative QUICKSORT of
   `seq_sort.c` (median of three, insertion sort for ranges of at most 16 keys).
2. **⌈log₂ p⌉ rounds.** Round u merges sequences of 2^(u−1) chunks in pairs. All the processors that
   made the two sequences merge them, with CREW MERGE: one kernel places the pivots in each group's V,
   and a second computes Q(i) and merges. The output goes to the other buffer (ping-pong), and the kernel
   boundaries are the barriers between steps.

Every round reads and writes all n keys, 16 bytes per key. Each processor writes about n/p of them,
whatever the round.

## The sequential baselines

| n | QUICKSORT | MERGESORT | C `qsort` |
|---|---|---|---|
| 1 M | 59.3 ms | 33.0 ms | 51.6 ms |
| 4 M | 257.7 ms | 150.2 ms | 221.1 ms |
| 10 M | 683.6 ms | 397.4 ms | 580.9 ms |
| 25 M | 1,794 ms | 1,030 ms | 1,493 ms |
| 60.4 M | 4,531 ms | 2,586 ms | 3,756 ms |

All three are written for the 64-bit keys (`qsort` with a comparison function). MERGESORT is the
fastest at every size, so it is the baseline to beat. QUICKSORT is the sequential version of what
each GPU thread runs in step 1.

## Best launch at each size

| n | best launch | keys per thread | kernels | local sort / V / merges | with transfers | vs MERGESORT, with transfers | vs QUICKSORT, with transfers |
|---|---|---|---|---|---|---|---|
| 1 M | 512×256 | 8 | 1.21 ms | 0.12 / 0.28 / 0.81 | 1.79 ms | 18.4× | 33.1× |
| 4 M | 1024×256 | 16 | 6.48 ms | 0.84 / 1.07 / 4.56 | 8.73 ms | 17.2× | 29.5× |
| 10 M | 2048×256 | 20 | 16.93 ms | 1.68 / 2.61 / 12.63 | 22.99 ms | 17.3× | 29.7× |
| 25 M | 4096×256 | 24 | 46.82 ms | 4.16 / 5.91 / 36.35 | 61.11 ms | 16.9× | 29.4× |
| 60.4 M | 32768×128 | 15 | 112.67 ms | 11.62 / 25.01 / 76.06 | 146.97 ms | 17.6× | 30.8× |

(On kernel time alone, the GPU is 22–27× faster than MERGESORT and 38–49× faster than QUICKSORT.)

- **The speedup barely depends on n:** about 17× over MERGESORT from 1 M to 60.4 M. Both sides grow
  like n log n: the CPU in its comparisons, the GPU in its log₂ p rounds over all n keys.
- **The copies are a quarter of the time** (23–32%). For a merge they were 85% ([gpu_merge.md](gpu_merge.md)).
  Copying 60.4 M keys in takes 16.9 ms, which is 28.6 GB/s, the same as the PCIe probe of M5.
  The sort does log₂ p passes over the data on the device for each pass over PCIe.
- **The best p is n/8 to n/24 keys per thread**, between 131K and 4M threads. That is more threads
  than the GPU holds at once (36 SMs × 1,536 ≈ 55K), which matters below.

## Time against p: local sort vs merge rounds

At 60.4 M keys (left plot above), the kernel time is the sum of two parts that move in opposite
directions:

- **The local sort shrinks with p.** From 7.53 s at p = 256 (236,077 keys per thread) to 69.4 ms at
  p = 16K (3,689 keys). That is 108× less time for 64× more threads, close to the drop in each thread's
  work, m log₂ m (96×): while all threads fit on the GPU at once, the slowest thread sets the time.
  One GPU thread is very slow at this. A thread at p = 256 takes 7.5 s for its 236,077 keys, while
  one P-core sorts 1 M keys in 59 ms. Past about 55K threads they no longer run all at once, and the
  local sort gets cheaper more slowly (43.6 ms at p = 32K, 44.5 at 64K, 3.0 at 16M).
- **The merge rounds don't.** There are log₂ p of them, and each one moves all n keys. Their total
  falls while each thread's segment is long (1.60 s at p = 256, 139 ms at p = 4K), reaches 97 ms at p = 16K
  and then *rises* again to 153 ms at p = 256K. It falls once more to 103 ms at p = 4M and grows
  to 192 ms at p = 16M, where the pivots + V kernels alone take 79.4 ms (3.3 ms per round).

| p | local sort | rounds | merge rounds total | kernels | with transfers |
|---|---|---|---|---|---|
| 256 (1×256) | 7,529 ms | 8 | 1,599 ms | 9,129 ms | 9,164 ms |
| 4,096 (16×256) | 323.0 ms | 12 | 139.2 ms | 462.2 ms | 496.4 ms |
| 16,384 (64×256) | 69.4 ms | 14 | 97.4 ms | 166.8 ms | 201.1 ms |
| 65,536 (256×256) | 44.5 ms | 16 | 137.9 ms | 182.4 ms | 216.5 ms |
| 1,048,576 (4096×256) | 14.6 ms | 20 | 142.3 ms | 156.9 ms | 190.9 ms |
| 4,194,304 (16384×256) | 10.4 ms | 22 | 103.2 ms | 113.6 ms | 147.9 ms |
| 16,777,216 (65536×256) | 3.0 ms | 24 | 191.7 ms | 194.8 ms | 229.0 ms |

The round times follow the same pattern against p as a single merge did in M5: good at p ≈ 8K–16K,
worse between 32K and 1M, good again at p ≈ 1M–4M where each thread has only tens of keys and a
warp's 32 segments sit next to each other in memory. The sort adds one thing: the local sort is
still expensive at p = 16K (69 ms), so the first good region loses to the second.

**Block shape** matters little at the best p: at p = 4M, all five shapes from 32 to 1024 threads per
block take 112.7–116.8 ms. At p = 4K it matters a lot. 4×1024 takes 684.7 ms against 451.8 for 128×32,
because four blocks of 1024 threads run on only 4 of the 36 SMs.

![Per-round breakdown](img/gpu_sort_rounds.png)

## Each round, and the bandwidth floor

A round reads n keys and writes n keys. At the GPU's copy bandwidth (341 GB/s, the probe of
`results/gpu_merge/bandwidth.csv` on 381 MiB arrays, the size closest to 60.4 M keys) that takes
at least **2.83 ms**. The fastest rounds measured take 4.55–4.89 ms (p = 4M), 58–62% of the copy
bandwidth (198–213 GB/s). The 22 rounds at p = 4M take 103.2 ms in total, against a floor of
62.3 ms. The other launches are further from it: their rounds take 6–14 ms (right plot above).

So at the best launches, the rounds are about 90% of the kernel time, and each costs at least 2.83 ms.
There are two ways to make the sort faster: fewer rounds over global memory (the first rounds inside
a block, in shared memory: M7), or rounds closer to the floor.

## What the flights data does: ties and uneven segments

Every round does the same work, n keys read and written and n/p per processor, but on the flights
the round times are far from flat. At p = 64K they go from 10.8 ms in round 1 down to 6.7 ms in round
9 and back up to 10.3 ms in round 16. At p = 4K they climb from 8.6 to 13.9 ms. The same launches
on 60.4 M random keys (dashed lines; the `random` part of the sweep) give flat rounds:

| p | flights: rounds, fastest–slowest | random keys | flights: all rounds | random keys: all rounds |
|---|---|---|---|---|
| 4,096 | 8.62–13.93 ms | 8.00–8.04 ms | 139.2 ms | 96.2 ms |
| 8,192 | 6.29–9.97 ms | 5.99–6.11 ms | 109.2 ms | 78.4 ms |
| 65,536 | 6.66–10.83 ms | 11.07–11.30 ms | 137.9 ms | 179.3 ms |
| 1,048,576 | 5.84–8.33 ms | 7.32–8.07 ms | 142.3 ms | 150.6 ms |
| 4,194,304 | 4.55–4.89 ms | 4.59–5.88 ms | 103.2 ms | 107.2 ms |

The local sort takes the same time on both inputs (69.4 vs 69.0 ms at p = 16K). The difference is all
in the merges.

One cause is measurable without the GPU. `bench/crew_balance.py` computes, from the spec, the
segment of C that each processor writes in each round (checked against the `--trace` output).
A round lasts as long as its slowest processor:

| p | longest segment / (n/p), flights | random keys |
|---|---|---|
| 4,096 | 1.27 (round 1), 1.43–1.50 (rounds 2–12) | 1.02–1.03 |
| 8,192 | 1.26 (round 1), 1.43–1.50 | 1.03–1.06 |
| 65,536 | 1.47–1.50 | 1.10–1.16 |
| 1,048,576 | 1.49–1.51 | 1.37–1.49 |
| 4,194,304 | 1.53–1.60 | 1.53–1.60 |

On the flights, the busiest processor writes about 1.5× its share in almost every round. ARR_DELAY
takes only 1,749 distinct (integer) values, and the 22 most common, every minute from −18 to +3,
each hold more than a million flights, 56% of the data between them (−8 minutes alone: 1.87 M). The tie-break by
index puts every key of A with a given delay before every key of B with that delay, so near a common
delay the pivots of V come in runs from one list instead of alternating. Processor i takes everything
between V[2i−2] and V[2i], which then covers up to about one and a half chunks. With random keys the
pivots alternate and each processor gets very nearly n/p (1.03 at p = 4K). At very large p, n/p is a
handful of keys and rounding makes both inputs equally uneven (1.6 at p = 4M). That is why the
flights and random curves meet there.

This explains why the flights are slower at p = 4K–8K, where the random rounds are balanced (all
rounds: 139.2 vs 96.2 ms at p = 4K, 1.45×). It doesn't explain why the flights are *faster* at
p = 32K–1M, where they are also less balanced, or why the round times change from round to round
while the imbalance stays at 1.5. The likely reason is memory access again: long runs of one delay mean
a thread reads from one list for long stretches, so it streams fewer cache lines at a time, which is
exactly what hurt in that range of p in M5. Nsight Compute isn't installed, so this is not confirmed
with hardware counters. It is the first thing to measure in M7.

## Against the course's launches and numbers

| | course, Tesla T4 (Colab) | here, 32×128 | here, best launch |
|---|---|---|---|
| 25 M flights, GPU with transfers | 368.7 ms | 171.96 ms | 61.11 ms (4096×256) |
| 25 M flights, C `qsort` | 4,149 ms | 1,493 ms | 1,493 ms |
| GPU vs `qsort` | 11.25× | 8.68× | 24.4× |
| 1 M flights, GPU with transfers | 13.96 ms | 2.81 ms | 1.79 ms (512×256) |
| 1 M flights, C `qsort` | 117.4 ms | 51.6 ms | 51.6 ms |
| GPU vs `qsort` | 8.41× | 18.4× | 28.8× |

The course numbers are a baseline for context only. They were measured on another machine, and the
course's `qsort` sorted (delay, position) structs with a different comparison function. The course
also took the first N rows of its CSV, which is about the same set of flights as the first N keys here.
At 32×128, this GPU is 2.1× faster than the T4 at 25 M, and this CPU's `qsort` is 2.8× faster. That is why
the course's own launch gives a smaller speedup here (8.68×) than on Colab. The launch is the bigger
lever: at 25 M, letting p grow to 1M threads makes the sort 2.8× faster than at 32×128.

**8×32**, the course's small launch, is slower than `qsort` at every size but the smallest: 1.17× at
1 M, then 0.71×, 0.59×, 0.49× and 0.43× at 60.4 M (8.70 s). On the T4 it was 0.98× (course baseline).
With 256 threads, the local sort leaves each thread hundreds of thousands of keys to sort on its own.

## What this says about the PRAM model

On a PRAM, adding processors never hurts. Here the kernel time has an optimum, and past it more
threads cost more:

1. **Processors aren't free.** Past ≈ 55K threads they wait for the same 36 SMs, and each still pays
   for its share of V and its two Q(i) binary searches in every round. At p = 16M the pivots + V kernels
   alone take 79.4 ms, more than half the best total time.
2. **Every round costs a full pass over memory.** The PRAM counts steps. The GPU charges at least
   2.83 ms for each of the log₂ p rounds, however short each processor's segment is. Merge-based GPU
   sorts keep the first rounds in shared memory for this reason.
3. **Distinct keys are not "random" keys.** CREW MERGE's even split assumes the pivots of A and B
   interleave. Ties broken by index make all keys distinct, as the algorithm needs, but the pivots can
   still cluster, and then the busiest processor does 1.5× its share.

## How it was measured

- `bench/sweep_gpu_sort.sh` (parts `seq`, `full`, `sizes`, `random`, `balance`; about 15 minutes).
  `--n N` takes the first N flights in file (year) order. The random keys are the first 60,435,613 of
  `data/synthetic/random_a_100M.u64` (`gen_synthetic.py random`, seed 11, the same file as M5).
- GPU: `--reps 9` after at least 1 s of warm-up for each launch. Each phase is timed with
  `cudaEvent`s, and each round's two kernels separately (`round_ms` in the CSV is pivots + V +
  merge for each round). The keys live in page-locked host memory. Loading is never timed.
- Sequential: `build/seq sort`, `--reps 5`, `taskset -c 2` (a P-core).
- CUDA 13.5, driver 620.85.02, `sm_120`, `nvcc -O3`. Laptop on AC, `balanced` platform profile,
  no other GPU process, load average 0.76 at the start of the main run (`seq`, `full`, `sizes`; the GPU
  warmed from 47 °C to 61 °C) and 0.40 at the start of the `random` part (`machine.txt`).
- **Noise.** For most launches at 60.4 M, the fastest and slowest of the 9 kernel times are within
  1.5% of the median. The exceptions are 8×256 and 8192×256 (slowest run 2.7% and 4.6% above) and
  the launches at p = 4M, which vary by up to 5% either way (32768×128: −1.8% to +3.6%; 16384×256: −4.7%
  to +0.8%). So the three fastest launches, 32768×128 (112.67 ms), 16384×256 (113.58) and 131072×32
  (113.95), are a tie: what matters is p = 4M, not the block shape.
