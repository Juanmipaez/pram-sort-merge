# How CREW MERGE scales on 24 cores (OpenMP)

CREW MERGE ([spec](../CLAUDE.md), code in `src/crew_merge_omp.c`) with p OpenMP threads as the
p PRAM processors, on an Intel Core Ultra 9 275HX: 8 performance cores (CPUs 0–7) and
16 efficient cores (CPUs 8–23), no hyper-threading, one 36 MB L3.

**Short version.** The merge stops scaling when it reaches the memory bandwidth, which takes about
8 threads. On 200 M random keys the best speedup over SEQUENTIAL MERGE is 3.95×, and on the
Spotify A + B merge it is 2.52×. Both numbers are about what the copy bandwidth allows
(copy GB/s ÷ the sequential merge's GB/s). Thread placement (P-cores, E-cores, close, spread)
hardly matters once the merge is at that ceiling. What does matter is how the idle threads wait:
waking up a sleeping team costs about 1 ms per call.

All numbers below come from `results/omp_scaling/*.csv` (2026-12-22, `machine.txt` has the
settings). Speedups are the median time of SEQUENTIAL MERGE on one P-core divided by the median
time of CREW MERGE. GB/s counts every key read once and written once (16 bytes per key), the
same way the bandwidth probe counts its bytes.

![CREW MERGE speedup vs threads](img/omp_merge_speedup.png)

![Bandwidth probe and CREW MERGE GB/s vs threads](img/omp_merge_gbps.png)

## The ceiling: memory bandwidth

`build/bandwidth` (`bench/bandwidth.c`) runs four kernels over two 1 GiB arrays, split into
contiguous chunks like the merge's segments. Best values on all 24 cores:

| kernel | 1 thread | best | what it does |
|---|---|---|---|
| read | 32.2 GB/s | 87.1 GB/s (8 threads) | `sum += a[i]` |
| copy | 29.0 GB/s | 46.2 GB/s | `c[i] = a[i]`, plain stores |
| memcpy | 52.0 GB/s | 73.1 GB/s | glibc `memcpy` (non-temporal stores for large copies) |
| write | 17.9 GB/s | 38.1 GB/s | `c[i] = i`, plain stores |

The merge loop writes with plain stores, so **copy** is its ceiling. Copy saturates at about
6 threads (45.7 GB/s) and stays flat after that. It is much lower than read because a plain store
first reads the cache line it writes (write-allocate). Assuming that happens, copy moves 1.5× the
bytes it counts, 1.5 × 45.8 ≈ 69 GB/s at 24 threads. That is close to memcpy's 71.3 GB/s, which
skips the extra read with non-temporal stores. The two figures are consistent.

The ceiling depends on the working set. A merge of the full Spotify A + B (20.3 M keys) reads A
(91 MB) and B (72 MB) and writes C (163 MB). On arrays of that size (155 MiB each) the copy probe
reaches 50.2 GB/s, because part of the data stays in the L3. The plots use the probe whose size is
closest to each merge.

A simple bound on the speedup follows: copy GB/s ÷ the sequential merge's GB/s.

| input | SEQUENTIAL MERGE | bound | CREW MERGE, best |
|---|---|---|---|
| random, 200 M keys | branchless, 277.7 ms = 11.5 GB/s | 46.2 / 11.5 ≈ 4.0× | 70.35 ms = 45.5 GB/s, **3.95×** (10 threads) |
| Spotify A + B, 20.3 M | branchy, 16.25 ms = 20.0 GB/s | 50.2 / 20.0 ≈ 2.5× | 6.46 ms = 50.4 GB/s, **2.52×** (23 threads) |

The Spotify merge starts closer to the ceiling because one thread already gets 20 GB/s.
In the sorted streams of A and B, long runs come from the same list, the branch predictor gets
them right, and the branchy variant becomes a near-copy. That leaves only 2.5× of headroom.
Random keys make one thread's merge compute-bound (11.5 GB/s, one comparison it can't predict
per key), so there is more room to grow.

The same bound explains the most flattering number in the sweep: CREW MERGE with the
*branchy* per-processor merge on random keys is 8.42× faster than the branchy SEQUENTIAL MERGE
(613.8 → 72.9 ms at 24 threads). That speedup is large only because the baseline is slow:
the absolute time equals the branchless version's (72.97 ms). The extra work per key scales with
the threads. The memory traffic doesn't. For the same reason, on Spotify with 24 threads, the
branchless variant (6.51 ms) is now slightly faster than the branchy one (7.06 ms), the opposite of
the sequential ranking.

## Where it flattens, and P-cores vs E-cores

Five placements, all with the same thread counts, built from `taskset`, `OMP_PLACES=cores` and
`OMP_PROC_BIND`:

| config | CPUs | binding | at p threads the team runs on |
|---|---|---|---|
| close | 0–23 | close | the first p cores: P-cores first, then E-cores |
| spread | 0–23 | spread | p cores spread evenly over 0–23 (P and E mixed) |
| unbound | 0–23 | none | wherever the Linux scheduler puts them |
| pcores | 0–7 | close | P-cores only (p > 8 oversubscribes them) |
| ecores | 8–23 | close | E-cores only (p > 16 oversubscribes them) |
| close-active | 0–23 | close | as close, with `OMP_WAIT_POLICY=active` (next section) |

- **The curve flattens at about 8 threads** for both inputs, which is the point where the copy
  probe saturates. Past that, the time stays within a few percent up to 24 threads. Random,
  close: 3.76× at 8 threads, 3.77× at 24.
- **The 8 P-cores alone reach the plateau.** With P-cores only, random keys get 3.77× at 8 threads
  and Spotify 2.07×. Adding the 16 E-cores adds threads but no bandwidth.
- **An E-core is a bit slower, but the same memory system feeds it.** On one thread, an E-core
  runs the merge at 0.85× (Spotify) to 0.86× (random) of a P-core. Eight E-cores are clearly
  behind eight P-cores (random: 3.16× vs 3.77×; Spotify: 1.55× vs 2.07×). Sixteen E-cores reach
  the same plateau (random: 3.82×).
- **Uneven cores don't hurt here.** CREW MERGE gives every processor the same amount of work, so
  in a compute-bound program the slowest core (an E-core) would set the time. Here the cores
  mostly wait for memory, so close (P first) and spread (P and E mixed) end within a few percent
  of each other. This will matter more for the compute-heavy local sorts of CREW SORT (M7).
- **Leaving it to the OS is the worst choice on Spotify:** 9.03 ms (1.80×) at 24 threads, against
  8.18–8.20 ms when bound. The difference is within noise on random keys.
- **Oversubscription (32 and 48 threads)** costs nothing with the default wait policy, but see below.

## Waking up the team costs about 1 ms

Every timed call follows untimed single-thread work: zeroing C and checking it against
SEQUENTIAL MERGE. With libgomp's default wait policy, idle threads spin for a while and then
sleep, so each call starts by waking up the team. With `OMP_WAIT_POLICY=active` they keep
spinning (close-active):

| input, 24 threads (close) | default | active |
|---|---|---|
| random, 200 M | 73.58 ms | 72.97 ms |
| Spotify A + B, 20.3 M (branchy) | 8.20 ms (1.98×) | 7.06 ms (2.30×) |
| random, 1 M | 1.313 ms | 0.079 ms |

About 1 ms per call is nothing for a 73 ms merge, 14% of an 8 ms one, and the whole time of a
small one: with the default policy, 24 threads merge 1 M keys barely faster than one (1.39 ms).
Active waiting has a price. Spinning threads keep their cores busy, so with more threads than
cores they steal time from the threads doing work. On Spotify, 48 threads drop from 2.30× to
1.82× (close-active), while the default policy stays at 1.99×.

Which number is right depends on the program. A program that calls the merge once after serial
work pays the wake-up. A program that keeps the team busy (like CREW SORT's merge rounds,
back to back) mostly doesn't.

![CREW MERGE GB/s by input size](img/omp_merge_sizes.png)

## Small inputs fit in the caches

With active waiting, the size series shows the caches (24 threads):

| n (random keys) | bytes moved | CREW MERGE | GB/s |
|---|---|---|---|
| 1 M | 16 MB | 0.079 ms | 203 |
| 4 M | 64 MB | 0.560 ms | 114 |
| 20 M | 320 MB | 6.29 ms | 50.9 |
| 50 M | 800 MB | 17.6 ms | 45.4 |
| 200 M | 3.2 GB | 73.0 ms | 43.9 |

At 1 M keys, A, B and C (16 MB) fit in the 36 MB L3 and in the cores' combined 40 MB of L2,
so the merge scales almost linearly up to 24 threads: 17.5× over SEQUENTIAL MERGE's 1.386 ms.
From 20 M keys on, it is back at the DRAM ceiling. Spotify shows the same at 1 M (107 GB/s) and
4 M (87 GB/s). The copy probe on such small arrays (1,197 and 321 GB/s for 1 M and 4 M) runs for
tens of microseconds, so it is in the CSV but not used as a ceiling.

## What this says about the PRAM model

On a CREW PRAM, any processor reads any memory cell in one step, and memory bandwidth grows
with p. The real machine has one memory system that 6–8 cores already saturate. So CREW MERGE's
O(n/p + log n) time holds here only while n/p fits in cache or p is small. After that, the time is
n × 16 bytes ÷ the memory bandwidth, whatever p is. The algorithm's own overhead is small:
the pivots, V and the Q(i) are O(p log n) binary searches, and with ≥ 20 M keys and a bound thread, CREW MERGE
on one thread runs as fast as SEQUENTIAL MERGE (0.97–1.01×).

## How it was measured

- `bench/sweep_omp_scaling.sh` (Spotify A + B, and two lists of 100 M random keys with distinct
  indices). `--reps 7`, with at least 1 s of warm-up for each p. Every run was checked against
  SEQUENTIAL MERGE position by position. All checks passed.
- SEQUENTIAL MERGE baselines pinned to P-core 2 (`taskset -c 2`). Plots: `bench/plot.py omp-scaling`.
- Laptop on AC, `balanced` platform profile, `powersave` governor with `balance_performance` EPP,
  gcc 16.2.1 `-O3 -march=native`. Nothing else heavy was running (no GPU jobs, load average ≤ 1.6
  at the start).
- **Noise.** A first full sweep was thrown away. In it, a few thread counts had all their reps
  about 6× slower than their neighbours, and the low bandwidth points didn't reproduce when rerun.
  The sweep kept here has one such row: `close-active`, branchy merge on random keys, 22 threads,
  469.8 ms against 72.9–80.6 ms around it. Rerunning that point gave normal times. It is left in
  the CSV, and it isn't in a plotted series. The cause is unknown (something else on the machine
  for a few seconds). Bound threads can't move away from a busy core, and every processor has
  the same amount of work, so one slow core holds up the whole merge.
- Inputs of 1 M and 4 M keys run for under 1.5 ms, so their medians vary from run to run by more
  than the larger inputs do.
