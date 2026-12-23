# CREW SORT on the CPU (OpenMP)

CREW SORT ([spec](../CLAUDE.md), code in `src/crew_sort_omp.c`) on the flights, sorted by arrival
delay: all 60,435,613 of them (2009–2018), plus the first 1 M, 4 M, 10 M and 25 M. Same CPU as
[omp_scaling.md](omp_scaling.md): a Core Ultra 9 275HX, 8 performance (P) cores + 16 efficient (E) cores,
no hyper-threading.

**Short version.** With 24 threads, all 60.4 M flights sort in **317–321 ms**. That's 14.2× faster
than SEQUENTIAL QUICKSORT on one P-core (4.51 s) and 8.1× faster than MERGESORT (2.57 s). Which
cores the threads run on stops mattering at 24 threads, where every core gets one thread. The time
splits into two parts that behave differently:
- **The local QUICKSORT** (213 ms at 24 threads) scales with the cores. Its pace is set by the
  E-cores, because every chunk is the same size and an E-core runs QUICKSORT 16% slower.
- **The ⌈log₂ p⌉ merge rounds** (107 ms at 24 threads) don't get faster with more threads. Each
  round reads and writes all n keys and takes 21–22 ms, within 2–8% of the 20.7 ms floor set by
  the copy bandwidth.

So past 16 threads, each new round costs about as much as the extra cores save. Going from 16 to
17 threads makes the sort slower (373 → 387 ms). For comparison, the GPU version sorts the same keys
in 147.0 ms including the PCIe copies ([gpu_sort.md](gpu_sort.md)), 2.2× faster than the best CPU run.

All numbers below come from `results/omp_sort/*.csv` (2026-12-23, settings in `machine.txt`), made by
`bench/sweep_omp_sort.sh`. Times are medians of 5 runs after a warm-up, and every thread count ran
after a cool-down (see [How it was measured](#how-it-was-measured)). Every run was checked (sorted,
and the same count and hash as the input), and all passed.

![CREW SORT speedup vs threads](img/omp_sort_speedup.png)

## How the work maps onto the CPU

The whole sort is one OpenMP parallel region. Processor t is iteration t of each `omp for` loop
(`schedule(static, 1)`), so with p threads thread t is processor t throughout:

1. **Local sort.** Each processor sorts its chunk of ⌈n/p⌉ keys with the iterative QUICKSORT of
   `seq_sort.c` (median of three). Chunks are clamped to n, not padded, as on the GPU.
2. **⌈log₂ p⌉ rounds.** Round u merges sequences of 2^(u−1) chunks in pairs. Every processor that
   made the two sequences joins their CREW MERGE. In the first loop they place the pivots in the
   group's V; in the second each one computes its Q(i) and merges its segment into the other buffer.
   The barrier at the end of each loop separates the PRAM steps, where the GPU uses kernel boundaries.

The index arithmetic (chunks, groups, pivots, Q(i)) is the same code as on the GPU (`src/crew_common.h`),
and `--trace` prints the same trace as `build/cuda sort --trace`.

## The sequential baselines

One P-core (`taskset -c 2`), the same keys:

| n | QUICKSORT | MERGESORT | C `qsort` |
|---|---|---|---|
| 1 M | 58.3 ms | 33.0 ms | 51.6 ms |
| 4 M | 256.1 ms | 150.2 ms | 220.9 ms |
| 10 M | 682.9 ms | 397.1 ms | 578.9 ms |
| 25 M | 1,787 ms | 1,030 ms | 1,484 ms |
| 60.4 M | 4,512 ms | 2,575 ms | 3,728 ms |
| 60.4 M random keys | 4,636 ms | 2,561 ms | 6,355 ms |

The speedups are over QUICKSORT because that is the sort CREW SORT runs on each chunk: with 1 thread,
CREW SORT is QUICKSORT (4,506 ms). MERGESORT is 1.75× faster than QUICKSORT on one core, so CREW SORT is
8.1× faster than the best sequential sort written here.

## Where the time goes

![Local sort vs merge rounds, and each round's time](img/omp_sort_phases.png)

`close`, `OMP_WAIT_POLICY=active`, all flights:

| threads | total | local QUICKSORT | merge rounds | rounds | each round |
|---|---|---|---|---|---|
| 1 | 4,506 ms | 4,506 ms | — | 0 | — |
| 2 | 2,234 ms | 2,200 ms | 34.1 ms | 1 | 34.1 ms |
| 4 | 1,147 ms | 1,090 ms | 57.1 ms | 2 | 28.0–29.1 ms |
| 8 | 665 ms | 595 ms | 69.9 ms | 3 | 23.0–23.7 ms |
| 16 | 373 ms | 288 ms | 84.6 ms | 4 | 20.8–21.9 ms |
| 17 | 387 ms | 283 ms | 103.6 ms | 5 | |
| 24 | 321 ms | 213 ms | 107.5 ms | 5 | 21.1–22.3 ms |
| 32 | 397 ms | 287 ms | 106.7 ms | 5 | 21.6–22.5 ms |
| 48 | 327 ms | 196 ms | 126.1 ms | 6 | 21.2–22.4 ms |

("Merge rounds" counts the pivot step and the merge step of every round. The local sort includes
waking the thread team once.)

**The local sort** follows SEQUENTIAL QUICKSORT / p closely up to 16 threads, then falls behind:
213 ms at 24 threads against 188 ms for a perfect split. Every processor gets the same number of
keys, and the sort waits for the slowest. With only E-cores, 1 thread takes 5,234 ms, 16% slower
than a P-core. So once the E-cores are in use they set the pace, and the extra speed of the P-cores
is wasted.

**The merge rounds** cost the same whatever the round and whatever the number of threads, once there
are enough threads to fill the memory bandwidth. Each round reads and writes all n keys (16 bytes per
key, 967 MB in total). The copy probe in `results/omp_scaling/` reached 46.8 GB/s on arrays of the same
size, a floor of 20.7 ms per round. With 16 threads or more, the rounds take 20.8–22.5 ms, at most 9% above
that floor. With fewer threads they can't use all the bandwidth: 34 ms with 2 threads, 23–24 ms with 8.
This is the same limit the CREW MERGE runs hit in [omp_scaling.md](omp_scaling.md).

**Together:** the time is roughly local sort + ⌈log₂ p⌉ × 21 ms. Adding threads shrinks the first term,
and every time p passes a power of two the second term grows by one round. From 16 to 17 threads, the
local sort saves 5 ms and the new round costs 19 ms, so the sort gets slower. From 17 to 24 threads
there is no new round, and the time drops again to 321 ms. At 24 threads the five rounds are a third of
the time, and no number of threads can bring them under 5 × 20.7 = 103 ms.

**More threads than cores.** With 32 threads, some cores run two threads, and the slowest core sorts
2 × n/32 = n/16 keys: the local sort takes 287 ms, the same as with 16 threads, and the sort has 5
rounds. With 48, every core runs exactly two threads, so the work is even again (196 ms of local sort),
but there are 6 rounds. Both are slower than 24 threads. With more threads than cores, the pivot step
also costs 4.2 ms instead of 0.01 ms, because the barrier waits for threads that aren't running.

## P-cores and E-cores

| placement | 8 threads | 16 threads | 24 threads | best |
|---|---|---|---|---|
| unbound (the OS decides) | 638 ms | 391 ms | 318 ms | 14.2× at 24 |
| close (P-cores first) | 653 ms | 375 ms | 321 ms | 14.1× at 24 |
| spread | 661 ms | 438 ms | 317 ms | 14.2× at 24 |
| close, `OMP_WAIT_POLICY=active` | 665 ms | 373 ms | 321 ms | 14.1× at 24 |
| P-cores only (CPUs 0–7) | 649 ms | 655 ms | 663 ms | 7.0× at 8 |
| E-cores only (CPUs 8–23) | 666 ms | 379 ms | — | 11.9× at 16 |

- **The 8 P-cores alone** reach 649 ms (7.0×). More threads on the same 8 cores add nothing.
- **The 16 E-cores alone** reach 379 ms (11.9× over a P-core, 13.8× over their own 1-thread time),
  almost as fast as all 24 cores with 16 threads.
- **At 24 threads** every placement uses each core once, and the four of them land within 1.3% of
  each other (317–321 ms). Below 24, `spread` is the slowest (438 ms at 16 threads).
- **The wait policy** hardly matters here (373 vs 375 ms at 16 threads, 321 for both at 24). The sort
  has one parallel region and two barriers per round, so the team wakes up only once. CREW MERGE in
  [omp_scaling.md](omp_scaling.md) paid that ~1 ms on every call.

## Smaller inputs fit in the caches

`close`, `OMP_WAIT_POLICY=active`, 24 threads:

| n | QUICKSORT, 1 P-core | CREW SORT | speedup | merge rounds |
|---|---|---|---|---|
| 1 M | 58.3 ms | 3.36 ms | 17.3× (21.2× at 23 threads, 2.76 ms) | 0.28 ms |
| 4 M | 256.1 ms | 12.5 ms | 20.4× | 1.78 ms |
| 10 M | 682.9 ms | 44.3 ms | 15.4× | 14.9 ms |
| 25 M | 1,787 ms | 123.1 ms | 14.5× | 42.8 ms |
| 60.4 M | 4,512 ms | 320.9 ms | 14.1× | 107.5 ms |

Up to 4 M keys (32 MB, under the 36 MB L3 cache), each round runs in the cache in 0.3–0.4 ms, so the
merges are cheap. Then the speedup is set by the local sort alone, about 20× on 24 cores. From 10 M keys
up, the rounds go to DRAM and cost as much per key as for the full flights. At 1 M keys a whole sort
takes 3–4 ms, and two thread counts were noisy inside their own run (4.0 ms at 20 threads, 7.7 ms at 32,
against about 3 ms around them).

## Flights vs random keys, branchy vs branchless merge

24 threads, `close`, `OMP_WAIT_POLICY=active`, 60.4 M keys:

| | branchy merge | branchless merge |
|---|---|---|
| flights | 320.9 ms | 315.7 ms |
| random keys | 331.6 ms | 328.2 ms |

The per-processor merge variant changes the total by 1–2%. The rounds are limited by memory bandwidth,
not by branch mispredictions. The random keys are 3% slower, the same gap as their sequential QUICKSORT
(4,636 vs 4,512 ms). The flights' many tied delays don't hurt the CPU sort, and their keys are all
distinct thanks to the index tie-break ([keys.md](keys.md)).

## How it was measured

- `bench/sweep_omp_sort.sh`. Each thread count is its own `build/omp sort` run: load, a warm-up, then
  5 timed runs (`--reps 5`, `omp_get_wtime()`). The sequential baselines are pinned to P-core 2.
  Plots: `bench/plot.py omp-sort`, with the copy ceiling taken from `results/omp_scaling/`.
- Laptop on AC (checked before and after every run), `balanced` platform profile, `powersave`
  governor with `balance_performance` EPP, gcc 16.2.1 `-O3 -march=native`, nothing else heavy running.
- **Cool-down.** With 24 threads the package reaches 100 °C within about a second and throttles.
  In the first sweep, which ran every thread count back to back in one program, the last runs were
  about 10% slower than the first ones. So each thread count now starts only once the package is at
  60 °C or less (waiting at most 30 s). This made the multi-core times faster, not only steadier
  (close-active at 24 threads: 433 ms back to back, 321 ms with the cool-down). The two protocols
  can't be compared, so all eight parts were run again with the cool-down.
- **Stall guard.** In that first sweep, a few runs stalled for several seconds, up to 13× slower,
  on AC and on an otherwise idle machine. The cause is still unknown. Now a result is rerun (up to 3
  times) when one of its runs is over 1.5× its fastest, or when its median is over 1.5× the best
  median with fewer threads (or SEQUENTIAL QUICKSORT), if the gap is also over 20 ms. Each rerun is
  logged to `stalls.log`. In the final sweep the guard never fired. The worst max/min ratios are
  1.11 on the full flights and 1.33 on 10 M flights at 24 threads (one run of 58 ms against a median
  of 44 ms, a 14 ms gap, under the guard's 20 ms), plus the noisy 1 M rows above.
- The thrown-away first sweep is not in `results/`. `machine.txt` keeps the settings of every run.
