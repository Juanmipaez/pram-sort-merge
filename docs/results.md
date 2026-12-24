# Results: every measurement in one place

This page collects the results of milestones M4–M8. It has two summary figures that put every method on
the same axes, the final sort table, and an index of all the other figures with links to their write-ups.
Every number here comes from the CSVs in `results/`, measured on one laptop: an Intel Core Ultra 9 275HX
(8 P + 16 E cores) and an NVIDIA RTX 5070 Laptop GPU, between 2026-12-22 and 2026-12-23, on AC power.
Each sweep's machine settings are in its `results/*/machine.txt`. Every timed run checked its output (sort:
non-decreasing, with the same count and hash as the input; merge: equal to SEQUENTIAL MERGE position by
position), and every check passed. Times are medians of 5–9 runs after a warm-up. Loading and parsing
are never timed.

## Every method on one plot

![Time vs n for every sort and merge, end to end](img/summary_time.png)

Both panels are end to end: the input starts in host memory and the output ends there, so the GPU
times include the PCIe copies (h2d + d2h). The dotted line is the CUDA CREW algorithm's kernels alone,
and the dashed gray line is the copies alone, the floor for any GPU method measured this way. Each
parallel method is shown at its fastest configuration for that n: OpenMP at any thread count and placement,
the GPU merge at any launch, the GPU sorts at the launches M8 picked from M7's sweep.

![Speedup over the fastest sequential method at each n](img/summary_speedup.png)

**Sorting** (left panels; first n of the 60.4 M flights, by arrival delay). The fastest hand-written sequential sort is
MERGESORT at every size. QUICKSORT takes about 1.75× as long. Against MERGESORT, end to end:

| | 1 M | 60.4 M |
|---|---:|---:|
| OpenMP CREW SORT, fastest p (23–24 threads) | 12.0× | 8.2× |
| CUDA CREW SORT v0 (M6) | 18.5× | 17.7× |
| CUDA CREW SORT shared-net (M7) | 22.3× | 21.9× |
| CUDA CREW SORT shared-net, kernels only | 36.7× | 31.0× |
| CUB DeviceMergeSort | 37.5× | 29.9× |
| CUB DeviceRadixSort | 41.9× | 38.8× |

- The GPU speedups change little from 1 M to 60.4 M flights: CREW SORT v0 stays at 16.8–18.5×, shared-net
  at 20.6–23.8× and CUB radix at 37.9–41.9×. CUB's merge sort is the exception, falling from 37.5× to 29.9×.
  The OpenMP speedup is 12.0× up to 4 M keys (32 MB, under the 36 MB L3 cache, so the merge rounds
  run in the cache). It falls to 8.2× once the rounds go to DRAM ([omp_sort.md](omp_sort.md)).
- The PCIe copies alone take 34.2 ms at 60.4 M, 29% of CREW SORT shared-net's 117.4 ms and half of
  CUB radix's 66.4 ms. On the kernels alone, CREW SORT shared-net (83.1 ms) is about as fast as the library
  merge sorts are end to end (86.1 ms).

**Merging** (right panels; random keys up to 200 M, with Spotify A + B as hollow markers). The baseline is
the faster of the two SEQUENTIAL MERGE variants for that input: branchless on random keys, branchy on Spotify.

| | random 200 M | Spotify A + B (20.3 M) |
|---|---:|---:|
| SEQUENTIAL MERGE, 1 P-core | 277.7 ms | 16.25 ms |
| OpenMP CREW MERGE, fastest p | 70.35 ms (3.95×, 10 threads) | 6.46 ms (2.52×, 23 threads) |
| CUDA CREW MERGE, kernels only | 22.97 ms (12.1×) | 1.90 ms (8.57×) |
| CUDA CREW MERGE, with copies | 135.1 ms (2.06×) | 13.28 ms (1.22×) |
| PCIe copies alone | 112.2 ms | 11.38 ms |

- A merge does one pass over its data, so a GPU merge end to end is mostly PCIe copying: the copies alone are
  83% of the CUDA time at 200 M. The GPU kernels are about 3× faster than the 24-core OpenMP merge, but with
  the copies the GPU is about half as fast ([gpu_merge.md](gpu_merge.md)).
- OpenMP CREW MERGE is 17.5× faster than sequential on 1 M random keys, where both lists fit in the caches,
  and settles near 4× from 20 M up, where it is limited by DRAM bandwidth ([omp_scaling.md](omp_scaling.md)).
- On Spotify the baseline is harder to beat. Long runs in the merged output come from the same list, so the
  branch predictor guesses right and the branchy SEQUENTIAL MERGE is nearly a copy: 16.25 ms for 20.3 M keys,
  against 27.93 ms for 20 M random keys. For the full Spotify merge the speedups are lower than for 20 M
  random keys: 2.52× vs 4.44× for OpenMP, 8.57× vs 13.7× for the kernels.

## The final sort table

From `.venv/bin/python bench/final_table.py`. Medians in ms. For the GPU: kernels, with the time including
the h2d and d2h copies in parentheses. The last column compares end-to-end times.

| method | 1 M | 4 M | 10 M | 25 M | 60.4 M | random 60.4 M | × MERGESORT (60.4 M) |
|---|---:|---:|---:|---:|---:|---:|---:|
| QUICKSORT | 58.3 | 256.1 | 682.9 | 1,787.3 | 4,511.5 | 4,636.0 | 0.57× |
| MERGESORT | 33.0 | 150.2 | 397.1 | 1,029.9 | 2,574.6 | 2,560.8 | 1.00× |
| C `qsort` | 51.6 | 220.9 | 578.9 | 1,483.5 | 3,728.0 | 6,355.1 | 0.69× |
| OpenMP CREW SORT, fastest p | 2.76 (p=23) | 12.5 (p=24) | 44.3 (p=24) | 123.1 (p=24) | 315.7 (p=24) | 328.2 (p=24) | 8.15× |
| CUDA CREW SORT v0 (M6) | 1.20 (1.78) | 6.68 (8.93) | 17.6 (23.6) | 46.9 (61.1) | 111.1 (145.2) | 116.0 (150.0) | 17.7× |
| CUDA CREW SORT shared-net (M7) | 0.90 (1.48) | 4.29 (6.54) | 11.0 (16.7) | 35.5 (49.9) | 83.1 (117.4) | 85.5 (119.6) | 21.9× |
| Thrust `sort` (radix) | 0.20 (0.78) | 1.56 (3.81) | 4.05 (9.67) | 13.2 (27.3) | 32.3 (66.4) | 26.6 (60.6) | 38.8× |
| Thrust `sort` + comparator (merge) | 0.28 (0.86) | 2.97 (5.23) | 7.13 (12.7) | 19.2 (33.9) | 52.3 (86.5) | 50.1 (84.4) | 29.8× |
| CUB `DeviceRadixSort` | 0.20 (0.79) | 1.54 (3.80) | 4.27 (9.91) | 13.1 (27.2) | 32.0 (66.4) | 32.1 (66.1) | 38.8× |
| CUB `DeviceMergeSort` | 0.30 (0.88) | 2.39 (4.64) | 7.12 (12.7) | 20.1 (34.3) | 52.3 (86.1) | 50.4 (84.7) | 29.9× |

Why radix sort wins, and what CREW SORT does well: [gpu_libsort.md](gpu_libsort.md).

## All figures

| figure | what it shows | data | write-up |
|---|---|---|---|
| [summary_time](img/summary_time.png) | every sort and merge, time vs n (log-log), end to end | `results/{omp_sort,gpu_libsort,omp_scaling,gpu_merge}` | this page |
| [summary_speedup](img/summary_speedup.png) | the same as speedups over the fastest sequential method | same | this page |
| [omp_merge_speedup](img/omp_merge_speedup.png) | OpenMP CREW MERGE speedup vs threads, by thread placement | `results/omp_scaling` | [omp_scaling.md](omp_scaling.md) |
| [omp_merge_gbps](img/omp_merge_gbps.png) | memory-bandwidth probe; CREW MERGE GB/s vs the copy ceiling | `results/omp_scaling` | [omp_scaling.md](omp_scaling.md) |
| [omp_merge_sizes](img/omp_merge_sizes.png) | CREW MERGE GB/s vs threads for each input size (caches) | `results/omp_scaling` | [omp_scaling.md](omp_scaling.md) |
| [gpu_merge_time](img/gpu_merge_time.png) | GPU CREW MERGE time vs p, next to the CPU merges | `results/gpu_merge` | [gpu_merge.md](gpu_merge.md) |
| [gpu_merge_gbps](img/gpu_merge_gbps.png) | GPU CREW MERGE GB/s vs p, by size, vs the copy ceiling | `results/gpu_merge` | [gpu_merge.md](gpu_merge.md) |
| [gpu_merge_breakdown](img/gpu_merge_breakdown.png) | where the time goes: CPU vs GPU, kernels vs PCIe | `results/gpu_merge` | [gpu_merge.md](gpu_merge.md) |
| [gpu_sort_time](img/gpu_sort_time.png) | GPU CREW SORT v0 time vs p and vs n | `results/gpu_sort` | [gpu_sort.md](gpu_sort.md) |
| [gpu_sort_rounds](img/gpu_sort_rounds.png) | stacked per-round breakdown; each round vs the copy floor | `results/gpu_sort` | [gpu_sort.md](gpu_sort.md) |
| [gpu_sort_v1_time](img/gpu_sort_v1_time.png) | the M7 GPU variants: time vs p and vs threads per block | `results/gpu_sort_v1` | [gpu_sort_v1.md](gpu_sort_v1.md) |
| [gpu_sort_v1_phases](img/gpu_sort_v1_phases.png) | stacked phases per variant; best variant over v0 by n | `results/gpu_sort_v1` | [gpu_sort_v1.md](gpu_sort_v1.md) |
| [omp_sort_speedup](img/omp_sort_speedup.png) | OpenMP CREW SORT speedup vs threads, by placement and size | `results/omp_sort` | [omp_sort.md](omp_sort.md) |
| [omp_sort_phases](img/omp_sort_phases.png) | local sort vs merge rounds vs threads; rounds vs the copy floor | `results/omp_sort` | [omp_sort.md](omp_sort.md) |
| [gpu_libsort](img/gpu_libsort.png) | CREW SORT vs Thrust/CUB: kernel time vs n, speedups at 60.4 M | `results/gpu_libsort` | [gpu_libsort.md](gpu_libsort.md) |

## Caveats

- **Two CPU protocols.** The CPU merge rows (`results/omp_scaling`, M4) ran every thread count back to back
  in one program. The CPU sort rows (`results/omp_sort`, M7) cool the package down before each thread count,
  which made the 24-thread sorts faster, not only steadier ([omp_sort.md](omp_sort.md#how-it-was-measured)).
  Each panel uses a single protocol, and the merge numbers were not rerun with the cool-down.
  The OpenMP merge rows used in the summary figures are clean (max/min ≤ 1.04 over their runs).
- **GPU memory clock.** At default driver settings the memory clock switches between 12001, 11001 and
  9001 MHz from one run to the next, so the bandwidth-bound GPU sorts have levels. Medians at default
  clocks are reported ([gpu_libsort.md](gpu_libsort.md#the-memory-clock)).
- **GPU copy floors.** They come from M5's probe (`results/gpu_merge/bandwidth.csv`, 341 GB/s on 381 MiB arrays).
  `results/gpu_libsort/bandwidth.csv` was added to the M8 sweep later and ran on its own a day after the sorts;
  it gives 340.4 GB/s on 461 MiB arrays, so the floors don't change.
- The GPU sorts and the OpenMP sort cover the first 1, 4, 10 and 25 M flights and all 60.4 M. The merges cover
  1, 4, 20, 50 and 200 M random keys (n = r + s), plus the Spotify merge at 1 M, 4 M and the full 20.3 M.

## How to reproduce

```sh
make                                                    # build/ (ARCH=sm_75 for a T4)
.venv/bin/python bench/run_benchmarks.py                # status: which sweep parts have their CSV
.venv/bin/python bench/run_benchmarks.py run --dry-run  # the plan, and a check that the inputs exist
.venv/bin/python bench/run_benchmarks.py run            # every missing part, then every plot + the table
.venv/bin/python bench/run_benchmarks.py plots          # only the plots and the table
```

`run_benchmarks.py` runs the six sweeps in order (`bench/sweep_{omp_scaling,gpu_merge,gpu_sort,gpu_sort_v1,omp_sort,gpu_libsort}.sh`),
each with only the parts whose CSV is missing, so a stopped run resumes when given the same command. Running everything
takes about two hours. Before each sweep it waits for a quiet machine (load average ≤ 2, no GPU process), and it stops
if the laptop is on battery. `run omp-sort:seq,sizes` runs single parts. `--results DIR` writes a complete new set
somewhere else (on another machine, for instance), and `plots --results DIR` draws from it.
The inputs it can't make are the flights and Spotify binaries (see the [README](../README.md#data)).
