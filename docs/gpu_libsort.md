# CREW SORT against library sorts: Thrust and CUB

M6 and M7 ([gpu_sort.md](gpu_sort.md), [gpu_sort_v1.md](gpu_sort_v1.md)) took CREW SORT on the GPU from
110.6 to 83.0 ms of kernel time on all 60.4 M flights. That is fast next to the sequential sorts, but the
fair comparison is with what a programmer would actually call: the sorts in NVIDIA's own libraries. M8 runs
four of them on the same 64-bit keys, in the same session as CREW SORT (`build/cuda libsort`, code in
`src/baselines_gpu.cu`, the project's only C++):

| name | call | algorithm |
|---|---|---|
| `thrust` | `thrust::sort(par, d, d + n)` | radix sort (Thrust dispatches to CUB's radix sort for `uint64_t` with `<`) |
| `thrust-merge` | `thrust::sort(par, d, d + n, KeyLess())` | merge sort (a comparator Thrust doesn't recognise forces the comparison path) |
| `cub-radix` | `cub::DeviceRadixSort::SortKeys` (`DoubleBuffer`) | radix sort, onesweep, 8-bit digits |
| `cub-merge` | `cub::DeviceMergeSort::SortKeys` | merge sort: block sort of 2,048-key tiles, then merge passes |

**Short version.** The radix sorts win clearly: **32.0 ms** of kernel time on all 60.4 M flights
(66.4 ms with the copies), against 83.1 ms (117.4 ms) for CREW SORT `shared-net`. That makes them 2.6× faster on the kernels
and 1.8× faster end to end. The library merge sorts, which compare keys like CREW SORT does, take 52.3 ms (86.1 ms):
CREW SORT is within **1.6×** of them on the kernels and **1.36×** end to end. At full memory clock, CUB's radix
sort runs at 97% of the copy-bandwidth floor for its 9 passes over the keys. No comparison sort can get
that close, because it needs ~16 passes over the keys here. Everything on the GPU is still far ahead of the CPU: the radix sorts are
38.8× faster than MERGESORT on one P-core, copies included, and CREW SORT is 21.9×.

All numbers below come from `results/gpu_libsort/{libs,crew}.csv` (2026-12-23, settings in
`machine.txt`), made by `bench/sweep_gpu_libsort.sh` at the driver's default clocks. GPU times are medians of 9 runs after a
warm-up. The CPU rows come from `results/omp_sort/` (M7, same machine, same day). Every one of the
36 GPU runs was checked (sorted, and the same count and hash as the input), and all passed. One
caveat runs through all of it: at default settings the driver switches the GPU's memory clock between
12001, 11001 and 9001 MHz from one run to the next, and the bandwidth-bound library sorts show it. See
[The memory clock](#the-memory-clock) below. It changes the size of the gaps, not their order.

![GPU kernel time vs n, and every method against MERGESORT at 60.4 M](img/gpu_libsort.png)

## The final table

Every sort in the project on the same keys (`.venv/bin/python bench/final_table.py`). Medians in ms;
for the GPU, kernel time and, in parentheses, the time with the h2d and d2h copies. The last column is
the speedup over MERGESORT on all 60.4 M flights (GPU: with copies, since the CPU sorts start and end in host memory).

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

CREW SORT runs at M7's fastest launch for each size (1 M: 512×256 … 60.4 M: 16384×256), which
reproduces M7: 83.07 ms for `shared-net` at 60.4 M (M7: 83.02). The sequential sorts run on one
P-core; OpenMP CREW SORT is the fastest of all thread counts and placements measured in M7
([omp_sort.md](omp_sort.md)).

Read the rows in pairs:

- **Thrust and CUB are the same code.** `thrust` and `cub-radix` agree within 6% everywhere
  except random keys at 60.4 M (26.6 vs 32.1 ms). That one gap is the memory clock: both sort at the
  same speed when the clock is the same (below). The merge pair agrees within 1% at 10 M and 60.4 M.
  At 4 M Thrust's merge sort is 24% slower than CUB's (2.97 vs 2.39 ms), and its runs spread from
  2.40 to 2.99 ms, which looks like the memory clock again.
- **The radix sorts don't care about the input; the comparison sorts barely do.** CUB's radix sort
  takes 32.0 ms on the flights and 32.1 ms on random keys. CREW SORT is 3% slower on random keys
  (85.5 vs 83.1 ms), as in M6 and M7.

## Why radix sort wins

A radix sort never compares two keys. CUB's onesweep radix sort (CUB 3.5.0, the version in CUDA 13.5)
splits each 64-bit key into eight 8-bit digits. One kernel first counts every digit of every key
(one read of the keys). Then, for each digit from the lowest, one pass reads all keys and writes them
to their place for that digit. That is 8 passes, each reading and writing 8 bytes per key, plus
the histogram read: **136 bytes per key**, fixed, whatever the order of the input.

At the GPU's copy bandwidth (341 GB/s, the probe on 381 MiB arrays in `results/gpu_merge/bandwidth.csv`,
as in M6; the same probe on 461 MiB arrays, `results/gpu_libsort/bandwidth.csv`, gives 340.4 GB/s),
136 bytes × 60,435,613 keys take at least **24.10 ms**. CUB's fastest runs take 24.85 ms:
**97% of the floor**. The median (32.0 ms) is that same floor at the lower memory clock (see below). There is almost nothing left to gain: the sort is limited only by moving the keys.

A comparison-based merge sort moves the keys more often. CUB's merge sort first sorts tiles of
2,048 keys (256 threads × 8 keys) inside each block, then merges pairs of sorted runs until one is
left: ⌈log₂(60,435,613 / 2,048)⌉ = 15 merge passes. That is 16 passes at 16 bytes per key,
256 bytes per key in all, and a floor of 45.4 ms at 341 GB/s. Its fastest runs take 49.7 ms (91%).
So the merge sorts are also close to their own floor. They lose to radix sort because they have to make
more passes, not because they run them badly. Radix sort's pass count depends on the key width
(64 bits / 8); merge sort's grows with log₂ n.

## What separates CREW SORT from the library merge sorts

`shared-net` and CUB's merge sort do the same work: sort small pieces inside blocks, then merge pairs
of runs, one pass over memory per round. At 60.4 M keys, the in-block stage does about the same amount
of sorting in both (3,840 keys per block in shared memory for CREW SORT, 2,048 for CUB). CREW SORT then
needs 14 global rounds, CUB 15 passes. So the 1.6× gap isn't the number of passes. It is what each pass costs:

- **A pass of CUB's merge sort costs about the copy floor**: 49.7 ms over 16 passes is ~3.1 ms each,
  against 2.83 ms to read and write the keys once. A CREW SORT global round costs ~4.65 ms
  (M7, [gpu_sort_v1.md](gpu_sort_v1.md)): 1.6× the floor.
- **The work split.** Each CREW SORT round first runs a separate kernel for the pivots and V (binary
  searches by every processor): 15.9 ms of `shared-net`'s 83.1 ms. Merge path, which CUB uses, finds
  each block's split points with one binary search per block and needs no global V.
- **Memory access.** In CREW MERGE each thread merges its own contiguous segment, so the 32 threads of a
  warp read 32 far-apart addresses at each step ([gpu_merge.md](gpu_merge.md)). CUB's merge passes load
  a tile cooperatively (warp-transposed, coalesced loads), merge it in shared memory and store it
  coalesced.
- **The in-block stage.** `shared-net`'s local sort plus 8 in-block rounds take 18.0 ms, 22% of its
  kernel time. CUB's block sort is one of its 16 passes.

End to end, the gap shrinks: the copies (34.2 ms for 60.4 M keys at ~28.6 GB/s over PCIe 5.0 ×8) cost
the same for every GPU sort. They are half of the radix sort's 66.4 ms, and 29% of CREW SORT's 117.4 ms.

## What CREW SORT does well

- **Its cost is predictable from the model.** CREW SORT's run time follows from the PRAM analysis:
  a local sort, then ⌈log₂ p⌉ rounds of CREW MERGE, each with a provably bounded segment per
  processor (`bench/crew_balance.py` computes the busiest processor's segment from the spec, and it
  matches `--trace`). The same index arithmetic (`src/crew_common.h`) runs on 24 CPU cores and on the
  GPU, and both produce the same trace as the course notes.
- **It is a comparison sort, and a competitive one.** On the kernels, `shared-net` is within 1.6× of
  CUB's tuned merge sort at 60.4 M and within 1.4–1.9× from 4 M up (3× at 1 M, where launches dominate).
  CREW SORT needs only `<`, like the library merge sorts. A radix sort needs keys whose bits sort in
  the right order. These keys have that only because of the transform in [keys.md](keys.md). Keys
  compared by an arbitrary function (strings, tuples, a custom order) would rule radix sort out, and
  then the comparison is with the merge sorts.
- **It is 21.9× MERGESORT and 2.7× the best OpenMP CREW SORT on 24 cores**, copies included.

## The memory clock

The library sorts' times spread far more than CREW SORT's. In the sweep, CUB's radix sort on all
flights had a median of 32.0 ms but a fastest run of 24.85 ms, and the merge sorts ranged from 49.7 to
62.7 ms (`kernel_min_ms` / `kernel_max_ms` in `libs.csv`). The reason is the GPU's memory clock. At default
settings the driver moves it between 12001 MHz (P0), 11001 MHz (P2) and 9001 MHz (P4) every few
hundred milliseconds, presumably because the GPU sits idle while the host checks each run's output.
A 25 ms sort runs entirely at one clock.

`bench/gpu_clock_trace.sh` repeats the main sorts with 15 runs each while `nvidia-smi` samples the clocks
every 200 ms (`results/gpu_libsort/clock_trace/`):

| sort (all flights) | the 15 runs, ms | median |
|---|---|---:|
| CUB radix sort | 4 at 24.83–24.87, 1 at 26.34, 10 at 31.83–32.05 | 31.99 |
| CUB merge sort | 11 at 49.67–50.36, 1 at 52.24, 3 at 62.24–62.26 | 49.75 |
| CREW SORT v0 (16384×256) | 107.9–115.1, no clear groups | 113.68 |
| CREW SORT `shared-net` (16384×256) | 82.96–85.57, no clear groups | 83.78 |

Of the 86 clock samples, 25 show the memory clock at 12001 MHz, 38 at 11001 MHz, 17 at 9001 MHz and 6
idle (810 or 405 MHz). nvidia-smi reports the "Reliability" clock-event reason in 70 samples and
"SW Power Cap" in the other 16. All runs passed their checks.

So the numbers fit:

- The radix sort's 24.10 ms floor at 341 GB/s, scaled to each memory clock, gives 24.10, 26.29 and
  32.13 ms at 12001, 11001 and 9001 MHz. Its three levels are 24.85, 26.34 and 32.0 ms. The radix sort is at
  the bandwidth floor for whichever clock it gets.
- The merge sort's levels differ by 1.25× (49.7 vs 62.2 ms). A 50 ms sort can also straddle a clock change.
- CREW SORT is much less sensitive: its runs spread over 3% (`shared-net`) and 7% (v0) with no clear
  levels, because it is not limited by bandwidth (its rounds run at ~60% of the copy floor).
- The medians depend on which level most runs land on. That is why `thrust` and `cub-radix` differ on
  random keys: one median landed on the fast level and the other on the slow one.

**Locking the clock is not a fix.** We reran the whole sweep with the memory clock locked at 12001 MHz
(`sudo nvidia-smi --lock-memory-clocks=12001,12001`; results in `results/gpu_libsort_locked_mem/`,
kept for this comparison only). The library sorts became stable (runs within 2%), but the GPU got
slower in other ways:

| at 60.4 M flights, kernels | default clocks (sweep median) | memory clock locked |
|---|---:|---:|
| CUB radix sort | 32.0 ms (fastest run 24.85) | 25.46 ms |
| CUB merge sort | 52.3 ms (fastest run 49.7) | 50.46 ms |
| CREW SORT `shared-net` | 83.07 ms | 96.20 ms |
| CREW SORT v0 | 111.1 ms | 147.9 ms |
| GPU copy bandwidth, 461 MiB arrays | 340 GB/s | 317 GB/s |

Locked, the radix sort is 2.5% slower than its fastest run at default clocks, and CREW SORT is 16–33%
slower than its default-clock medians. We don't know why. nvidia-smi reports the "Reliability" clock-event reason under the lock,
but it reports it at default clocks too (clock trace above), so it doesn't explain the difference. A table from the locked run would penalise exactly the method
being studied, and would not be comparable with M5–M7. So M8 reports the default-clock run, as the
machine behaves out of the box. The conclusions hold at every setting measured:

| `shared-net` kernels ÷ library kernels, 60.4 M flights | ÷ radix | ÷ merge |
|---|---:|---:|
| sweep medians (default clocks) | 2.59 | 1.59 |
| memory clock locked | 3.78 | 1.91 |

## How it was measured

- `bench/sweep_gpu_libsort.sh` (parts `libs`, `bandwidth`, `crew`; about 2 minutes). It first wakes the
  GPU and the PCIe link with a short bandwidth run (on a dry run the first copies were 8× slower
  than all later ones). The charger is checked before every call. The `bandwidth` part was added
  after the default-clock run and ran on its own the next day (2026-12-24, same settings, memory clock
  at 12001 MHz under load). The floors above use M5's probe, as M6 and M7 did; the two probes differ by 0.2%.
- Inputs: the first 1, 4, 10 and 25 M flights in file order and all 60,435,613, plus the first
  60,435,613 keys of `data/synthetic/random_a_100M.u64` (seed 11, the same file as M5–M7).
- GPU timing as in M6: `cudaEvent`s around the h2d copy, the sort and the d2h copy, keys in
  page-locked memory, `--reps 9` after at least 1 s of warm-up, loading never timed. The libraries' scratch
  memory is allocated outside the timed region: CUB's when the sorter is created, Thrust's by a
  caching allocator on the warm-up call. For the library rows, `kernel_ms` is the library call.
- CUDA 13.5 (CCCL/CUB 3.5.0), driver 620.85.02, `sm_120`, `nvcc -O3`. Laptop on AC, `balanced` platform
  profile, no other GPU process, load average 1.08 at the start. The GPU warmed from 50 °C to 64 °C.
  PCIe link 5.0 ×8 after the warm-up.
- The clock trace: `bench/gpu_clock_trace.sh` (15 runs per sort, `--no-csv`, after the clocks were reset to the
  driver defaults; idle at P8 / 405 MHz before it started).
- The final table: `.venv/bin/python bench/final_table.py`. The plot: `.venv/bin/python bench/plot.py gpu-libsort`.
