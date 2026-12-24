# pram-sort-merge

[![CI](https://github.com/Juanmipaez/pram-sort-merge/actions/workflows/ci.yml/badge.svg)](https://github.com/Juanmipaez/pram-sort-merge/actions/workflows/ci.yml)

Two textbook PRAM algorithms, S. G. Akl's **CREW MERGE** and **CREW SORT**, implemented on real hardware:
**CUDA C** on an RTX 5070 Laptop GPU and **C + OpenMP** on a 24-core CPU. They are measured against
hand-written sequential code and against the production GPU sorts in Thrust and CUB, on two real datasets:
60.4 M U.S. domestic flights sorted by arrival delay, and two sorted lists of Spotify Top-200 chart entries
(11.3 M + 9.0 M) merged by daily streams.

![Speedup over the fastest sequential method, for every sort and merge](docs/img/summary_speedup.png)

*End to end: the input starts in host memory and the output ends there, so GPU times include the PCIe
copies, except for the dotted "kernels only" lines. Times vs n: [summary_time.png](docs/img/summary_time.png).*

## Key findings

- **The GPU sorts all 60.4 M flights in 117.4 ms with CREW SORT, copies included**: 21.9× faster than
  MERGESORT on one P-core (2.57 s) and 2.7× faster than CREW SORT on all 24 CPU cores (315.7 ms).
  The kernels alone take 83.1 ms ([gpu_sort_v1.md](docs/gpu_sort_v1.md)).
- **CUB's radix sort is still 2.6× faster on the kernels** (32.0 ms). It runs at 97% of the GPU's copy-bandwidth
  floor for its 9 passes over the keys, and a comparison sort needs about 16 passes here. Against the
  library *merge* sorts, which compare keys as CREW SORT does, CREW SORT's kernels are within 1.6×
  ([gpu_libsort.md](docs/gpu_libsort.md)).
- **Shared memory was the GPU win, not fewer kernel launches.** The first 8 rounds cost the same with
  `__syncthreads()` in global memory as with one kernel launch per round (49.0 vs 48.6 ms, local sort included).
  With the keys in shared memory, the same work takes 20.7 ms. The cost of a round is the pass over memory.
- **A single merge is not worth sending to the GPU.** The kernels merge 200 M random keys 12.1× faster
  than SEQUENTIAL MERGE, but with the copies the GPU is half as fast as the 24 CPU cores (135.1 vs 70.35 ms):
  83% of its time is PCIe ([gpu_merge.md](docs/gpu_merge.md)).
- **On the CPU, both algorithms hit the memory wall.** OpenMP CREW MERGE stops scaling at about 8 threads:
  3.95× over SEQUENTIAL MERGE on 200 M random keys, 17.5× on 1 M where everything fits in the caches
  ([omp_scaling.md](docs/omp_scaling.md)). Each CREW SORT merge round runs within 2–8% of the copy-bandwidth
  floor, so past 16 threads an extra round costs about what the extra cores save ([omp_sort.md](docs/omp_sort.md)).
- **Real data behaves differently from random keys.** The flights' many tied delays make CREW MERGE split the
  work unevenly: the busiest processor gets up to 1.5× its share ([gpu_sort.md](docs/gpu_sort.md)). On Spotify,
  long runs from the same list make the branchy sequential merge nearly a copy, so every parallel speedup is lower
  than on random keys: 2.52× for OpenMP, 8.57× for the GPU kernels.

## Results

Sorting the flights by arrival delay, median times in ms. For the GPU: kernels, and in parentheses the
time including the host-to-device and device-to-host copies. The last column compares end-to-end times.

| method | 1 M | 4 M | 10 M | 25 M | 60.4 M | random 60.4 M | × MERGESORT (60.4 M) |
|---|---:|---:|---:|---:|---:|---:|---:|
| QUICKSORT, 1 P-core | 58.3 | 256.1 | 682.9 | 1,787.3 | 4,511.5 | 4,636.0 | 0.57× |
| MERGESORT, 1 P-core | 33.0 | 150.2 | 397.1 | 1,029.9 | 2,574.6 | 2,560.8 | 1.00× |
| C `qsort`, 1 P-core | 51.6 | 220.9 | 578.9 | 1,483.5 | 3,728.0 | 6,355.1 | 0.69× |
| OpenMP CREW SORT, fastest p | 2.76 (p=23) | 12.5 (p=24) | 44.3 (p=24) | 123.1 (p=24) | 315.7 (p=24) | 328.2 (p=24) | 8.15× |
| CUDA CREW SORT v0 | 1.20 (1.78) | 6.68 (8.93) | 17.6 (23.6) | 46.9 (61.1) | 111.1 (145.2) | 116.0 (150.0) | 17.7× |
| CUDA CREW SORT shared-net | 0.90 (1.48) | 4.29 (6.54) | 11.0 (16.7) | 35.5 (49.9) | 83.1 (117.4) | 85.5 (119.6) | 21.9× |
| Thrust `sort` (radix) | 0.20 (0.78) | 1.56 (3.81) | 4.05 (9.67) | 13.2 (27.3) | 32.3 (66.4) | 26.6 (60.6) | 38.8× |
| Thrust `sort` + comparator (merge) | 0.28 (0.86) | 2.97 (5.23) | 7.13 (12.7) | 19.2 (33.9) | 52.3 (86.5) | 50.1 (84.4) | 29.8× |
| CUB `DeviceRadixSort` | 0.20 (0.79) | 1.54 (3.80) | 4.27 (9.91) | 13.1 (27.2) | 32.0 (66.4) | 32.1 (66.1) | 38.8× |
| CUB `DeviceMergeSort` | 0.30 (0.88) | 2.39 (4.64) | 7.12 (12.7) | 20.1 (34.3) | 52.3 (86.1) | 50.4 (84.7) | 29.9× |

Merging two sorted lists, median times. The baseline is the faster SEQUENTIAL MERGE variant for each input
(branchless on random keys, branchy on Spotify).

| | random 200 M | Spotify A + B (20.3 M) |
|---|---:|---:|
| SEQUENTIAL MERGE, 1 P-core | 277.7 ms | 16.25 ms |
| OpenMP CREW MERGE, fastest p | 70.35 ms (3.95×, 10 threads) | 6.46 ms (2.52×, 23 threads) |
| CUDA CREW MERGE, kernels only | 22.97 ms (12.1×) | 1.90 ms (8.57×) |
| CUDA CREW MERGE, with copies | 135.1 ms (2.06×) | 13.28 ms (1.22×) |
| PCIe copies alone | 112.2 ms | 11.38 ms |

Every run checked its own output, and every check passed. A sort must be non-decreasing, with the same count
and order-independent hash as its input. A merge must equal SEQUENTIAL MERGE position by position.
GPU times are medians of 9 runs after a warm-up; CPU times are medians of 5–9; loading is never timed.
All the figures, the caveats and an index of the write-ups: **[docs/results.md](docs/results.md)**.

### Where it started (course baselines, context only)

This began as two course projects, run on Google Colab. Those numbers come from different hardware and
different code, so they are not a comparison, only a reminder of the starting point:

| | course project (Colab) | this repo |
|---|---:|---:|
| CREW SORT on the GPU, 25 M flights, total GPU time | 368.7 ms (Tesla T4, 32×128 threads) | 49.9 ms (RTX 5070 Laptop, shared-net) |
| C `qsort`, 25 M flights, one core | 4,149 ms | 1,483.5 ms |
| OpenMP CREW MERGE over SEQUENTIAL MERGE | 0.4–1.5× (2 vCPUs, noisy) | 2.52× on the full Spotify merge (23 threads) |

## The algorithms in one paragraph each

The full description, why they are correct, and their running times (derived from the spec): **[docs/algorithms.md](docs/algorithms.md)**.

**CREW MERGE** (p processors, sorted A and B, all keys distinct). Every processor picks one pivot from A and one
from B, at equal spacing. The 2p − 2 pivots are merged into a list V by binary search. From V, each processor finds
where its share of the output starts in A and in B, and then merges that share sequentially, writing straight to its
own segment of the output. No processor waits for another after the split.

**CREW SORT.** Each processor sorts a contiguous chunk with QUICKSORT. Then ⌈log₂ p⌉ rounds merge the sorted runs
in pairs with CREW MERGE, and each merge uses all the processors that produced its two runs. On the GPU, a kernel
boundary is the barrier between rounds; the `shared-net` variant sorts small chunks with a bitonic network and does
the rounds that fit in a block in shared memory.

Worked examples, with every pivot, V entry and segment: [the 10 + 10 Colombia merge](docs/crew_merge_example.md)
and [30 flights sorted on the GPU](docs/crew_sort_example.md). **[`viz/index.html`](viz/index.html)** replays a
recorded CREW MERGE step by step in the browser. Download it and open it locally (a single file, no server needed).

**Keys.** Every element is a 64-bit key: an order-preserving transform of the 32-bit value in the high half and
the original row index in the low half. Ties are broken by position, so all keys are distinct (as CREW MERGE
requires), the sort is stable, and each key leads back to its CSV row ([docs/keys.md](docs/keys.md)).

## Hardware and software

- Laptop: Intel Core Ultra 9 275HX (8 P-cores + 16 E-cores, no hyper-threading, 36 MB L3), 30 GiB RAM,
  NVIDIA GeForce RTX 5070 Laptop GPU (Blackwell, `sm_120`, 8 GB), on a PCIe gen 5 ×8 link.
- CachyOS (Linux), gcc 16.2 with OpenMP, CUDA 13.5 (Thrust and CUB from the toolkit), driver 620.85.
- Measured on AC power, on a quiet machine. Each sweep's exact settings (clocks, power profile, load, thread
  placement) are in its `results/*/machine.txt`.

## How to reproduce

Needs gcc with OpenMP, the CUDA toolkit, Python 3 with [uv](https://docs.astral.sh/uv/), `curl`, `unzip`
and about 25 GB of free disk. Kaggle serves both datasets without a login.

```sh
# Data: download and convert to binary key files in data/ (never timed)
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
./scripts/download_flights.sh && .venv/bin/python scripts/prepare_flights.py
./scripts/download_spotify.sh && .venv/bin/python scripts/prepare_spotify.py

# Build and test (synthetic inputs; GPU tests skip without a GPU)
make                 # make ARCH=sm_75 for a Colab T4
make test
# No CUDA toolkit: make cpu && make test-cpu (what CI runs)
build/show flights --check && build/show spotify --check

# Benchmarks: every sweep, about 2 hours, then every plot and the final table.
# Resumable; waits for a quiet machine and refuses on battery.
.venv/bin/python bench/run_benchmarks.py status --results my_results
.venv/bin/python bench/run_benchmarks.py run --results my_results --out my_results/img
```

One run of a single program, for example CREW MERGE on 24 threads with its check:

```sh
build/omp merge branchless data/spotify/a.u64 data/spotify/b.u64 --threads 24 --no-csv
```

Each program's options are listed in its usage message (`build/omp`, `build/cuda`, `build/seq` with no arguments).

## Layout

```
src/      keys, I/O, sequential sort and merge, CREW MERGE and CREW SORT (OpenMP and CUDA),
          Thrust/CUB baselines (the only C++), command-line programs
tests/    make test: synthetic inputs, every algorithm against its sequential reference
scripts/  dataset download and preparation, synthetic data
bench/    sweep scripts, the driver (run_benchmarks.py), bandwidth probes, plots, final table
results/  every benchmark CSV, with the machine settings of each sweep
docs/     write-ups per milestone, worked examples, figures
viz/      the CREW MERGE step-through page
```

## Credits

This project grew out of two course projects for Computación Paralela (Universidad Nacional de Colombia, 2026-2)
by Rusbel Danilo Jaramillo, Juan Camilo Marín and Juan Miguel Páez Tatis: CREW SORT in CUDA on the flights data,
and CREW MERGE in OpenMP on the Spotify data. This repository is an independent rewrite and extension by
Juan Miguel Páez Tatis. The algorithms are from S. G. Akl's work on parallel algorithms.

I built it with Claude Code as a coding assistant: I wrote the plan and specification ([CLAUDE.md](CLAUDE.md),
[ROADMAP.md](ROADMAP.md)), set the correctness and benchmarking rules, and reviewed, tested and committed every change.

Data: [Airline delay and cancellation data, 2009–2018](https://www.kaggle.com/datasets/yuanyuwendymu/airline-delay-and-cancellation-data-2009-2018)
and [Spotify Charts](https://www.kaggle.com/datasets/dhruvildave/spotify-charts), both from Kaggle.

## License

MIT, see [LICENSE](LICENSE).
