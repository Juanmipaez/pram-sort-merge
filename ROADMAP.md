# pram-sort-merge: roadmap

One milestone ≈ one to three commits, all made by Juanmi. Tick boxes as you go.
Each milestone ends with a summary of the changes and proposed commit message(s). Then stop.

---

## M0: Skeleton
- [x] Toolchain check (`nvcc --version`, OpenMP), `Makefile` with `ARCH ?= sm_120`, `.gitignore` (data/, build/, .venv/, reference/).
- [x] Folder layout from CLAUDE.md, a Python venv with `requirements.txt` (numpy, pandas, pyarrow, matplotlib).
- [x] README stub: one-line description, "work in progress", credits line for the course team.

## M1: Keys and data
- [x] `src/keys.h`: float/uint → order-preserving uint32, pack/unpack (value, index) ↔ uint64. Unit tests, including −0.0, negatives and extremes.
- [x] `docs/keys.md`: the transform and why it preserves order.
- [x] Flights: download the 10 yearly CSVs (curl or kagglehub), drop rows with an empty `ARR_DELAY`, keep year order →
      `data/flights/keys.u64` + `offsets.u64` (byte offset of each line in the concatenated CSV) + `meta.json`.
- [x] Spotify: download `charts.csv`, keep Top-200 rows (non-empty `streams`), split 2017–2019 → A and 2020–2021 → B in file order,
      using a real CSV reader (titles contain commas and quotes) → `data/spotify/{a,b}.u64` + offsets + meta.
      Check the counts: A = 11,336,051 and B = 8,985,853.
- [x] `scripts/gen_synthetic.py`: random / sorted / reversed / few-unique inputs of any size.
- [x] `src/show.c`: given keys, print the original records (top/bottom 10 flights, top 10 Spotify entries).

Note: about 15 GB of disk for the raw downloads. Raw CSVs can be deleted once the binaries exist.

## M2: Sequential baselines, written by hand
- [x] SEQUENTIAL MERGE, QUICKSORT (median-of-three, iterative with an explicit stack, insertion sort for small ranges),
      bottom-up MERGESORT. `qsort` kept only as an extra reference line.
      SEQUENTIAL MERGE has two variants: branchless (wins on random data) and branchy (wins on Spotify A+B).
- [x] Checkers (sorted + permutation hash, merge equality) and `make test`.

**Done when:** all of them pass on synthetic data and on the real data (flights 1 M–60 M, Spotify A+B).

## M3: CREW MERGE on CPU (OpenMP)
- [x] `crew_merge_omp.c` per the spec, `--threads p`, `--trace` for small inputs (pivots, V, each Q(i), the segment of C each thread writes).
- [x] Reproduce the course's 10 + 10 example: the first 10 Top-200 rows for Colombia on 2019-12-31 (A) and 2020-12-31 (B),
      with p = 3 and p = 4. Save the trace in `docs/`.
- [x] Exhaustive tests vs the sequential merge (all sizes and patterns in CLAUDE.md, p = 1..33).

## M4: How CREW MERGE scales on 24 cores
- [x] `bench/bandwidth.c`: OpenMP memory-bandwidth probe (copy/read) to get the machine's ceiling.
- [x] Sweep: n up to the full A + B (≈ 20.3 M) and synthetic up to ≥ 200 M; p = 1..24 (+ 32, 48 oversubscribed);
      `OMP_PROC_BIND=close` vs `spread`, P-cores only vs all cores.
- [x] Write-up notes: where the speedup flattens (P/E cores, memory bandwidth), and effective GB/s vs the ceiling.

**Done when:** one plot each for speedup vs threads and GB/s vs threads, plus a few paragraphs explaining them.
→ `bench/sweep_omp_scaling.sh`, `bench/plot.py omp-scaling`, `docs/omp_scaling.md` (also: OMP_WAIT_POLICY, input-size series).

## M5: CREW MERGE on the GPU
- [x] `crew_merge_cuda.cu`: p = blocks × threads; pivots + V kernel, then a Q(i) + sequential merge kernel.
- [x] Sweep launch configs; compare with the OpenMP version and the sequential merge (with and without transfers).

→ `bench/sweep_gpu_merge.sh`, `bench/plot.py gpu-merge`, `docs/gpu_merge.md` (kernels 3.1–3.4× the 24-core OpenMP merge,
but ~0.5× with PCIe transfers; two good p regions; V/Q overhead matters at large p).

## M6: CREW SORT on the GPU (v0, faithful)
- [x] Rewrite from scratch: per-thread QUICKSORT of its chunk, then ⌈log₂ p⌉ rounds of CREW MERGE, two kernels per round, ping-pong buffers.
      → `src/crew_sort_cuda.cu`, `build/cuda sort`, `tests/test_crew_sort_cuda.c`; chunks clamped to n instead of +inf padding.
- [x] `--trace` mode for n = 30 (block, thread, chunk, and what each one merges in each round).
      → `build/cuda sort ... --trace`, `src/crew_sort_trace.c`, `docs/crew_sort_example.md`.
- [x] Flights 1 → 60 M (all years). Per-round timing breakdown (local sort vs each merge round).

→ `bench/sweep_gpu_sort.sh`, `bench/plot.py gpu-sort`, `bench/crew_balance.py`, `docs/gpu_sort.md`
(60.4 M in 112.7 ms kernels / 147.0 ms with copies at p = 4M, 17.6× MERGESORT; rounds ≈ 90% of the time,
each ≥ 1.6× the copy floor; flights' ties give the busiest processor 1.5× n/p).

## M7: CREW SORT v1 and the CPU version
- [x] GPU v1: do the first rounds inside each block (shared memory + `__syncthreads()` instead of kernel launches);
      try a cheaper local sort for small chunks. Measure each change separately and keep what helps.
      - [x] Variants `net`, `block`, `shared`, `shared-net` in `src/crew_sort_cuda.cu` (`build/cuda sort --variant`), tested incl. traces.
      - [x] Sweep (`bench/sweep_gpu_sort_v1.sh` → `results/gpu_sort_v1/`), plots, write-up `docs/gpu_sort_v1.md`.
        Result: keep `shared-net` (83.0 ms kernels / 117.2 ms total at 60.4 M, 1.33× v0); `block` alone gains nothing.
- [x] `crew_sort_omp.c`: the same algorithm with OpenMP threads; scaling on 24 cores vs the hand-written quicksort/mergesort. → `docs/omp_sort.md`

## M8: Library baselines (honest comparison)
- [x] `baselines_gpu.cu` (small C++ wrapper): `thrust::sort` and `cub::DeviceRadixSort` on the same uint64 keys.
- [x] Final table: hand-written sequential, OpenMP CREW SORT, CUDA CREW SORT v0/v1, Thrust, CUB.
      Explain why radix sort wins (no comparisons, bandwidth-optimal passes) and what CREW SORT does well.
      → `build/cuda libsort`, `bench/sweep_gpu_libsort.sh` → `results/gpu_libsort/`, `bench/final_table.py`,
      `bench/plot.py gpu-libsort`, `docs/gpu_libsort.md`. At 60.4 M: radix 32.0 ms kernels / 66.4 total (38.8× MERGESORT),
      merge 52.3 / 86.1, CREW shared-net 83.1 / 117.4 (1.6× merge, 2.6× radix on kernels). CUB radix at 97% of its
      136 B/key copy floor at full memory clock. Memory clock toggles 12001/11001/9001 MHz at default settings (radix reps in levels);
      locking it slows CREW SORT, so default clocks are reported (`bench/gpu_clock_trace.sh`).

## M9: Benchmarks and plots
- [x] `bench/run_benchmarks.py` (resumable, appends to `results/*.csv`) and `bench/plot.py` → `docs/img/`:
      time vs n (log-log), speedups, thread scaling, GB/s vs ceiling, stacked per-round breakdown.
      → `run_benchmarks.py {status,run,plots}` drives the six sweeps (only missing parts; quiet-machine wait and
      charger check between sweeps; `--results DIR`); `plot.py summary` (`summary_{time,speedup}.png`, new) and
      `plot.py all`; `docs/results.md` (summary, final table, index of all 15 figures, caveats).
      Thread scaling / GB/s / per-round plots already existed from M4–M7. Fixed `plot.py gpu-sort` (broke on balance.csv).

## M10: Visualization (portfolio piece)
- [x] `--trace-json` output → `viz/index.html`: a static page that steps through a CREW MERGE
      (A and B, pivots, V, Q(i), each processor's segment of C in its own color). No framework, a single file.
      → `build/{omp,cuda} merge --trace-json`, `crew_trace_json` (src/crew_trace.c), `viz/build.py` (embeds 4 traces),
      `tests/test_trace_json.py` (in `make test`). Each merge step = one parallel step; hover shows source and song.
- [ ] Later: embed it in the project page on juanmi-site.

## M11: Polish and publish
- [x] `docs/algorithms.md`: the PRAM model, both algorithms with the worked example, and their running times as given in the course notes / Akl
      (check them against the source; don't write them from memory).
      → No source at hand, so the bounds are *derived* from the spec and labelled so (not compared with Akl/notes yet).
      Segment bound L ≤ ⌈r/p⌉+⌈s/p⌉+max(…) checked by `tests/check_segment_bound.py` (in `make test`) and against
      `results/gpu_sort/balance.csv`. If the notes turn up: compare and cite.
- [x] README: hero plot, results table, key findings, how to reproduce, hardware, credits, license (MIT).
      → commit 8473153 (hero = `summary_speedup.png`; CI badge added with the workflow).
- [x] GitHub Actions: build the CPU targets + `make test`. → `.github/workflows/ci.yml` runs `make cpu` + `make test-cpu`
      (new Makefile targets; no CUDA toolkit on the runners). README badge.
- [ ] Repo description and topics. Pin it. (Juanmi: `gh repo edit` / web UI.)

---

### Ideas parking lot (not planned)
- Non-temporal (streaming) stores in the per-processor merge: the copy probe suggests ~1.5× headroom
  over plain stores once bandwidth-bound (memcpy 71 vs copy 46 GB/s).
- Merge path / GPU merge-path partitioning compared with CREW MERGE's pivot partitioning.
- EREW / odd-even merge for comparison.
- Sorting the full Spotify dataset or the full flights dataset with all columns (key + payload).
