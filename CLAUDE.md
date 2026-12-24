# pram-sort-merge: instructions for Claude Code

## What this project is
Classic PRAM algorithms from the parallel-algorithms literature (S. G. Akl's CREW MERGE and CREW SORT),
implemented on real hardware: **CUDA C on an RTX 5070 Laptop** and **C + OpenMP on a 24-core CPU**.
The project measures how far these textbook algorithms go on real machines,
compared with sequential code written by hand and with production library sorts.
Running examples on real data:
- **Flights:** sort ~60 M U.S. domestic flights (2009–2018) by arrival delay (Kaggle `yuanyuwendymu/airline-delay-and-cancellation-data-2009-2018`).
- **Spotify:** merge two sorted lists of Spotify Top-200 chart entries by daily streams: pre-pandemic 2017–2019 (11,336,051 rows)
  and 2020–2021 (8,985,853 rows) (Kaggle `dhruvildave/spotify-charts`).

It started as two course projects (Computación Paralela, UNAL, 2026-2) done with Rusbel Jaramillo and Juan Camilo Marín:
CREW SORT in CUDA on the flights data, and CREW MERGE in OpenMP on the Spotify data.
**This repo is Juanmi's independent rewrite and extension.** The course notebooks are in `reference/` (git-excluded, never committed).
Read them for the algorithm semantics and the expected outputs. **Do not copy their code**: write it again, in English.

The working plan is in `ROADMAP.md`. Work through it one milestone at a time.

## Hard rules
- **Never run `git commit`, `git push`, `git tag`, `git rebase`, `git reset`, `git merge` or anything that writes git history.**
  Juanmi makes every commit himself. Claude must not appear as an author or co-author.
  `git status`, `git diff` and `git log` are fine.
- When a milestone (or a sensible sub-step) is done: stop, summarize what changed, list the files,
  and **propose** a commit message (imperative, English, ≤ 72 chars). Then wait.
  Give it as one ready-to-paste block: a `git add <explicit paths>` line (never `-A` or `.`;
  only the files of that commit) followed by `git commit -m "<message>"`.
  CLAUDE.md and ROADMAP.md are in `.git/info/exclude`: never include them.
- Never commit data, the `reference/` folder, or the course statements. `data/` stays out of git.
- **Never invent numbers.** Every number in the README or docs must come from `results/` files produced on this machine,
  or be clearly labelled as a course baseline (below).
- **Benchmarks need a quiet machine.** Another project (knn-cuda) may be running GPU/CPU benchmarks.
  Before any timed run, check `nvidia-smi` and the load average. If something heavy is running, don't benchmark:
  build, test, or ask.
- Keep it simple: host code in C11, kernels in CUDA C. The only exception is a small C++ `.cu` wrapper,
  used only for the library baselines (Thrust/CUB) in M8. Python only for data preparation and plots.

## Hardware (Juanmi's laptop)
- GPU: NVIDIA GeForce RTX 5070 Laptop (Blackwell, `sm_120`; check VRAM with `nvidia-smi`, expected ~8 GB)
- CPU: Intel Core Ultra 9 275HX: 24 cores = 8 performance (P) + 16 efficient (E), no hyper-threading.
  Logical CPUs 0–7 are P-cores, 8–23 E-cores (`/sys/devices/cpu_core/cpus`, `cpu_atom/cpus`).
  Pin single-thread benchmarks to a P-core: `taskset -c 2 ...`.
- OS: CachyOS (Arch-based), CUDA from the `cuda` package (`/opt/cuda`). If nvcc rejects the system gcc, use `-ccbin`.
- Builds must also support `make ARCH=sm_75` (Colab T4).

## Keys (design decision)
Every element is a **64-bit unsigned key** = (order-preserving 32-bit transform of the value) << 32 | (32-bit original index).
- Value transform for float32 (flights `ARR_DELAY`): flip all bits if the sign bit is set, else flip only the sign bit.
  Streams (non-negative integers < 2³²) go in as they are.
- Ties on the value are broken by the original index, so **all keys are distinct**, which CREW MERGE assumes.
  Sorting by key = sorting by value with a stable tie-break.
- The original record is recovered from the low 32 bits (an index into an offsets file → the full CSV line).
- This replaces the course's `streams + row / 1e8` double trick and the (delay, position) struct.
  Document it in `docs/keys.md`, including why it is correct.

## Algorithm spec: CREW MERGE (the reference semantics; 1-based as in the course notes)
Input: sorted A (r elements) and B (s elements), all keys distinct; p processors.
1. **Pivots.** For i = 1..p−1: a′ᵢ = a[min(i·⌈r/p⌉, r)], b′ᵢ = b[min(i·⌈s/p⌉, s)].
2. **Merge the pivots into V** (2p−2 triples (value, k, origin)) by binary search:
   for a′ᵢ, find the smallest j with a′ᵢ < b′ⱼ and put it at V[i+j−1] (if there is none, V[i+p−1]); symmetric for b′ᵢ.
3. **Split the work.** Q(1) = (1, 1). For i ≥ 2, let v = V[2i−2]:
   - if v = (a′ₖ, k, A): Q(i) = (k·⌈r/p⌉, smallest j with b[j] > a′ₖ, or s+1);
   - if v = (b′ₖ, k, B): Q(i) = (smallest j with a[j] > b′ₖ, or r+1, k·⌈s/p⌉).
   Processor i merges sequentially from a[x], b[y], writing C from position x+y−1, and stops when the next elements of both A and B
   are ≥ V[2i] (the last processor runs until both lists are exhausted; sentinels = +∞).
The output must equal SEQUENTIAL MERGE **position by position**.
Code may be 0-based internally, but the trace output uses the 1-based notation above so it can be checked against the notes.

## Algorithm spec: CREW SORT
p processors. Each takes a contiguous chunk of ⌈n/p⌉ elements (pad the last chunk with +∞ keys that end up at the end)
and sorts it sequentially (QUICKSORT, median-of-three pivot, iterative). Then ⌈log₂ p⌉ merge rounds: sequences are merged in pairs
with CREW MERGE, and each merge uses **all the processors that produced its two sequences**. An odd sequence left over passes unchanged.
On the GPU, a kernel boundary is the barrier between rounds (ping-pong buffers).

## Correctness policy
- Sort: the output is non-decreasing **and** a permutation of the input (check with a count + order-independent hash,
  e.g. a sum of a 64-bit mix of each key).
- Merge: equal to the sequential merge, position by position.
- `make test` runs everything on synthetic inputs (sizes 0, 1, 2, primes, powers of two, r ≠ s, r = 0;
  p = 1..33 including p > n; patterns: random, sorted, reversed, many equal values).

## Benchmark methodology
- Data loading/parsing is never timed. Inputs are prepared once into binary files in `data/`.
- Warm-up run, then the median of ≥ 3 timed runs (`--reps`). GPU: `cudaEvent`, reporting h2d / kernels / d2h / total separately.
  CPU: `omp_get_wtime()`.
- For OpenMP scaling, record `OMP_PLACES` / `OMP_PROC_BIND` and which cores were used (P vs E).
- Every run appends one CSV row to `results/` (implementation, variant, dataset, n, p or launch config, times, check passed,
  GPU, CPU, date).
- For merges, also report the effective bandwidth (bytes read + written / time) next to a measured memory-bandwidth ceiling.

## Course baselines (Google Colab, for context only)
- CREW SORT, CUDA, Tesla T4, 32×128 threads: 25 M flights in 368.7 ms total GPU vs 4,149 ms for single-thread C `qsort`
  (11.25×). 1 M: 13.96 ms vs 117.4 ms (8.41×). With 8×32 threads it was slower than C (0.98×).
- CREW MERGE, OpenMP, 2 vCPUs: merge speedups of only about 0.4–1.5× vs SEQUENTIAL MERGE, noisy (the machine had 1 physical core).

## Layout (target)
```
src/        keys.h, io.c, seq_merge.c, seq_sort.c, crew_merge_omp.c, crew_sort_omp.c,
            crew_merge_cuda.cu, crew_sort_cuda.cu, baselines_gpu.cu (C++ wrapper, M8), cli entry points
scripts/    download_*.sh / prepare_*.py, gen_synthetic.py
bench/      run_benchmarks.py, plot.py, bandwidth.c
tests/      test runner + synthetic cases
results/    benchmark CSVs (small, committed)
docs/       keys.md, algorithms.md (PRAM model + both algorithms, worked example), img/
viz/        (M10) static page that animates a CREW MERGE trace
reference/  course notebooks: git-excluded, read-only
```

## Commands (keep this section up to date as they are created)
- `make` / `make ARCH=sm_75` / `make test` / `make clean`
  (objects and programs go in `build/`, GPU objects in `build/<ARCH>/`)
- `make cpu` / `make test-cpu`: everything that needs no CUDA toolkit (show, seq, omp, bandwidth; the CPU tests
  + the two Python checks). GitHub Actions (`.github/workflows/ci.yml`, ubuntu-24.04, gcc) runs exactly these
  on push to main / PRs; ≈ 30 s of tests on 4 cores.
- Data: `scripts/download_{flights,spotify}.sh`, then `.venv/bin/python scripts/prepare_{flights,spotify}.py`
- `.venv/bin/python scripts/gen_synthetic.py {random,sorted,reversed,few-unique} N`
- `build/show {flights,spotify} [--check]` (run from the repo root)
- `build/seq sort {quicksort,mergesort,qsort} FILE [--n N] [--reps R] [--csv PATH | --no-csv]`
  and `build/seq merge {branchless,branchy} A B [...]`: time + check, append a row to `results/cpu.csv`
- `build/omp merge {branchless,branchy} A B [--threads P|LIST] [--n N] [--reps R] [--csv PATH | --no-csv] [--trace] [--trace-json PATH]`:
  CREW MERGE (the variant is the per-processor sequential merge); checked against SEQUENTIAL MERGE on every run.
  `--threads 1-24,32,48` loads/sorts once and writes one row per p.
  `--trace` (≤ 1000 keys, single p) prints pivots, V, Q(i) and each processor's segment of C, untimed.
  `--trace-json PATH` (same limits; `-` = stdout, then the check line goes to stderr) writes the same trace as JSON
  for `viz/index.html` (format documented at `crew_trace_json` in `src/crew_trace.h`; `build/cuda merge` has it too).
- `build/omp sort {branchless,branchy} FILE [--threads P|LIST] [--n N] [--reps R] [--csv PATH | --no-csv] [--trace]`:
  CREW SORT on the CPU (one parallel region; per-processor QUICKSORT, then ceil(log2 p) rounds of CREW MERGE,
  a barrier between the pivot step and the merge step; the variant is the per-processor sequential merge).
  Checked every run (sorted + count + hash). One row per p in `results/cpu_sort.csv` (its own columns:
  chunk, rounds, local_sort_ms, v_ms, merge_ms, `round_ms` `;`-separated, + the cpu.csv machine/OpenMP columns).
  local_sort_ms includes waking the team. p ≤ 4096. `--trace` prints the same trace as `build/cuda sort --trace`.
- Index arithmetic shared by the OpenMP and CUDA code (pivots, V placement, Q(i), CREW SORT groups and chunks)
  is in `src/crew_common.h` (`__host__ __device__` under nvcc); `crew_merge_dev.cuh` keeps only the device merge.
  Trace building for both sorts is in `crew_sort_trace.c`; the sort-trace checker for both tests is `tests/check_sort_trace.h`.
- `build/bandwidth [--threads LIST] [--n N] [--reps R] [--csv PATH | --no-csv]`: OpenMP read/write/copy/memcpy
  bandwidth probe (default 1 GiB arrays) → `results/bandwidth.csv`, same columns as `cpu.csv`.
- The CSV `affinity` column is the union of the team's per-thread CPU masks (so it reflects OMP_PLACES/OMP_PROC_BIND and taskset).
- `bench/sweep_omp_scaling.sh [OUT [CONFIG...]]`: the M4 sweep (≈ 30 min for all; resumable, skips configs whose CSV exists;
  refuses on a busy machine unless `FORCE=1`) → `results/omp_scaling/{unbound,close,spread,pcores,ecores,close-active,bandwidth-sizes,seq}.csv`
  + `machine.txt`; then `.venv/bin/python bench/plot.py omp-scaling` → `docs/img/omp_merge_{speedup,gbps,sizes}.png`.
  Write-up: `docs/omp_scaling.md`. CSVs also record `OMP_WAIT_POLICY` (default policy costs ~1 ms team wake-up per call).
- `build/cuda merge A B [--launch BxT[,BxT...]] [--n N] [--reps R] [--csv PATH | --no-csv] [--trace]`:
  CREW MERGE on the GPU, p = blocks × threads (default 32x128); one row per launch in `results/gpu.csv`
  (h2d / V kernel / merge kernel / d2h / kernels / total medians, GB/s over kernel time). Checked every run.
  `--trace` prints the same trace as `build/omp` (with block/thread per processor).
- `build/cuda sort FILE [--launch BxT[,BxT...]] [--variant V[,V...]] [--n N] [--reps R] [--csv PATH | --no-csv]`: CREW SORT on the GPU
  (per-thread QUICKSORT, then ceil(log2 p) rounds of CREW MERGE, 2 kernels per round, ping-pong buffers);
  one row per launch in `results/gpu_sort.csv` (h2d / local sort / V / merges / d2h / kernels / total medians,
  plus `round_ms` = each round's median, `;`-separated). Checked every run (sorted + count + hash).
  Chunks are clamped to n instead of padded with +inf (equal pad keys would break CREW MERGE's distinct-keys assumption).
  `--trace` (≤ 1000 keys, single launch) prints each processor's block/thread/chunk and every merge of every round
  (pivots, V, Q(i), segments); values print as floats when the `meta.json` next to FILE says float32.
  Example + how to read it: `docs/crew_sort_example.md` (30 flights, 2x3).
  `--variant` (M7 GPU v1; same output and trace for all): `v0` (default, M6), `net` (bitonic network in registers
  for chunks ≤ 32 keys), `block` (one kernel: local sort + the in-block rounds, those with 2w | threads per block,
  `__syncthreads()` as barrier, keys in global memory), `shared` (same on the block's keys in shared memory;
  skipped with a message if 2·T·m keys don't fit), `shared-net`. Variant column `crew-sort` for v0, `crew-sort-<name>`
  otherwise; for block/shared, local_sort_ms includes the in-block rounds and their `round_ms` entries are empty.
  Kernels that use the network are separate (it costs 96 registers), so v0 keeps M6's kernels.
  The network kernels cap blocks at 640 threads; such launches are skipped with a message too.
- `bench/sweep_gpu_sort_v1.sh [OUT [PART...]]`: the M7 GPU v1 sweep (≈ 17 min; parts full, shapes, sizes, random;
  all five variants per launch, one `build/cuda` call per launch with a charger check before each; resumable,
  refuses on a busy machine or on battery unless `FORCE=1`) → `results/gpu_sort_v1/*.csv` + `machine.txt`;
  then `.venv/bin/python bench/plot.py gpu-sort-v1` → `docs/img/gpu_sort_v1_{time,phases}.png`.
  Seq baselines: `results/gpu_sort/seq.csv`. Write-up: `docs/gpu_sort_v1.md`.
- `build/cuda libsort FILE [--lib L[,L...]] [--n N] [--reps R] [--csv PATH | --no-csv]` (M8): library GPU sorts
  on the same keys, `src/baselines_gpu.{h,cu}` (the only C++): `thrust` (radix path), `thrust-merge` (custom comparator
  → merge sort), `cub-radix` (DoubleBuffer), `cub-merge`; default all four. Scratch is allocated outside the timed region
  (CUB at create; Thrust through a cached allocator after the warm-up). Rows go to `results/gpu_sort.csv` columns with
  variant = library name, blocks/threads/chunk/rounds 0, the library call in kernel_ms. Test: `test_baselines_gpu`.
- `bench/sweep_gpu_libsort.sh [OUT [PART...]]`: the M8 sweep (≈ 2 min; parts libs, bandwidth, crew; GPU/PCIe warm-up
  first, logs the memory clock under load; charger check before each call; refuses on a busy machine or on battery
  unless `FORCE=1`) → `results/gpu_libsort/{libs,crew,bandwidth}.csv` + `machine.txt`. `crew` reruns CREW SORT v0 +
  shared-net at M7's best launch per size. Then `.venv/bin/python bench/final_table.py [-o FILE]`: the final Markdown
  table (seq + best OpenMP from `results/omp_sort/`, GPU from `results/gpu_libsort/`), and
  `.venv/bin/python bench/plot.py gpu-libsort` → `docs/img/gpu_libsort.png`. Write-up: `docs/gpu_libsort.md`.
- **GPU memory clock:** at default driver settings it switches between 12001, 11001 and 9001 MHz between reps, so
  bandwidth-bound GPU sorts have levels (CUB radix 24.85 / 26.34 / 32.0 ms at 60.4 M, its copy floor at each clock).
  Locking it (`nvidia-smi -lmc`) makes them stable but slows CREW SORT 16–33% (cause unknown): M8 uses default
  clocks (locked run kept in `results/gpu_libsort_locked_mem/`). `bench/gpu_clock_trace.sh [OUT]` (≈ 30 s): per-rep times + nvidia-smi clock
  samples for the main sorts → `results/gpu_libsort/clock_trace/{runs.txt,clocks.csv}`.
- `build/cuda bandwidth [--n N] [--reps R] [--csv PATH | --no-csv]`: GPU read/write/copy kernels,
  D2D memcpy, pinned h2d/d2h (default 1 GiB arrays) → `results/gpu.csv`.
- GPU programs are linked by gcc with `-lcudart -lstdc++`; `build/arch.stamp` makes them relink when ARCH changes.
  `test_crew_merge_cuda` compares V and Q with the OpenMP trace (skips if there is no GPU);
  `test_crew_sort_cuda` compares the sort with `seq_quicksort` position by position, and checks the trace
  (chunks, groups, each merge's output, V and Q vs `crew_merge_omp`). Shared helper: `tests/compare_traces.h`.
- `bench/sweep_gpu_merge.sh [OUT [PART...]]`: the M5 sweep (≈ 10 min; parts bandwidth, spotify, random, sizes;
  resumable, refuses on a busy machine unless `FORCE=1`) → `results/gpu_merge/*.csv` + `machine.txt`;
  then `.venv/bin/python bench/plot.py gpu-merge` → `docs/img/gpu_merge_{time,gbps,breakdown}.png`
  (CPU baselines from `results/omp_scaling/`). Write-up: `docs/gpu_merge.md`.
- `bench/sweep_gpu_sort.sh [OUT [PART...]]`: the M6 sweep (≈ 15 min; parts seq, full, sizes, random, balance;
  resumable, refuses on a busy machine unless `FORCE=1`) → `results/gpu_sort/*.csv` + `machine.txt`;
  then `.venv/bin/python bench/plot.py gpu-sort` → `docs/img/gpu_sort_{time,rounds}.png`
  (copy ceiling from `results/gpu_merge/bandwidth.csv`). Write-up: `docs/gpu_sort.md`.
- `bench/sweep_omp_sort.sh [OUT [PART...]]`: the M7 CPU sweep (≈ 50 min for all; parts seq, unbound, close, spread,
  pcores, ecores, close-active, variants, sizes; resumable, refuses on a busy machine or on battery unless `FORCE=1`)
  → `results/omp_sort/*.csv` + `machine.txt`. Each thread count is its own run after a cool-down (package ≤ 60 °C),
  with a stall guard (rerun up to 3× if a rep or the median is > 1.5× too slow; logged to `stalls.log`).
  Then `.venv/bin/python bench/plot.py omp-sort` → `docs/img/omp_sort_{speedup,phases}.png`
  (copy ceiling from `results/omp_scaling/`). Write-up: `docs/omp_sort.md`.
- `.venv/bin/python bench/crew_balance.py FILE --p LIST [--n N] [-o CSV]`: from the spec, the longest
  segment each CREW SORT merge round gives a processor vs n/p (untimed, CPU only; matches `--trace`).
- `gen_synthetic.py ... --start S -o PATH`: original indices from S (give merge input B a start past A's last index).
- **M10 viz:** `viz/index.html` is a single static page (no framework, no build step) that replays a CREW MERGE
  trace step by step: pivots, V, Q(i), then each parallel merge step, then hover for each key's source/processor/song.
  `.venv/bin/python viz/build.py` regenerates the embedded examples (Colombia p = 3, p = 4, GPU 2x2, few-unique 18 + 14
  p = 5; song titles from `charts.csv` via the offsets) between the `traces:begin/end` markers; "Load trace…" or
  drag-and-drop opens any `--trace-json` file. `#trace=<id>&step=<n>` deep-links. `tests/test_trace_json.py`
  (stdlib only, part of `make test`) recomputes pivots/V/Q/segments/C from the spec and checks the JSON
  (`build/omp` on 58 cases × 7 p, `build/cuda` on 4).
- `docs/algorithms.md`: PRAM model, both algorithms, correctness and running times *derived from the spec* (not from Akl).
  `python3 tests/check_segment_bound.py [N]` (stdlib, in `make test` with N = 14; N = 18 ≈ 1 min) brute-forces the
  CREW MERGE segment bound over every interleaving.
- `.venv/bin/python scripts/prepare_example.py`: the course's 10 + 10 Colombia example → `data/example/`
  (trace in `docs/crew_merge_example.md`)
- `.venv/bin/python bench/run_benchmarks.py [status | run [SWEEP[:PART,...]...] [--dry-run] [--force] [--no-plots] | plots]
  [--results DIR]` (M9): the driver over the six sweeps above (omp-scaling, gpu-merge, gpu-sort, gpu-sort-v1, omp-sort,
  gpu-libsort, ≈ 2 h for all). Runs only parts whose `<results>/<folder>/<part>.csv` is missing (resumable), waits for
  load ≤ 2 and no GPU process before each sweep (`--wait-max`), refuses on battery; logs to `<results>/run_benchmarks.log`;
  then `plots` = every `bench/plot.py` plot (skips one whose CSVs are missing) + `final_table.py`.
- `.venv/bin/python bench/plot.py summary` → `docs/img/summary_{time,speedup}.png` (every method vs n, end to end;
  speedups over the fastest sequential); `plot.py all` draws every plot; `--results DIR` moves every default CSV folder.
  `load()` skips CSVs without a `check` column (untimed, e.g. `gpu_sort/balance.csv`). Write-up/index: `docs/results.md`.
- Python venv: `uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt`
