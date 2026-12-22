# CREW MERGE on the GPU (CUDA)

CREW MERGE ([spec](../CLAUDE.md), code in `src/crew_merge_cuda.cu`) with p CUDA threads as the
p PRAM processors, on an NVIDIA GeForce RTX 5070 Laptop GPU: Blackwell (compute capability 12.0),
36 SMs, 8 GB of device memory on a 128-bit bus, 32 MiB of L2, and a PCIe link that `nvidia-smi` reports
running at Gen5 x8.

**Short version.** On data that is already on the GPU, the kernels merge the Spotify A + B lists
in 1.90 ms and 200 M random keys in 22.97 ms. That is 8.6× and 12.1× faster than SEQUENTIAL MERGE
on one P-core, and 3.4× and 3.1× faster than the best OpenMP CREW MERGE on all 24 cores. Once the
copies over PCIe are counted, the GPU is about **half as fast as the 24 CPU cores**
(13.28 ms vs 6.46 ms, and 135.1 ms vs 70.35 ms). About 85% of the GPU's time goes into copying A and
B in and C back out. PCIe moves 28.6 GB/s in each direction, less than the 46 GB/s at which
the CPU copies its own memory. Even the fastest kernel reaches only about half of the GPU's copy
bandwidth, while the OpenMP merge reached all of the CPU's. The kernels are fastest at two very
different numbers of threads, and the CREW MERGE overhead (the pivots, V and the Q(i)) becomes a
real cost at the high one.

All numbers below come from `results/gpu_merge/*.csv` (2026-12-22, settings in `machine.txt`).
The CPU baselines are from `results/omp_scaling/` ([omp_scaling.md](omp_scaling.md)): for each input,
the fastest SEQUENTIAL MERGE variant on one P-core and the fastest OpenMP CREW MERGE over every
thread count and placement. Times are medians of 9 runs. GB/s counts every key read once and
written once (16 bytes per key) over the **kernel** time, which is how the bandwidth probes count
their bytes too. "Kernels" means kernel 1 (pivots + V) plus kernel 2 (Q(i) + merge). "With transfers"
adds copying A and B to the GPU and C back to the host.

![GPU CREW MERGE time vs p](img/gpu_merge_time.png)

## How the work maps onto the GPU

Processor i is the CUDA thread with global index i − 1. Two kernels, and the boundary between them
is the only barrier the algorithm needs:

- **Kernel 1 (pivots + V).** Processor i < p reads its pivots a′ᵢ and b′ᵢ and puts each one in V by a
  binary search over the other list's p − 1 pivots. That is O(log p) steps per processor and
  O(p log p) work in total.
- **Kernel 2 (Q(i) + merge).** Processor i computes Q(i) and Q(i + 1) from V (each is a binary search
  over A or B, so O(log n)) and then merges its segment sequentially, one key per loop iteration.

The sweep (`bench/sweep_gpu_merge.sh`) tries p = 2⁵ … 2²⁴ with 256 threads per block, block shapes
from 32 to 1024 threads per block at p = 2¹⁴, 2¹⁷ and 2²⁰, and the course's two launches
(8×32 and 32×128).

## The ceilings: device memory and PCIe

`build/cuda bandwidth` (`bench/bandwidth_gpu.cu`) runs read, write and copy kernels and a
device-to-device `cudaMemcpy`, and times page-locked host↔device copies, at the merge sizes:

| probe | 7 MiB arrays | 30 MiB | 155 MiB | 1525 MiB |
|---|---|---|---|---|
| read kernel | 977 GB/s | 1,326 GB/s | 359 GB/s | 369 GB/s |
| write kernel | 779 GB/s | 335 GB/s | 366 GB/s | 368 GB/s |
| copy kernel | 1,305 GB/s | 331 GB/s | 337 GB/s | 339 GB/s |
| cudaMemcpy D2D | 1,176 GB/s | 336 GB/s | 338 GB/s | 339 GB/s |
| host → device (pinned) | 27.9 GB/s | 28.5 GB/s | 28.6 GB/s | 28.7 GB/s |
| device → host (pinned) | 27.9 GB/s | 28.5 GB/s | 28.6 GB/s | 28.6 GB/s |

- **Device memory: about 340 GB/s for a copy.** That is 7.3× the CPU's copy ceiling (46.2 GB/s).
  A working set that fits in the 32 MiB L2 runs much faster: the copy of 7 MiB arrays (14 MiB in total),
  and the read of 30 MiB. The copy of 30 MiB arrays (60 MiB) doesn't fit and drops to the DRAM rate.
- **PCIe: 28.6 GB/s each way**, about 91% of a Gen5 x8 link's nominal 31.5 GB/s. That is only 1/12 of
  the device's memory bandwidth, and less than the CPU's own copy bandwidth.

The copy kernel is the right ceiling for the merge, which reads A and B once and writes C once.
The plots use the probe whose size is closest to each merge.

| input | SEQUENTIAL MERGE | OpenMP CREW MERGE, best | GPU kernels, best | GPU with transfers, best |
|---|---|---|---|---|
| Spotify A + B, 20.3 M | 16.25 ms | 6.46 ms (23 threads), 50.4 GB/s | **1.90 ms** (4096×256), 171 GB/s | 13.28 ms (4096×256) |
| random, 200 M | 277.7 ms | 70.35 ms (10 threads), 45.5 GB/s | **22.97 ms** (32×256), 139 GB/s | 135.1 ms (32×256) |

The OpenMP merge runs at its copy ceiling: 50.4 of 50.2 GB/s on Spotify, 45.5 of 46.2 on random keys.
The GPU kernels reach 51% (171 of 337 GB/s) and 41% (139 of 339 GB/s) of theirs.
Unlike the CPU, the GPU still has headroom in the kernel. The next sections explain where it goes.

![Where the time goes](img/gpu_merge_breakdown.png)

## Transfers decide the GPU vs CPU comparison

At the best launch, copying A and B in and C out takes 11.38 of the 13.28 ms on Spotify (86%) and
112.2 of the 135.1 ms on random keys (83%). The copies' times match the PCIe probe:
5.70 ms to copy 163 MB to the GPU, where the probe at that size needs 5.68 ms.

A floor follows from the probe alone. A merge of n keys has to move 8n bytes to the GPU and 8n
bytes back:

| input | copy in + copy out, one after the other | if both directions and the kernels overlapped perfectly | OpenMP CREW MERGE |
|---|---|---|---|
| Spotify A + B | 11.38 ms | ≥ 5.70 ms | 6.46 ms |
| random, 200 M | 112.2 ms | ≥ 56.3 ms | 70.35 ms |

As the code is now (copy, merge, copy back), the transfers alone take longer than the whole OpenMP merge.
A pipelined version, merging the segments of C whose ranges of A and B have already arrived while
earlier segments of C go back, could at best be 1.1–1.25× faster than the CPU. When the input and
the output live in host memory, a 24-core CPU with 46 GB/s of memory bandwidth is the better
machine for a single merge.

The GPU pays off when the data stays on the device between steps. That is the situation of
CREW SORT (M6): the keys cross PCIe once in each direction, and the local sorts and all
⌈log₂ p⌉ merge rounds run on the device.

## Kernel time vs p: two good regions

On data that is already on the GPU, the kernel time against p has three parts (left plot above):

**Up to p ≈ 4K: time ∝ 1/p.** Each doubling of p halves the time (Spotify: 319.6 ms at p = 32,
52.6 at 256, 12.1 at 1024, 3.66 at 4096). Kernel time × p / n stays between 0.4 and 0.75 µs per key per
thread: one thread merges a key about every half microsecond, against 0.8 ns (Spotify) to 1.4 ns
(random) for one CPU core. One GPU thread at this loop is several hundred times slower than one CPU
core, so the GPU needs thousands of threads to pull ahead. It passes SEQUENTIAL MERGE between
p = 512 and 1024 on Spotify (256 and 512 on random keys) and the 24-core OpenMP merge at p = 4096
(2048). In this regime the time depends on the number of threads, not on how they are spread over
the SMs: 8×32 (eight SMs, one warp each) is only 6–9% faster than 1×256 (one SM, eight warps).

**The first optimum, p = 8K–16K, and a dip after it.** With 256 threads per block:

| p | blocks of 256 | threads per SM | random 200 M, kernels | Spotify, kernels |
|---|---|---|---|---|
| 8,192 | 32 | 256 (on 32 of the 36 SMs) | **22.97 ms** | 2.58 ms |
| 16,384 | 64 | 256–512 | 24.66 ms | **2.53 ms** |
| 32,768 | 128 | 768–1,024 | 37.14 ms | 2.91 ms |
| 65,536 | 256 | 1,536 (the most an SM holds) | 42.61 ms | 3.00 ms |
| 131,072 | 512 | 1,536 | 45.33 ms | 2.85 ms |

The same bytes move at every p, but on random keys the time almost doubles from p = 8K (22.97 ms) to
p = 128K (45.33 ms). The time
follows the number of threads resident on each SM, which stops growing at 1,536 (p ≈ 55K). A likely
reason: each thread streams through its own segments of A, B and C, which lie n/p keys away from its
neighbours', so every thread reads its own cache lines. A 128-byte line holds 16 keys, and it is only
read once from DRAM if it stays in the SM's L1 until the thread has used all 16. With 256 threads per
SM, the lines being read take about 256 × 2 × 128 B = 64 KB, which fits in the L1 (the device
reports 100 KB of shared memory per SM, and L1 and shared memory share the same storage). With 1,536
threads per SM it is 384 KB, which doesn't fit, so lines get evicted before they are used up. The block-shape
runs agree. At p = 2¹⁷ on random keys, the two shapes that hold fewer threads per SM are the
fastest: 32 threads per block (at most 24 blocks per SM, so 768 threads) takes 36.4 ms, and 1024
threads per block (one block per SM) takes 38.0 ms, against 44.5–45.3 ms for 64 to 512.
Nsight Compute isn't installed on this machine, so this explanation is not confirmed with hardware
counters.

**The second region, p ≈ 1M and up: short segments.** With n/p down to tens of keys, neighbouring
threads' segments are adjacent, so the 32 threads of a warp work inside one stretch of memory and
share most of their cache lines. Kernel 2 gets faster again, and its fastest time of the whole sweep
is at p = 2²⁴ on random keys (17.0 ms, 12 keys per thread). But now kernel 1 costs more: O(p log p)
work, growing from 0.03–0.2 ms at small p to 6.05 ms at p = 2²⁴ (random) and 3.13 ms (Spotify).
On random keys the two regions tie (22.97 ms at p = 8K, 23.09 ms at p = 16M, a quarter of it in
kernel 1). On Spotify (n = 20.3 M) the second region wins: at p = 2²⁰ (19 keys per thread) kernel 2
takes 1.43 ms and kernel 1 0.47 ms. The best Spotify run spends a quarter of its kernel time on V.

This is where the PRAM model and the GPU disagree. On a PRAM the term O(log n) per processor is
cheap, and more processors are free. On the GPU the processors beyond 55K are not real: they queue
up for the same 36 SMs, and each one still pays for its binary searches.

**Block shape** matters up to 1.46× at a fixed p (random keys, p = 2²⁰: 27.8 ms with blocks of 32,
40.5 ms with blocks of 1024), with no single winner. 32 threads per block
was the fastest in 4 of the 6 (input, p) cases. At p = 2¹⁴ on Spotify, blocks of 1024 and 512
threads make only 16 and 32 blocks for 36 SMs, which leaves SMs idle (3.06 and 2.79 ms, against 2.35 ms
with blocks of 32).

**The course's launches.** 8×32 (p = 256) takes 49.5 ms on Spotify, 3× *slower* than SEQUENTIAL
MERGE on one P-core, and 359.7 ms on random keys (1.3× slower). That is the same pattern as the course's CREW
SORT on a T4, where 8×32 threads were slower than C's `qsort` (0.98×, course baseline). 32×128
(p = 4096) takes 3.64 ms on Spotify (1.9× the best) and 28.9 ms on random keys (1.26× the best).

![GPU CREW MERGE GB/s vs p, by input size](img/gpu_merge_gbps.png)

## Input size

| input | n | GPU kernels, best | GB/s | with transfers | SEQUENTIAL MERGE | OpenMP, best | kernels vs OpenMP | with transfers vs OpenMP |
|---|---|---|---|---|---|---|---|---|
| random | 1 M | 0.093 ms (32×256) | 171 | 0.677 ms | 1.386 ms | 0.079 ms | 0.85× | 0.12× |
| random | 4 M | 0.512 ms (32×256) | 125 | 2.770 ms | 5.735 ms | 0.551 ms | 1.08× | 0.20× |
| random | 20 M | 2.037 ms (4096×256) | 157 | 13.27 ms | 27.93 ms | 6.286 ms | 3.09× | 0.47× |
| random | 50 M | 5.163 ms (8192×256) | 155 | 33.13 ms | 69.54 ms | 17.21 ms | 3.33× | 0.52× |
| random | 200 M | 22.97 ms (32×256) | 139 | 135.1 ms | 277.7 ms | 70.35 ms | 3.06× | 0.52× |
| Spotify | 1 M | 0.087 ms (32×256) | 183 | 0.673 ms | 1.367 ms | 0.149 ms | 1.71× | 0.22× |
| Spotify | 4 M | 0.319 ms (1024×256) | 201 | 2.577 ms | 3.847 ms | 0.699 ms | 2.19× | 0.27× |
| Spotify | 20.3 M | 1.897 ms (4096×256) | 171 | 13.28 ms | 16.25 ms | 6.457 ms | 3.40× | 0.49× |

("vs OpenMP" is the OpenMP time divided by the GPU time: above 1× the GPU is faster.)

- **Small inputs favour the CPU's caches.** At 1 M random keys (16 MB moved), A, B and C fit in the
  CPU's 36 MB L3, and 24 threads with active waiting (0.079 ms) beat the GPU kernels (0.093 ms).
  The GPU's advantage grows with n until both sides are at their DRAM ceilings, from 20 M keys on:
  about 3.1–3.4×. That is the ratio of the copy ceilings (7.3×) times the share of its ceiling the
  GPU kernel reaches (41–51%).
- **The best p depends on n.** For small inputs, the first region (p = 8K) wins, because at large p
  kernel 1 dominates (at 1 M keys and p = 2²², kernel 1 alone takes 0.40 ms, four times the best whole
  merge). From 20 M random keys on, the second region (p = 2²⁰–2²²) wins, until the 200 M case,
  where the two tie.
- **No launch is best everywhere.** 32×256 is the fastest or near it for random keys of 1 M, 4 M
  and 200 M, but at 20 M it takes 2.33 ms against 2.04 for 4096×256. A merge that picks its own launch
  would choose p from n (about 8K threads for small n, n/20 for large n). CREW SORT will need this,
  because its merge rounds work on sequences of every size from n/p up to n.
- **With transfers, the GPU never beats 24 CPU cores at any size**, and against SEQUENTIAL MERGE it
  is about 2× on random keys and on 1 M Spotify keys, but only 1.5× at 4 M and 1.2× on the full Spotify
  A + B, where one CPU core is already fast (the branchy merge on long runs).

## What this says about the PRAM model

The PRAM gives every processor unit-time access to shared memory, and processors are free. The GPU
comes closer to that than the CPU: 340 GB/s and tens of thousands of hardware threads. CREW MERGE
maps onto it directly, with one kernel per synchronous step and no change to the algorithm. But two
costs the model ignores decide the result:

1. **Getting the data there.** PCIe is the narrowest link in the machine, and a single merge
   does too little work per byte (one comparison per key) to pay for the copies.
2. **Memory access patterns.** CREW MERGE gives each processor one contiguous segment, which suits a
   CPU core with its own caches and prefetchers. On a GPU, the 32 threads of a warp run in step, and
   the hardware is fast when they touch neighbouring addresses. Contiguous per-thread segments do the
   opposite. The two good regions are the two ways around that: few enough threads that their lines
   stay in L1, or so many threads that their segments become neighbours, paying for it with
   O(p log p) work in kernel 1.

Merge-path style GPU merges (in the ideas parking lot) solve the second problem: a block merges a
tile cooperatively through shared memory with coalesced loads. That is a different algorithm from
the one in the course notes. Part of it (keeping the first rounds inside a block) is planned for
CREW SORT v1 (M7).

## How it was measured

- `bench/sweep_gpu_merge.sh` on Spotify A + B and on two lists of 100 M random keys with distinct
  indices (`gen_synthetic.py random`, seeds 11 and 12). `--reps 9`, with at least 1 s of warm-up for
  each launch. Every run, the warm-up included, was checked against SEQUENTIAL MERGE position by
  position. All checks passed.
- A, B and C live in page-locked host memory (`cudaMallocHost`). Each phase is timed with
  `cudaEvent`s. Loading, sorting and the reference merge are never timed.
- CUDA 13.5, driver 620.85.02, built for `sm_120` with `nvcc -O3`. Kernel 2 uses 40 registers per
  thread and kernel 1 18, so neither limits an SM to fewer than 1,536 threads. Laptop on AC,
  `balanced` platform profile, load average 0.94 at the start and no other GPU process
  (`machine.txt`). The PCIe link width above was read with `nvidia-smi` after the sweep.
- **Noise.** The medians are stable, but single runs are not: the slowest of the 9 runs is sometimes
  twice the median (Spotify, 256×256: median 3.00 ms, max 7.46 ms). One point is noisy throughout: random keys at
  p = 2²³ (median 27.6 ms, min 19.6, max 32.2). Inputs of 1 M and 4 M keys run for under 1 ms, so their
  ranking between neighbouring launches is not reliable.
