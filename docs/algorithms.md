# The algorithms: the PRAM model, CREW MERGE and CREW SORT

This page describes the two algorithms the repository implements: CREW MERGE and CREW SORT, from
S. G. Akl's work on parallel algorithms, as taught in the course Computación Paralela (UNAL). It also
describes the machine model they are written for, and how long they take.

**Where the running times come from.** The bounds below are **derived here** from the spec the code
implements (CLAUDE.md, "Algorithm spec"), step by step, with the code in `src/crew_common.h` and
`src/crew_merge_omp.c` as the reference. They were not copied from Akl or the course notes, and they
have not been compared with the bounds stated there. The one step that is easy to get wrong, how many
keys one processor merges, was checked by brute force over every input up to 18 keys, and against the
segment lengths measured on the real flights data ([How the bounds were checked](#how-the-bounds-were-checked)).

Notation: lists are 1-based, as in the course notes. A has r keys, B has s keys, n = r + s, and p is the
number of processors. log means log₂.

## The PRAM model

A PRAM (parallel random-access machine) is p processors that share one memory. They run in lockstep:
in each step, every processor reads from the shared memory, computes, and writes back, and every
memory access costs one unit of time, wherever it is. The running time of an algorithm is its number
of steps. Its *cost* is p × time, which is compared with the time of the best sequential algorithm.
An algorithm is cost-optimal when the two are of the same order: then no work is wasted, only spread out.

The variants of the model differ in what happens when several processors use the same memory cell
in the same step:

- **EREW** (exclusive read, exclusive write): never allowed.
- **CREW** (concurrent read, exclusive write): many processors may read a cell at once, but only one may write it.
- **CRCW**: concurrent writes are allowed too, with some rule for which value wins.

Both algorithms here are CREW. Many processors binary-search the same lists at the same time, and
neighbouring processors read the same entry of V. Every cell is written by exactly one processor.

The model leaves out exactly what dominates on real hardware: memory bandwidth, caches, and the cost
of synchronising. [From the PRAM to the machine](#from-the-pram-to-the-machine) comes back to this.

## CREW MERGE

Input: A and B, both sorted, all keys distinct (the [64-bit keys](keys.md) make them distinct);
p processors. Output: C, the merge of A and B. Running example: the 10 + 10 Colombia charts with
p = 4, traced in full in [crew_merge_example.md](crew_merge_example.md) and animated in
[`viz/index.html`](../viz/index.html).

### The steps

1. **Pivots.** Each processor i = 1..p−1 picks one key of A and one of B at equal spacing:
   a′ᵢ = a[min(i·⌈r/p⌉, r)] and b′ᵢ = b[min(i·⌈s/p⌉, s)]. When i·⌈r/p⌉ > r, the position is clamped to the
   end of the list. *Example:* ⌈10/4⌉ = 3, so the pivots are a₃, a₆, a₉ and b₃, b₆, b₉.
2. **Merge the pivots into V.** V holds the 2p − 2 pivots in sorted order, as triples (key, k, list).
   Processor i finds the place of a′ᵢ by binary search among B's pivots: if j is the smallest index with
   a′ᵢ < b′ⱼ (or j = p if there is none), a′ᵢ goes to V[i + j − 1]. It places b′ᵢ the same way.
   *Example:* V = (a₃, a₆, a₉, b₃, b₆, b₉), with streams 56,938 < 60,024 < 73,072 < 74,394 < 84,698 < 135,121.
3. **Split the work.** Processor i starts at Q(i) = (x, y). Q(1) = (1, 1). For i ≥ 2, Q(i) is where
   V[2i−2] splits A and B. The pivot's own list starts at the pivot itself, and the other list starts at
   its first key above the pivot, found by binary search. *Example:* V[2] = a₆ splits B before b₁,
   so Q(2) = (6, 1); V[4] = b₃ splits A after a₉, so Q(3) = (10, 3); V[6] = b₉ comes after all of A,
   so Q(4) = (11, 9).
4. **Merge.** Processor i merges sequentially from a[x] and b[y], writing C from position x + y − 1, and
   stops before the first key ≥ V[2i]. The last processor runs to the end of both lists. *Example:*
   P1 writes C[1..5], P2 C[6..11], P3 C[12..18], P4 C[19..20]. P1 and P4 each take keys from one list only.

If r = 0 or s = 0 there are no pivots. The merge is then a copy, split into p equal chunks.

### Why it is correct

- **No slot of V is written twice.** a′ᵢ has i − 1 pivots of A below it (its own list), and j − 1 pivots
  of B below it (by the choice of j). So i + j − 1 is its rank among all 2p − 2 pivots. Keys are distinct
  across A and B, so two pivots of different lists never share a rank. Clamped pivots can repeat a key
  within one list, but they have different i and so still get different slots.
- **Each processor writes its keys at their final positions.** Q(i) = (x, y) means exactly x − 1 keys of A
  and y − 1 keys of B are below V[2i−2]. So the first key processor i writes has x + y − 2 keys below it
  in C, and its position is x + y − 1.
- **The segments cover C exactly once.** Processor i writes the keys z with V[2i−2] ≤ z < V[2i]
  (taking V[0] = −∞ and V[2p] = +∞). These intervals do not overlap and cover every key. Processor i
  stops where processor i + 1 starts, so the stop point is Q(i + 1).

The implementation checks the result on every run: C must equal SEQUENTIAL MERGE position by position.

### Running time

| step | what one processor does | time |
|---|---|---|
| 1. pivots | compute two positions, read two keys | O(1) |
| 2. V | two binary searches over p − 1 pivots | O(log p) |
| 3. Q(i) | one binary search over A or B | O(log n) |
| 4. merge | a sequential merge of its segment | O(L), L = its segment's length |

Steps 1–3 take O(log n), since p ≤ n can be assumed (more processors than keys leave some idle).
The total depends on the longest segment.

**How long a segment can be.** Let m_A = ⌈r/p⌉ and m_B = ⌈s/p⌉. The pivots cut A into p *blocks*:
block k is the keys from a′ₖ up to, but not including, a′ₖ₊₁ (with a′₀ = −∞, a′_p = +∞). Every block
has m_A keys, apart from one-key differences at the ends of the list: the first block has m_A − 1, the
last can have m_A + 1, and clamped pivots leave empty blocks. B is cut into blocks of m_B keys the same way.

Processor i's interval [V[2i−2], V[2i]) contains two entries of V, V[2i−2] and V[2i−1] (one for the first
and last processors). An interval that contains c pivots of a list meets at most c + 1 of its blocks,
and only c if the interval starts at one of those pivots. The interval starts at a pivot of one list,
so that list contributes c blocks and the other c′ + 1, with c + c′ = 2: **three blocks in all**. The first
processor also meets three, and the last two. Three blocks hold at most 2m_A + m_B or m_A + 2m_B keys,
depending on which list contributes two of them. So

> **L ≤ ⌈r/p⌉ + ⌈s/p⌉ + max(⌈r/p⌉, ⌈s/p⌉)**

The one-key differences at the ends of the lists cancel out. Only a list's last block can be one key long.
The first block an interval meets of the other list is cut short, because that block's own pivot lies below the
interval's start (or it is block 0, which has one key fewer anyway). And an interval that meets one list's
last block cannot meet the other's: some entry V[2i] still lies above the interval, and it must come from
the other list, so that list's blocks end before its last pivot. So one key long is always paid for by one
key short. The brute-force check below confirms the bound with no correction term.

For r = s, the bound is 3⌈r/p⌉: up to **1.5×** the even share n/p. The bound is reached: in the Colombia example with p = 3, P2 writes 9 keys where the share is 6.7
(the bound is 4 + 4 + 4 = 12). On the real flights, CREW SORT's merges reach the bound exactly
([How the bounds were checked](#how-the-bounds-were-checked)).

Together:

> **CREW MERGE: time O(n/p + log n), cost O(n + p log n).**

SEQUENTIAL MERGE takes Θ(n), so CREW MERGE is cost-optimal while p log n = O(n), that is, for p up to
about n / log n processors. Past that, the binary searches cost more than the merging they split up.
The uneven split costs at most a constant factor (1.5 for r = s), not an extra term.

### Where CREW is needed

The concurrent reads are the binary searches, where all processors read the pivots and the lists at once,
and V itself. Processor i reads V[2i] to find where it stops, and processor i + 1 reads the same V[2i]
to find where it starts. In `src/crew_common.h` each processor computes both its own Q(i) and Q(i + 1),
so one merge needs a single barrier, between building V and merging. The writes are exclusive: one slot
of V per pivot, and one segment of C per processor.

## CREW SORT

Input: n keys, all distinct; p processors. A worked run on 30 flights with p = 6:
[crew_sort_example.md](crew_sort_example.md).

1. **Local sort.** Processor t takes the t-th chunk of m = ⌈n/p⌉ keys and sorts it with QUICKSORT
   (median-of-three pivot, iterative). The last chunks are shorter, or empty, when p does not divide n.
2. **Merge rounds.** ⌈log p⌉ rounds follow. In round u, the sorted sequences made by 2^(u−1) processors
   are merged in pairs with CREW MERGE, and each merge is run by all the processors that made its two
   sequences: 2^u of them, or fewer at the end when p is not a power of two. A sequence without a partner
   is copied unchanged, one chunk per processor. There is a barrier between rounds (on the GPU, a kernel boundary).

### Running time

- **Local sort:** QUICKSORT on m keys, O(m log m) expected. The median-of-three pivot makes sorted and
  reversed chunks fast, but QUICKSORT's worst case is still O(m²), and this implementation has no fallback.
  So the bounds for CREW SORT are expected times.
- **One round:** a merge in round u has q processors and at most q·m keys. Each of its two sequences has at
  most m keys per processor of the merge, so steps 1–3 take O(log n) and, by the segment bound, the longest
  segment is O(m). When both halves are full (r = s = q·m/2), the bound is 3⌈m/2⌉, again at most 1.5× the even
  share. A lopsided last merge (r ≥ s) gives at most ⌈r/q⌉ + ⌈s/q⌉ + ⌈r/q⌉ ≤ 2m + 2. A copy takes m. So each round
  takes O(n/p + log n), whichever merge a processor is in.
- **All rounds:** ⌈log p⌉ · O(n/p + log n).

The local sort plus the rounds give (n/p)·log(n/p) + (n/p)·log p = (n/p)·log n, so

> **CREW SORT: expected time O((n/p) log n + log n · log p), cost O(n log n + p log n log p).**

A comparison sort needs Θ(n log n) sequential time, so CREW SORT is cost-optimal (in expectation) while
p log p = O(n). The second term is the price of the rounds' pivot and binary-search steps: log n per round.
On the machines here, it is the n/p term per round that matters (next section).

## From the PRAM to the machine

The implementations follow the spec step for step, so the step counts above hold. What a step costs
on real hardware does not follow from the model:

- **Fewer physical processors than p.** OpenMP runs processor i on thread i − 1, one per core at p ≤ 24.
  The GPU runs millions of processors as CUDA threads, more than it can keep resident at once. It runs
  them in turn, which multiplies the PRAM time by at most ⌈p / (threads resident at once)⌉.
- **Memory, not steps.** In the model a memory access costs one step. In practice, every CREW SORT round
  reads and writes all n keys, so a round costs about one pass over memory, however many processors share
  it. On 24 CPU threads each round takes 21–22 ms on 60.4 M flights, within 2–8% of the 20.7 ms floor
  set by the copy bandwidth ([omp_sort.md](omp_sort.md)). On the GPU, a round takes 4.6 ms at best, against
  a floor of 2.83 ms ([gpu_sort.md](gpu_sort.md)). The ⌈log p⌉ rounds are the cost to cut. That is why the
  GPU's `shared-net` variant does the first rounds inside each block in shared memory
  ([gpu_sort_v1.md](gpu_sort_v1.md)).
- **The best p.** In the model, more processors never make CREW MERGE slower than the log n term. On the
  CPU, merging stops getting faster at about 8 threads, once it reaches the memory bandwidth
  ([omp_scaling.md](omp_scaling.md)). On the GPU, the fastest CREW SORT launches had p of about n/15
  ([gpu_sort.md](gpu_sort.md)).
- **The uneven split is real.** On the flights, many equal delays (ordered by row index) cluster the
  pivots, and the busiest processor writes close to the 1.5× worst case in almost every round
  ([gpu_sort.md](gpu_sort.md)). In the PRAM, that is a constant factor; on a GPU, a round lasts as long as
  its slowest processor.

## How the bounds were checked

- **Segment bound, by brute force.** `tests/check_segment_bound.py` (standard library only, independent of
  the C code) implements the spec (pivots, V, Q, segments) and tries every interleaving of A and B for every
  r + s ≤ 18 and every p from 1 to n + 2: 2,244 combinations of (r, s, p), in under a minute
  (`python3 tests/check_segment_bound.py 18`; `make test` runs r + s ≤ 14 in about 2 s). The longest segment never exceeded ⌈r/p⌉ + ⌈s/p⌉ + max(⌈r/p⌉, ⌈s/p⌉),
  and for 321 of them some interleaving reaches it exactly.
- **Segment bound, on real data.** `results/gpu_sort/balance.csv` (from `bench/crew_balance.py`, M6) records
  the longest segment of every CREW SORT round on all 60.4 M flights and on 60.4 M random keys, for
  p = 4,096 to 4,194,304: 166 rounds. Every p there is a power of two, so each merge pairs two sequences of
  equal length (only the end of the array can cut one short), and the bound is 3⌈m/2⌉. No round exceeds it.
  On the flights, every p has a round within 10 keys of it, and three rounds reach it exactly (p = 1,048,576,
  rounds 2–4: 87 keys, where m = 58). Random keys stay far below it at p ≤ 65,536 (about 0.7 of it) and
  come within 1–8 keys only at p ≥ 1,048,576, where chunks are 58 keys or fewer.
- **The steps themselves.** `make test` checks the CUDA version's pivots, V and Q(i) against the OpenMP
  version's, and both outputs against SEQUENTIAL MERGE, for list sizes from 0 to 100,003 (every p from 1 to 33
  on the small sizes, including p > n). `tests/test_trace_json.py` recomputes them from the spec in Python.
