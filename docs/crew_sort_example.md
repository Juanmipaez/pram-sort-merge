# CREW SORT: a traced run on 30 flights

`build/cuda sort --trace` runs CREW SORT once on the GPU, untimed, and prints everything it did.
Below is the run on the first 30 flights (2009-01-01, in file order) with 2 blocks × 3 threads,
so p = 6. The course program's n = 30 test used the same launch.

Reproduce from the repository root (after `scripts/download_flights.sh` and
`.venv/bin/python scripts/prepare_flights.py`):

```sh
build/cuda sort data/flights/keys.u64 --n 30 --launch 2x3 --trace
```

## How to read it

- A key is printed as `value#index`: the arrival delay in minutes (`ARR_DELAY`), and the flight's
  row in `data/flights/keys.u64`, counted from 0. Equal delays are ordered by the row
  (see [keys.md](keys.md)): `-12#3`, `-12#9` and `-12#20` come out in that order.
- Processor Pt is the CUDA thread with global index t − 1. It owns keys (t − 1)·m + 1 to t·m,
  where m = ⌈n/p⌉ = 5. If p does not divide n, the last chunks are shorter or empty.
  They are not padded with +∞ keys: the pad keys would all be equal, and CREW MERGE assumes
  distinct keys.
- **Step 1:** each processor sorts its own chunk with QUICKSORT.
- **Rounds:** in round u, the sequences made by 2^(u−1) processors are merged in pairs.
  Each merge is a CREW MERGE run by all the processors that made its two sequences.
  A sequence without a partner passes on unchanged. With p = 6 there are ⌈log₂ 6⌉ = 3 rounds:
  in round 2, P5..P6 have no partner, and round 3 merges a sequence of 20 keys with one of 10.
- Inside a merge, the notation is that of [crew_merge_example.md](crew_merge_example.md) and the
  course notes. Positions a_i, b_j and c_k are 1-based within that merge, and the merge's
  processors are numbered 1..np. The header line gives where A, B and the merged output C sit in
  the whole array. Q(i) = (x, y) means processor i merges from a_x and b_y and writes C from
  position x + y − 1, until both next keys are ≥ V[2i].
- Each kernel boundary is the barrier between steps: one kernel for Step 1, then two per round
  (pivots and V, then Q and the merges), reading one buffer and writing the other.

`make test` checks traces like this one for every small size and launch. In each merge,
the pivots, V and every Q(i) must equal those of the OpenMP CREW MERGE (`crew_merge_omp`) on the
same two sequences, and the merge's output must equal SEQUENTIAL MERGE.

## The trace

```
NVIDIA GeForce RTX 5070 Laptop GPU (runtime 13.5, driver 13.5, cc 12.0, built for sm_120)
CREW SORT trace: n = 30, p = 6 (2 blocks x 3 threads), 3 merge rounds
Keys are printed as value#index (index: the record's row in the input, from 0);
the value is the float32 the key encodes (see docs/keys.md).
Positions are 1-based. Processor Pt is CUDA thread t-1 (global index).

Step 1: each processor sorts its chunk with QUICKSORT (chunks of m = ceil(30/6) = 5)
  P1 (block 0, thread 0), keys 1..5
      before: 4#0    -8#1   -9#2   -12#3  -38#4
      after:  -38#4  -12#3  -9#2   -8#1   4#0
  P2 (block 0, thread 1), keys 6..10
      before: -19#5  -17#6  -8#7   -15#8  -12#9
      after:  -19#5  -17#6  -15#8  -12#9  -8#7
  P3 (block 0, thread 2), keys 11..15
      before: -21#10 -17#11 -24#12 -34#13 -22#14
      after:  -34#13 -24#12 -22#14 -21#10 -17#11
  P4 (block 1, thread 0), keys 16..20
      before: 27#15  -34#16 7#17   -21#18 -26#19
      after:  -34#16 -26#19 -21#18 7#17   27#15
  P5 (block 1, thread 1), keys 21..25
      before: -12#20 -13#21 -14#22 -14#23 1#24
      after:  -14#22 -14#23 -13#21 -12#20 1#24
  P6 (block 1, thread 2), keys 26..30
      before: 6#25   -11#26 -11#27 -31#28 -2#29
      after:  -31#28 -11#26 -11#27 -2#29  6#25

Round 1: the sequences of 1 processor (up to 5 keys) are merged in pairs
  P1..P2 merge A = keys 1..5 (from P1) with B = keys 6..10 (from P2)
      into keys 1..10: r = 5, s = 5, 2 processors
      A: -38#4  -12#3  -9#2   -8#1   4#0
      B: -19#5  -17#6  -15#8  -12#9  -8#7
      pivots, ceil(r/2) = 3 and ceil(s/2) = 3 apart:
        a'1 = a3 = -9#2   b'1 = b3 = -15#8
      V: (-15#8, 1, B), (-9#2, 1, A)
      1 = P1 (block 0, thread 0): Q(1) = (1, 1), writes c1..c6 from a1..a2 and b1..b4
      2 = P2 (block 0, thread 1): Q(2) = (3, 5), writes c7..c10 from a3..a5 and b5
      C: -38#4  -19#5  -17#6  -15#8  -12#3  -12#9  -9#2   -8#1   -8#7   4#0
  P3..P4 merge A = keys 11..15 (from P3) with B = keys 16..20 (from P4)
      into keys 11..20: r = 5, s = 5, 2 processors
      A: -34#13 -24#12 -22#14 -21#10 -17#11
      B: -34#16 -26#19 -21#18 7#17   27#15
      pivots, ceil(r/2) = 3 and ceil(s/2) = 3 apart:
        a'1 = a3 = -22#14   b'1 = b3 = -21#18
      V: (-22#14, 1, A), (-21#18, 1, B)
      1 = P3 (block 0, thread 2): Q(1) = (1, 1), writes c1..c6 from a1..a4 and b1..b2
      2 = P4 (block 1, thread 0): Q(2) = (5, 3), writes c7..c10 from a5 and b3..b5
      C: -34#13 -34#16 -26#19 -24#12 -22#14 -21#10 -21#18 -17#11 7#17   27#15
  P5..P6 merge A = keys 21..25 (from P5) with B = keys 26..30 (from P6)
      into keys 21..30: r = 5, s = 5, 2 processors
      A: -14#22 -14#23 -13#21 -12#20 1#24
      B: -31#28 -11#26 -11#27 -2#29  6#25
      pivots, ceil(r/2) = 3 and ceil(s/2) = 3 apart:
        a'1 = a3 = -13#21   b'1 = b3 = -11#27
      V: (-13#21, 1, A), (-11#27, 1, B)
      1 = P5 (block 1, thread 1): Q(1) = (1, 1), writes c1..c6 from a1..a4 and b1..b2
      2 = P6 (block 1, thread 2): Q(2) = (5, 3), writes c7..c10 from a5 and b3..b5
      C: -31#28 -14#22 -14#23 -13#21 -12#20 -11#26 -11#27 -2#29  1#24   6#25

Round 2: the sequences of 2 processors (up to 10 keys) are merged in pairs
  P1..P4 merge A = keys 1..10 (from P1..P2) with B = keys 11..20 (from P3..P4)
      into keys 1..20: r = 10, s = 10, 4 processors
      A: -38#4  -19#5  -17#6  -15#8  -12#3  -12#9  -9#2   -8#1   -8#7   4#0
      B: -34#13 -34#16 -26#19 -24#12 -22#14 -21#10 -21#18 -17#11 7#17   27#15
      pivots, ceil(r/4) = 3 and ceil(s/4) = 3 apart:
        a'1 = a3 = -17#6   b'1 = b3 = -26#19
        a'2 = a6 = -12#9   b'2 = b6 = -21#10
        a'3 = a9 = -8#7    b'3 = b9 = 7#17
      V: (-26#19, 1, B), (-21#10, 2, B), (-17#6, 1, A), (-12#9, 2, A), (-8#7, 3, A), (7#17, 3, B)
      1 = P1 (block 0, thread 0): Q(1) = (1, 1), writes c1..c6 from a1 and b1..b5
      2 = P2 (block 0, thread 1): Q(2) = (2, 6), writes c7..c13 from a2..a5 and b6..b8
      3 = P3 (block 0, thread 2): Q(3) = (6, 9), writes c14..c18 from a6..a10
      4 = P4 (block 1, thread 0): Q(4) = (11, 9), writes c19..c20 from b9..b10
      C: -38#4  -34#13 -34#16 -26#19 -24#12 -22#14 -21#10 -21#18 -19#5  -17#6  -17#11 -15#8  -12#3
         -12#9  -9#2   -8#1   -8#7   4#0    7#17   27#15
  P5..P6: no partner, keys 21..30 passed on unchanged (each processor copies its own chunk)

Round 3: the sequences of 4 processors (up to 20 keys) are merged in pairs
  P1..P6 merge A = keys 1..20 (from P1..P4) with B = keys 21..30 (from P5..P6)
      into keys 1..30: r = 20, s = 10, 6 processors
      A: -38#4  -34#13 -34#16 -26#19 -24#12 -22#14 -21#10 -21#18 -19#5  -17#6  -17#11 -15#8  -12#3
         -12#9  -9#2   -8#1   -8#7   4#0    7#17   27#15
      B: -31#28 -14#22 -14#23 -13#21 -12#20 -11#26 -11#27 -2#29  1#24   6#25
      pivots, ceil(r/6) = 4 and ceil(s/6) = 2 apart:
        a'1 = a4 = -26#19   b'1 = b2 = -14#22
        a'2 = a8 = -21#18   b'2 = b4 = -13#21
        a'3 = a12 = -15#8   b'3 = b6 = -11#26
        a'4 = a16 = -8#1    b'4 = b8 = -2#29
        a'5 = a20 = 27#15   b'5 = b10 = 6#25
      V: (-26#19, 1, A), (-21#18, 2, A), (-15#8, 3, A), (-14#22, 1, B), (-13#21, 2, B)
         (-11#26, 3, B), (-8#1, 4, A), (-2#29, 4, B), (6#25, 5, B), (27#15, 5, A)
      1 = P1 (block 0, thread 0): Q(1) = (1, 1), writes c1..c8 from a1..a7 and b1
      2 = P2 (block 0, thread 1): Q(2) = (8, 2), writes c9..c13 from a8..a12
      3 = P3 (block 0, thread 2): Q(3) = (13, 2), writes c14..c19 from a13..a14 and b2..b5
      4 = P4 (block 1, thread 0): Q(4) = (15, 6), writes c20..c24 from a15..a17 and b6..b7
      5 = P5 (block 1, thread 1): Q(5) = (18, 8), writes c25..c29 from a18..a19 and b8..b10
      6 = P6 (block 1, thread 2): Q(6) = (20, 11), writes c30 from a20
      C: -38#4  -34#13 -34#16 -31#28 -26#19 -24#12 -22#14 -21#10 -21#18 -19#5  -17#6  -17#11 -15#8
         -14#22 -14#23 -13#21 -12#3  -12#9  -12#20 -11#26 -11#27 -9#2   -8#1   -8#7   -2#29  1#24
         4#0    6#25   7#17   27#15

Sorted:
  -38#4  -34#13 -34#16 -31#28 -26#19 -24#12 -22#14 -21#10 -21#18 -19#5  -17#6  -17#11 -15#8  -14#22
  -14#23 -13#21 -12#3  -12#9  -12#20 -11#26 -11#27 -9#2   -8#1   -8#7   -2#29  1#24   4#0    6#25
  7#17   27#15

check: sorted, same count and hash as the input
```
