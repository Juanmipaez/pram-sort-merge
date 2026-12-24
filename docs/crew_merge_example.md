# CREW MERGE: the 10 + 10 example

The course's small example, reproduced with `build/omp`: A holds the first 10 Top-200 rows for
Colombia on 2019-12-31 and B the first 10 on 2020-12-31 (ranks 1–10, in file order), merged by
daily streams with p = 3 and p = 4 processors.

Reproduce from the repository root. `scripts/download_spotify.sh` must have fetched `charts.csv`:

```sh
.venv/bin/python scripts/prepare_example.py      # -> data/example/, prints the table below
build/omp merge branchless data/example/a.u64 data/example/b.u64 --threads 3 --trace
build/omp merge branchless data/example/a.u64 data/example/b.u64 --threads 4 --trace
```

To watch the same run step by step, open [`viz/index.html`](../viz/index.html) in a browser
(it embeds both traces, written with `--trace-json`).

## The 20 rows

A key is printed as `value#index`: the streams, and the row the key came from (A's rows are 0–9,
B's 10–19). The index only breaks ties (see [keys.md](keys.md)); there are none here.

| list | row | rank | streams | title | artist |
|---|--:|--:|--:|---|---|
| A (2019-12-31) | 0 | 1 | 111,718 | Tusa | KAROL G, Nicki Minaj |
| A (2019-12-31) | 1 | 2 | 73,072 | Fantasias | Rauw Alejandro, Farruko |
| A (2019-12-31) | 2 | 3 | 66,362 | RITMO (Bad Boys For Life) | Black Eyed Peas, J Balvin |
| A (2019-12-31) | 3 | 4 | 65,343 | Sigues Con El | Dímelo Flow, Arcangel, Sech |
| A (2019-12-31) | 4 | 5 | 60,024 | Dance Monkey | Tones And I |
| A (2019-12-31) | 5 | 6 | 59,224 | Blanco | J Balvin |
| A (2019-12-31) | 6 | 7 | 58,871 | LA CANCIÓN | J Balvin, Bad Bunny |
| A (2019-12-31) | 7 | 8 | 56,938 | China | Anuel AA, Daddy Yankee, KAROL G, J Balvin, Ozuna |
| A (2019-12-31) | 8 | 9 | 55,082 | Vete | Bad Bunny |
| A (2019-12-31) | 9 | 10 | 54,123 | Hola - Remix | Dalex, Lenny Tavárez, Chencho Corleone, Juhn, Dímelo Flow |
| B (2020-12-31) | 10 | 1 | 163,456 | DÁKITI | Bad Bunny, Jhay Cortez |
| B (2020-12-31) | 11 | 2 | 135,121 | BICHOTA | KAROL G |
| B (2020-12-31) | 12 | 3 | 106,234 | Hawái | Maluma |
| B (2020-12-31) | 13 | 4 | 99,083 | LA NOCHE DE ANOCHE | Bad Bunny, ROSALÍA |
| B (2020-12-31) | 14 | 5 | 84,698 | La Nota | Manuel Turizo, Rauw Alejandro, Myke Towers |
| B (2020-12-31) | 15 | 6 | 83,035 | Reloj | Rauw Alejandro, Anuel AA |
| B (2020-12-31) | 16 | 7 | 77,444 | Vida de Rico | Camilo |
| B (2020-12-31) | 17 | 8 | 74,394 | Una Locura | Ozuna, J Balvin, Chencho Corleone |
| B (2020-12-31) | 18 | 9 | 73,060 | Hecha Pa' Mi | Boza |
| B (2020-12-31) | 19 | 10 | 71,921 | La Curiosidad | Jay Wheeler, DJ Nelson, Myke Towers |

## How to read the traces

Positions in A, B and C are 1-based, as in the course notes. With Q(i) = (x, y) and Q(i+1) = (x′, y′),
processor i merges a[x..x′−1] with b[y..y′−1] and writes them to C from position x + y − 1. The thread column shows which OpenMP thread ran each
processor: with a full team, processor i always runs on thread i − 1. In the last C column, each key
is labelled with where it came from and which processor wrote it.

The pivots, V and every Q(i) match the course program's output for both p. The course printed
keys as `streams + row/10⁸` with rows numbered 1–20 instead of `value#index`.
When Q(i) has x = r + 1 (Q(4) = (11, 9) with p = 4), every key of A has already been taken by
earlier processors, so processor i writes only keys of B.

## p = 3

```
CREW MERGE trace: r = 10, s = 10, p = 3
Keys are printed as value#index (index: the record's row in its input, from 0).

A, sorted:
  a1   = 54123#9
  a2   = 55082#8
  a3   = 56938#7
  a4   = 58871#6
  a5   = 59224#5
  a6   = 60024#4
  a7   = 65343#3
  a8   = 66362#2
  a9   = 73072#1
  a10  = 111718#0
B, sorted:
  b1   = 71921#19
  b2   = 73060#18
  b3   = 74394#17
  b4   = 77444#16
  b5   = 83035#15
  b6   = 84698#14
  b7   = 99083#13
  b8   = 106234#12
  b9   = 135121#11
  b10  = 163456#10

Step 1: pivots, ceil(r/p) = 4, ceil(s/p) = 4
  P1  a'1 = a4 = 58871#6    b'1 = b4 = 77444#16
  P2  a'2 = a8 = 66362#2    b'2 = b8 = 106234#12

Step 2: V, the pivots A' and B' merged
  V[1] = (58871#6, 1, A)
  V[2] = (66362#2, 2, A)   <- end of P1, start of P2
  V[3] = (77444#16, 1, B)
  V[4] = (106234#12, 2, B)   <- end of P2, start of P3

Step 3: Q(i) and the segment of C each processor writes
  P1 (thread 0): Q(1) = (1, 1), merges while the next key is < V[2] = 66362#2
      writes C[1..7] from a1..a7 (none from B)
  P2 (thread 1): Q(2) = (8, 1), merges while the next key is < V[4] = 106234#12
      writes C[8..16] from a8..a9 and b1..b7
  P3 (thread 2): Q(3) = (10, 8), merges until A and B run out
      writes C[17..20] from a10 and b8..b10

C:
  c1   = 54123#9          (a1, P1)
  c2   = 55082#8          (a2, P1)
  c3   = 56938#7          (a3, P1)
  c4   = 58871#6          (a4, P1)
  c5   = 59224#5          (a5, P1)
  c6   = 60024#4          (a6, P1)
  c7   = 65343#3          (a7, P1)
  c8   = 66362#2          (a8, P2)
  c9   = 71921#19         (b1, P2)
  c10  = 73060#18         (b2, P2)
  c11  = 73072#1          (a9, P2)
  c12  = 74394#17         (b3, P2)
  c13  = 77444#16         (b4, P2)
  c14  = 83035#15         (b5, P2)
  c15  = 84698#14         (b6, P2)
  c16  = 99083#13         (b7, P2)
  c17  = 106234#12        (b8, P3)
  c18  = 111718#0         (a10, P3)
  c19  = 135121#11        (b9, P3)
  c20  = 163456#10        (b10, P3)

check: C equals SEQUENTIAL MERGE position by position (20 keys)
```

## p = 4

```
CREW MERGE trace: r = 10, s = 10, p = 4
Keys are printed as value#index (index: the record's row in its input, from 0).

A, sorted:
  a1   = 54123#9
  a2   = 55082#8
  a3   = 56938#7
  a4   = 58871#6
  a5   = 59224#5
  a6   = 60024#4
  a7   = 65343#3
  a8   = 66362#2
  a9   = 73072#1
  a10  = 111718#0
B, sorted:
  b1   = 71921#19
  b2   = 73060#18
  b3   = 74394#17
  b4   = 77444#16
  b5   = 83035#15
  b6   = 84698#14
  b7   = 99083#13
  b8   = 106234#12
  b9   = 135121#11
  b10  = 163456#10

Step 1: pivots, ceil(r/p) = 3, ceil(s/p) = 3
  P1  a'1 = a3 = 56938#7    b'1 = b3 = 74394#17
  P2  a'2 = a6 = 60024#4    b'2 = b6 = 84698#14
  P3  a'3 = a9 = 73072#1    b'3 = b9 = 135121#11

Step 2: V, the pivots A' and B' merged
  V[1] = (56938#7, 1, A)
  V[2] = (60024#4, 2, A)   <- end of P1, start of P2
  V[3] = (73072#1, 3, A)
  V[4] = (74394#17, 1, B)   <- end of P2, start of P3
  V[5] = (84698#14, 2, B)
  V[6] = (135121#11, 3, B)   <- end of P3, start of P4

Step 3: Q(i) and the segment of C each processor writes
  P1 (thread 0): Q(1) = (1, 1), merges while the next key is < V[2] = 60024#4
      writes C[1..5] from a1..a5 (none from B)
  P2 (thread 1): Q(2) = (6, 1), merges while the next key is < V[4] = 74394#17
      writes C[6..11] from a6..a9 and b1..b2
  P3 (thread 2): Q(3) = (10, 3), merges while the next key is < V[6] = 135121#11
      writes C[12..18] from a10 and b3..b8
  P4 (thread 3): Q(4) = (11, 9), merges until A and B run out
      writes C[19..20] from b9..b10 (none from A)

C:
  c1   = 54123#9          (a1, P1)
  c2   = 55082#8          (a2, P1)
  c3   = 56938#7          (a3, P1)
  c4   = 58871#6          (a4, P1)
  c5   = 59224#5          (a5, P1)
  c6   = 60024#4          (a6, P2)
  c7   = 65343#3          (a7, P2)
  c8   = 66362#2          (a8, P2)
  c9   = 71921#19         (b1, P2)
  c10  = 73060#18         (b2, P2)
  c11  = 73072#1          (a9, P2)
  c12  = 74394#17         (b3, P3)
  c13  = 77444#16         (b4, P3)
  c14  = 83035#15         (b5, P3)
  c15  = 84698#14         (b6, P3)
  c16  = 99083#13         (b7, P3)
  c17  = 106234#12        (b8, P3)
  c18  = 111718#0         (a10, P3)
  c19  = 135121#11        (b9, P4)
  c20  = 163456#10        (b10, P4)

check: C equals SEQUENTIAL MERGE position by position (20 keys)
```
