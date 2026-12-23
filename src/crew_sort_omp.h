/* CREW SORT (Akl) with OpenMP threads as the PRAM processors. The spec is in
 * CLAUDE.md ("Algorithm spec: CREW SORT"); each merge is a CREW MERGE, done
 * with the same per-processor steps as the GPU version (crew_common.h). */
#ifndef CREW_SORT_OMP_H
#define CREW_SORT_OMP_H

#include <stddef.h>
#include <stdint.h>

#include "crew_common.h"   /* crew_sort_rounds */
#include "crew_sort_trace.h"
#include "seq_merge.h"

/* Largest p accepted, and so at most 12 merge rounds. */
#define CREW_SORT_OMP_MAX_P 4096
#define CREW_SORT_OMP_MAX_ROUNDS 12

/* Milliseconds per phase of one call (omp_get_wtime). local_ms runs from just
 * before the parallel region starts (so it includes waking the team) to the
 * end of the local sorts; each round's two steps run from barrier to barrier.
 * total_ms runs from before the region to after it. */
typedef struct {
    double local_ms;                            /* each processor's QUICKSORT */
    int rounds;                                 /* ceil(log2 p) */
    double v_ms[CREW_SORT_OMP_MAX_ROUNDS];      /* per round: pivots and V */
    double merge_ms[CREW_SORT_OMP_MAX_ROUNDS];  /* per round: Q and the merges */
    double total_ms;
} CrewSortOmpTimes;

/* Sorts a[0..n) with p PRAM processors, run as an OpenMP team of p threads
 * (if the runtime grants fewer, the result is still correct), using tmp[0..n)
 * as the other ping-pong buffer. Returns the buffer that holds the result: a
 * if the number of rounds is even, tmp if it is odd. The other one is left
 * with the input of the last round.
 *
 * Processor t (0-based) first sorts keys [t m, (t+1) m) with QUICKSORT, where
 * m = ceil(n/p), clamped to n. Then, in round u = 1..ceil(log2 p), the
 * sequences made by groups of 2^(u-1) processors are merged in pairs with CREW
 * MERGE, each merge by all the processors that made its two sequences, each of
 * them merging its segment with `merge` (seq_merge or seq_merge_branchy); a
 * sequence left without a partner is copied unchanged.
 *
 * Requires all keys to be distinct (see docs/keys.md). times and trace may be
 * NULL; a trace (see crew_sort_trace.h, release it with crew_sort_trace_free)
 * adds copies inside the timed phases. Exits if p is outside
 * 1..CREW_SORT_OMP_MAX_P. */
uint64_t *crew_sort_omp(uint64_t *a, uint64_t *tmp, size_t n, int p, SeqMergeFn *merge,
                        CrewSortOmpTimes *times, CrewSortTrace *trace);

#endif
