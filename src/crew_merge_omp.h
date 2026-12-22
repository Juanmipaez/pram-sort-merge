/* CREW MERGE (Akl) with OpenMP threads as the PRAM processors.
 * The spec is in CLAUDE.md ("Algorithm spec: CREW MERGE"). */
#ifndef CREW_MERGE_OMP_H
#define CREW_MERGE_OMP_H

#include <stddef.h>
#include <stdint.h>

#include "seq_merge.h"

/* One entry of V: a pivot, its index k in A' or B' (1-based), and its list. */
typedef struct {
    uint64_t value;
    int k;
    char origin;        /* 'A' or 'B' */
} CrewTriple;

/* What one call did, in the 1-based notation of the course notes: every array
 * is indexed from 1 and positions in A, B and C are 1-based. */
typedef struct {
    int p;
    size_t r, s;
    size_t ca, cb;      /* ceil(r/p), ceil(s/p) */
    int copy;           /* 1 if A or B was empty: C is a copy of the other, and
                           only `thread` below is filled */
    size_t *pa, *pb;    /* [1..p-1]: positions of the pivots a'_i, b'_i in A, B */
    CrewTriple *v;      /* [1..2p-2]: V */
    size_t *qx, *qy;    /* [1..p+1]: Q(i) = (qx[i], qy[i]); processor i writes
                           a[qx[i]..qx[i+1]) and b[qy[i]..qy[i+1]) into C from
                           qx[i] + qy[i] - 1. Q(p+1) = (r+1, s+1) ends the list. */
    int *thread;        /* [1..p]: OpenMP thread that ran processor i */
} CrewTrace;

/* Merges the sorted a[0..r) and b[0..s) into c[0..r+s) with p >= 1 PRAM
 * processors, run as an OpenMP team of p threads (if the runtime grants fewer,
 * the result is still correct). Each processor merges its segment with
 * `merge` (seq_merge or seq_merge_branchy).
 *
 * Requires all keys of A and B to be distinct (see docs/keys.md); the output
 * then equals SEQUENTIAL MERGE position by position. c must not overlap a or b.
 *
 * If trace is not NULL it is filled in; release it with crew_trace_free. */
void crew_merge_omp(const uint64_t *a, size_t r, const uint64_t *b, size_t s,
                    uint64_t *c, int p, SeqMergeFn *merge, CrewTrace *trace);

void crew_trace_free(CrewTrace *trace);

#endif
