/* What one CREW MERGE call did, shared by the OpenMP and CUDA versions (the
 * spec is in CLAUDE.md, "Algorithm spec: CREW MERGE"). Also included by CUDA
 * code, so it is plain C that C++ accepts too. */
#ifndef CREW_TRACE_H
#define CREW_TRACE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* One entry of V: a pivot, its index k in A' or B' (1-based), and its list. */
typedef struct {
    uint64_t value;
    int k;
    char origin;        /* 'A' or 'B' */
} CrewTriple;

/* In the 1-based notation of the course notes: every array is indexed from 1
 * and positions in A, B and C are 1-based. */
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
    int *thread;        /* [1..p]: the thread that ran processor i (OpenMP
                           thread number, or CUDA global thread index) */
    int block_dim;      /* CUDA: threads per block (thread[i] / block_dim is the
                           block); 0 for OpenMP */
} CrewTrace;

/* Prints the trace with the keys of A, B and C (C as written by the merge):
 * the pivots, V, each Q(i) and the segment of C each processor wrote, and for
 * every key of C the list position and processor it came from. */
void crew_trace_print(const CrewTrace *t, const uint64_t *a, const uint64_t *b,
                      const uint64_t *c);

/* Frees the arrays and zeroes *t. */
void crew_trace_free(CrewTrace *t);

#ifdef __cplusplus
}
#endif

#endif
