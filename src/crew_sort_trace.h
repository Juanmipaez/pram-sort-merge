/* What one CREW SORT call did (the spec is in CLAUDE.md, "Algorithm spec: CREW
 * SORT"): each processor's chunk, and every merge of every round, each with
 * its CREW MERGE trace. Also included by CUDA code, so it is plain C that C++
 * accepts too. */
#ifndef CREW_SORT_TRACE_H
#define CREW_SORT_TRACE_H

#include <stddef.h>
#include <stdint.h>

#include "crew_trace.h"

#ifdef __cplusplus
extern "C" {
#endif

/* In a round, processors [first, end) (0-based: processor t is CUDA thread t)
 * merge the sequence made by [first, mid) with the one made by [mid, end).
 * Key positions are 0-based offsets into the round's input and output. */
typedef struct {
    int first, mid, end;
    size_t lo, split, hi;   /* A = keys [lo, split), B = [split, hi); the pair
                               goes to keys [lo, hi) of the output */
    int leftover;           /* 1: no partner (mid = end = p), A is copied
                               unchanged by its own processors */
    CrewTrace merge;        /* if not leftover: the CREW MERGE of A and B by
                               end - first processors, numbered from 1 there
                               (merge.thread[i] = first + i - 1) */
} CrewSortGroup;

typedef struct {
    int w;                  /* sequences of w processors are merged in pairs */
    int n_groups;
    CrewSortGroup *group;
    uint64_t *out;          /* [0..n): the keys after this round */
} CrewSortRound;

typedef struct {
    int p, block_dim;       /* block_dim: CUDA threads per block */
    size_t n, m;            /* m = ceil(n/p): keys per processor (the last
                               chunks are shorter or empty, never padded) */
    uint64_t *input;        /* [0..n) */
    uint64_t *local;        /* [0..n): after each processor sorted its chunk */
    int rounds;             /* ceil(log2 p) */
    CrewSortRound *round;
} CrewSortTrace;

/* Prints the trace in the 1-based notation of the course notes. If
 * float_values, a key's value is printed as the float32 it encodes (see
 * keys.h), else as an unsigned integer. */
void crew_sort_trace_print(const CrewSortTrace *t, int float_values);

/* Frees the arrays and zeroes *t. */
void crew_sort_trace_free(CrewSortTrace *t);

#ifdef __cplusplus
}
#endif

#endif
