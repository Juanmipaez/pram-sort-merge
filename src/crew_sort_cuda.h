/* CREW SORT (Akl) on the GPU: every CUDA thread is one PRAM processor, so
 * p = blocks x threads per block. The spec is in CLAUDE.md ("Algorithm spec:
 * CREW SORT"); each merge is the CREW MERGE of crew_merge_dev.cuh. */
#ifndef CREW_SORT_CUDA_H
#define CREW_SORT_CUDA_H

#include <stddef.h>
#include <stdint.h>

#include "crew_sort_trace.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Largest p accepted, and so at most 24 merge rounds. */
#define CREW_SORT_MAX_P (1 << 24)
#define CREW_SORT_MAX_ROUNDS 24

/* Device buffers for sorting n keys, and the CUDA events that time a call. */
typedef struct CrewSortCuda CrewSortCuda;

/* Milliseconds per phase of one call, measured with cudaEvent. kernel_ms runs
 * from the start of the local sort to the end of the last round; total_ms
 * from the start of the first copy to the end of the last one. */
typedef struct {
    float h2d_ms;
    float local_ms;                     /* each processor's QUICKSORT */
    int rounds;                         /* ceil(log2 p) */
    float v_ms[CREW_SORT_MAX_ROUNDS];   /* per round: kernel 1, pivots and V */
    float merge_ms[CREW_SORT_MAX_ROUNDS]; /* per round: kernel 2, Q and merges */
    float kernel_ms;
    float d2h_ms;
    float total_ms;
} CrewSortCudaTimes;

/* ceil(log2 p) for p >= 1: the number of merge rounds. */
int crew_sort_rounds(int p);

CrewSortCuda *crew_sort_cuda_create(size_t n);
void crew_sort_cuda_destroy(CrewSortCuda *g);

/* Copies in[0..n) to the GPU, sorts it there with p = blocks * threads PRAM
 * processors and copies the result to out[0..n) (in and out may be the same).
 * For full copy speed, in and out should come from gpu_host_alloc.
 *
 * Processor t (0-based) first sorts keys [t m, (t+1) m) with QUICKSORT, where
 * m = ceil(n/p). Then, in round u = 1..ceil(log2 p), the sequences made by
 * groups of 2^(u-1) processors are merged in pairs with CREW MERGE, each merge
 * by all the processors that made its two sequences; a sequence left without a
 * partner is copied unchanged.
 *
 * Requires all keys to be distinct (see docs/keys.md); n is at most 2^32.
 * times and trace may be NULL. If trace is not NULL it is filled in (see
 * crew_sort_trace.h; release it with crew_sort_trace_free), and the copies
 * that takes after every kernel fall inside the timed phases. Exits on a CUDA
 * error or if p is outside 1..CREW_SORT_MAX_P or threads outside 1..1024. */
void crew_sort_cuda_sort(CrewSortCuda *g, const uint64_t *in, uint64_t *out,
                         int blocks, int threads, CrewSortCudaTimes *times,
                         CrewSortTrace *trace);

#ifdef __cplusplus
}
#endif

#endif
