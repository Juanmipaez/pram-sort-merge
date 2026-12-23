/* CREW SORT (Akl) on the GPU: every CUDA thread is one PRAM processor, so
 * p = blocks x threads per block. The spec is in CLAUDE.md ("Algorithm spec:
 * CREW SORT"); each merge is the CREW MERGE of crew_common.h and
 * crew_merge_dev.cuh. */
#ifndef CREW_SORT_CUDA_H
#define CREW_SORT_CUDA_H

#include <stddef.h>
#include <stdint.h>

#include "crew_common.h"   /* crew_sort_rounds */
#include "crew_sort_trace.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Largest p accepted, and so at most 24 merge rounds. */
#define CREW_SORT_MAX_P (1 << 24)
#define CREW_SORT_MAX_ROUNDS 24

/* Device buffers for sorting n keys, and the CUDA events that time a call. */
typedef struct CrewSortCuda CrewSortCuda;

/* How the sort is run on the GPU (ROADMAP M7, "GPU v1"). Every variant runs
 * the same CREW SORT: the same chunks, the same merges, the same V and Q(i),
 * so the same output and trace. They differ in where the barriers are and
 * where the keys live.
 *
 *   V0          faithful (M6): one kernel for the local sort, then two
 *               kernels per round; every barrier is a kernel boundary.
 *   NET         V0, but a chunk of at most 32 keys is sorted with a sorting
 *               network in registers instead of QUICKSORT.
 *   BLOCK       one kernel sorts the chunks and runs the "in-block" rounds,
 *               those whose merges use processors of a single block (the
 *               rounds with 2w dividing the threads per block), with
 *               __syncthreads() as the barrier; keys stay in global memory,
 *               V is in shared memory. The other rounds run as in V0.
 *   SHARED      BLOCK, but the block's keys are copied to shared memory
 *               (coalesced), sorted and merged there, and copied back.
 *   SHARED_NET  SHARED with NET's local sort. */
typedef enum {
    CREW_SORT_V0,
    CREW_SORT_NET,
    CREW_SORT_BLOCK,
    CREW_SORT_SHARED,
    CREW_SORT_SHARED_NET,
    CREW_SORT_N_VARIANTS
} CrewSortVariant;

/* "v0", "net", "block", "shared", "shared-net". */
extern const char *const CREW_SORT_VARIANT_NAMES[CREW_SORT_N_VARIANTS];

/* Chunks of at most this many keys use the network in NET and SHARED_NET. */
#define CREW_SORT_NET_MAX 32

/* Milliseconds per phase of one call, measured with cudaEvent. kernel_ms runs
 * from the start of the local sort to the end of the last round; total_ms
 * from the start of the first copy to the end of the last one. */
typedef struct {
    float h2d_ms;
    float local_ms;                     /* each processor's local sort; BLOCK and
                                           SHARED: also the in-block rounds */
    int rounds;                         /* ceil(log2 p) */
    int block_rounds;                   /* the first block_rounds rounds ran
                                           inside local_ms (0 for V0, NET) */
    /* Per round, for rounds block_rounds.. (the earlier ones are -1): */
    float v_ms[CREW_SORT_MAX_ROUNDS];   /* kernel 1, pivots and V */
    float merge_ms[CREW_SORT_MAX_ROUNDS]; /* kernel 2, Q and merges */
    float kernel_ms;
    float d2h_ms;
    float total_ms;
} CrewSortCudaTimes;

CrewSortCuda *crew_sort_cuda_create(size_t n);
void crew_sort_cuda_destroy(CrewSortCuda *g);

/* The number of in-block rounds `variant` runs for p processors in blocks of
 * `threads`: for BLOCK and SHARED, the rounds u (from 0) whose merges of
 * 2^(u+1) processors fit in a block, that is, while 2^(u+1) divides threads;
 * 0 for V0 and NET. */
int crew_sort_cuda_block_rounds(CrewSortVariant variant, int p, int threads);

/* 1 if g can sort with this launch and variant; 0 if the block's keys don't
 * fit in shared memory (SHARED, SHARED_NET), with the reason in why[0..len). */
int crew_sort_cuda_supported(const CrewSortCuda *g, int blocks, int threads,
                             CrewSortVariant variant, char *why, size_t len);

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
 * `variant` says how (see CrewSortVariant); the result and the trace are the
 * same for all of them.
 *
 * Requires all keys to be distinct (see docs/keys.md); n is at most 2^32.
 * times and trace may be NULL. If trace is not NULL it is filled in (see
 * crew_sort_trace.h; release it with crew_sort_trace_free), and the copies
 * that takes after every kernel fall inside the timed phases. Exits on a CUDA
 * error, if p is outside 1..CREW_SORT_MAX_P or threads outside 1..1024, or
 * if crew_sort_cuda_supported says no. */
void crew_sort_cuda_sort(CrewSortCuda *g, const uint64_t *in, uint64_t *out,
                         int blocks, int threads, CrewSortVariant variant,
                         CrewSortCudaTimes *times, CrewSortTrace *trace);

#ifdef __cplusplus
}
#endif

#endif
