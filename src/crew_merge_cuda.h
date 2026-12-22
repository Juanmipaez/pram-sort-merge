/* CREW MERGE (Akl) on the GPU: every CUDA thread is one PRAM processor, so
 * p = blocks x threads per block. The spec is in CLAUDE.md ("Algorithm spec:
 * CREW MERGE"); src/crew_merge_omp.c is the same algorithm with OpenMP. */
#ifndef CREW_MERGE_CUDA_H
#define CREW_MERGE_CUDA_H

#include <stddef.h>
#include <stdint.h>

#include "crew_trace.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Largest p accepted (V alone takes 32 bytes per processor). */
#define CREW_CUDA_MAX_P (1 << 24)

/* Device buffers for merging r keys with s keys, and the CUDA events that
 * time each call. */
typedef struct CrewCuda CrewCuda;

/* Milliseconds per phase of one call, measured with cudaEvent. The kernels'
 * time is v_ms + merge_ms; total_ms runs from the start of the first copy to
 * the end of the last one. */
typedef struct {
    float h2d_ms;       /* copy A and B to the GPU */
    float v_ms;         /* kernel 1: pivots and V (0 with p = 1: V is empty) */
    float merge_ms;     /* kernel 2: Q(i) and each processor's merge */
    float d2h_ms;       /* copy C back */
    float total_ms;
} CrewCudaTimes;

CrewCuda *crew_cuda_create(size_t r, size_t s);
void crew_cuda_destroy(CrewCuda *g);

/* Copies the sorted a[0..r) and b[0..s) to the GPU, merges them there with
 * p = blocks * threads PRAM processors and copies the result to c[0..r+s).
 * For full copy speed, a, b and c should come from gpu_host_alloc.
 *
 * Requires all keys of A and B to be distinct (see docs/keys.md); the output
 * then equals SEQUENTIAL MERGE position by position, and V and Q equal those
 * of crew_merge_omp with the same p.
 *
 * times and trace may be NULL. If trace is not NULL it is filled in (see
 * crew_trace.h); release it with crew_trace_free. Exits on a CUDA error or if
 * p is outside 1..CREW_CUDA_MAX_P or threads outside 1..1024. */
void crew_cuda_merge(CrewCuda *g, const uint64_t *a, const uint64_t *b, uint64_t *c,
                     int blocks, int threads, CrewCudaTimes *times, CrewTrace *trace);

#ifdef __cplusplus
}
#endif

#endif
