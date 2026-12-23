/* CREW MERGE on the GPU, following the spec in CLAUDE.md step by step.
 *
 * Processor i (1-based) is the CUDA thread with global index i - 1. Two
 * kernels, and the boundary between them is the only barrier: kernel 1 places
 * the pivots in V (steps 1 and 2), kernel 2 computes each Q(i) and merges
 * (step 3). What each processor does is in crew_common.h (shared with the
 * OpenMP code) and crew_merge_dev.cuh (shared with crew_sort_cuda.cu).
 */
#include "crew_merge_cuda.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "crew_merge_dev.cuh"
#include "gpu.h"

struct CrewCuda {
    size_t r, s;
    uint64_t *a, *b, *c;        /* device */
    CrewTriple *v;              /* device, V[1..2p-2] */
    size_t *qx, *qy;            /* device, Q[1..p+1] (written only for a trace) */
    int p_cap;                  /* the largest p v, qx and qy have room for */
    cudaEvent_t ev[5];
};

static void *xmalloc(size_t size)
{
    void *p = malloc(size ? size : 1);
    if (!p) {
        perror("malloc");
        exit(EXIT_FAILURE);
    }
    return p;
}

/* Steps 1 and 2: processor i < p places its pivots in V. */
__global__ static void pivots_kernel(const uint64_t *a, size_t r, const uint64_t *b, size_t s,
                                     int p, CrewTriple *v)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x) + 1;
    if (i <= p - 1)
        crew_place_pivots(a, r, b, s, p, i, v);
}

/* Step 3 (or, with A or B empty, the copy). Writes Q(i) to qx, qy if they are
 * not NULL (for the trace). */
__global__ static void merge_kernel(const uint64_t *__restrict__ a, size_t r,
                                    const uint64_t *__restrict__ b, size_t s,
                                    uint64_t *__restrict__ c, int p, const CrewTriple *v,
                                    size_t *qx, size_t *qy)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x) + 1;
    if (i <= p)
        crew_merge_segment(a, r, b, s, c, p, i, v, qx, qy);
}

CrewCuda *crew_cuda_create(size_t r, size_t s)
{
    CrewCuda *g = (CrewCuda *)xmalloc(sizeof *g);
    memset(g, 0, sizeof *g);
    g->r = r;
    g->s = s;
    GPU_CHECK(cudaMalloc((void **)&g->a, (r ? r : 1) * sizeof *g->a));
    GPU_CHECK(cudaMalloc((void **)&g->b, (s ? s : 1) * sizeof *g->b));
    GPU_CHECK(cudaMalloc((void **)&g->c, (r + s ? r + s : 1) * sizeof *g->c));
    for (int k = 0; k < 5; k++)
        GPU_CHECK(cudaEventCreate(&g->ev[k]));
    return g;
}

void crew_cuda_destroy(CrewCuda *g)
{
    GPU_CHECK(cudaFree(g->a));
    GPU_CHECK(cudaFree(g->b));
    GPU_CHECK(cudaFree(g->c));
    GPU_CHECK(cudaFree(g->v));
    GPU_CHECK(cudaFree(g->qx));
    GPU_CHECK(cudaFree(g->qy));
    for (int k = 0; k < 5; k++)
        GPU_CHECK(cudaEventDestroy(g->ev[k]));
    free(g);
}

void crew_cuda_merge(CrewCuda *g, const uint64_t *a, const uint64_t *b, uint64_t *c,
                     int blocks, int threads, CrewCudaTimes *times, CrewTrace *trace)
{
    const size_t r = g->r, s = g->s, n = r + s;
    if (blocks < 1 || threads < 1 || threads > 1024
        || (long long)blocks * threads > CREW_CUDA_MAX_P) {
        fprintf(stderr, "crew_cuda_merge: bad launch %d x %d (p at most %d)\n", blocks, threads,
                CREW_CUDA_MAX_P);
        exit(EXIT_FAILURE);
    }
    const int p = blocks * threads;
    const int copy = r == 0 || s == 0;
    const size_t ca = crew_chunk(r, p), cb = crew_chunk(s, p);

    /* Untimed setup: room for V and Q. */
    if (p > g->p_cap) {
        GPU_CHECK(cudaFree(g->v));
        GPU_CHECK(cudaFree(g->qx));
        GPU_CHECK(cudaFree(g->qy));
        GPU_CHECK(cudaMalloc((void **)&g->v, (size_t)(2 * p - 1) * sizeof *g->v));
        GPU_CHECK(cudaMalloc((void **)&g->qx, (size_t)(p + 2) * sizeof *g->qx));
        GPU_CHECK(cudaMalloc((void **)&g->qy, (size_t)(p + 2) * sizeof *g->qy));
        g->p_cap = p;
    }
    size_t *qx = trace ? g->qx : NULL, *qy = trace ? g->qy : NULL;

    GPU_CHECK(cudaEventRecord(g->ev[0]));
    GPU_CHECK(cudaMemcpy(g->a, a, r * sizeof *a, cudaMemcpyHostToDevice));
    GPU_CHECK(cudaMemcpy(g->b, b, s * sizeof *b, cudaMemcpyHostToDevice));
    GPU_CHECK(cudaEventRecord(g->ev[1]));
    if (!copy && p > 1)
        pivots_kernel<<<blocks, threads>>>(g->a, r, g->b, s, p, g->v);
    GPU_CHECK(cudaGetLastError());
    GPU_CHECK(cudaEventRecord(g->ev[2]));
    merge_kernel<<<blocks, threads>>>(g->a, r, g->b, s, g->c, p, g->v, qx, qy);
    GPU_CHECK(cudaGetLastError());
    GPU_CHECK(cudaEventRecord(g->ev[3]));
    GPU_CHECK(cudaMemcpy(c, g->c, n * sizeof *c, cudaMemcpyDeviceToHost));
    GPU_CHECK(cudaEventRecord(g->ev[4]));
    GPU_CHECK(cudaEventSynchronize(g->ev[4]));

    if (times) {
        GPU_CHECK(cudaEventElapsedTime(&times->h2d_ms, g->ev[0], g->ev[1]));
        GPU_CHECK(cudaEventElapsedTime(&times->v_ms, g->ev[1], g->ev[2]));
        GPU_CHECK(cudaEventElapsedTime(&times->merge_ms, g->ev[2], g->ev[3]));
        GPU_CHECK(cudaEventElapsedTime(&times->d2h_ms, g->ev[3], g->ev[4]));
        GPU_CHECK(cudaEventElapsedTime(&times->total_ms, g->ev[0], g->ev[4]));
    }

    if (!trace)
        return;
    int *thread = (int *)xmalloc((size_t)(p + 1) * sizeof *thread);
    for (int i = 1; i <= p; i++)
        thread[i] = i - 1;      /* processor i is global thread i - 1 */
    memset(trace, 0, sizeof *trace);
    trace->p = p;
    trace->r = r;
    trace->s = s;
    trace->copy = copy;
    trace->thread = thread;
    trace->block_dim = threads;
    if (copy)
        return;

    trace->ca = ca;
    trace->cb = cb;
    trace->pa = (size_t *)xmalloc((size_t)p * sizeof *trace->pa);
    trace->pb = (size_t *)xmalloc((size_t)p * sizeof *trace->pb);
    for (int i = 1; i <= p - 1; i++) {
        trace->pa[i] = crew_pivot_pos(i, ca, r);
        trace->pb[i] = crew_pivot_pos(i, cb, s);
    }
    trace->v = (CrewTriple *)xmalloc((size_t)(2 * p - 1) * sizeof *trace->v);
    GPU_CHECK(cudaMemcpy(trace->v + 1, g->v + 1, (size_t)(2 * p - 2) * sizeof *trace->v,
                         cudaMemcpyDeviceToHost));
    trace->qx = (size_t *)xmalloc((size_t)(p + 2) * sizeof *trace->qx);
    trace->qy = (size_t *)xmalloc((size_t)(p + 2) * sizeof *trace->qy);
    GPU_CHECK(cudaMemcpy(trace->qx + 1, qx + 1, (size_t)p * sizeof *qx, cudaMemcpyDeviceToHost));
    GPU_CHECK(cudaMemcpy(trace->qy + 1, qy + 1, (size_t)p * sizeof *qy, cudaMemcpyDeviceToHost));
    trace->qx[p + 1] = r + 1;
    trace->qy[p + 1] = s + 1;
}
