/* CREW MERGE on the GPU, following the spec in CLAUDE.md step by step.
 *
 * Processor i (1-based) is the CUDA thread with global index i - 1. Two
 * kernels, and the boundary between them is the only barrier:
 *
 *   kernel 1 (pivots + V): processor i < p reads its pivots a'_i and b'_i and
 *            places both in V by binary search over the other list's pivots.
 *            Steps 1 and 2 need no barrier in between, because the pivots are
 *            elements of A and B at known positions: the search reads
 *            b'_j = b[min(j ceil(s/p), s)] straight from B.
 *   kernel 2 (Q + merge): processor i computes Q(i) from V[2i-2] and merges
 *            sequentially until both next keys are >= V[2i]. That stop point
 *            is Q(i+1) (see crew_merge_omp.c), which processor i computes from
 *            V[2i] itself: a concurrent read of V, no barrier needed.
 *
 * As in crew_merge_omp.c, the small arrays (V, Q) are indexed from 1 so the
 * code reads like the notes, and position x of A is a[x - 1].
 */
#include "crew_merge_cuda.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

/* Position (1-based) of the j-th pivot of a list of len keys split into
 * chunks of `chunk`: j ceil(len/p), clamped to len. */
__host__ __device__ static size_t pivot_pos(int j, size_t chunk, size_t len)
{
    size_t x = (size_t)j * chunk;
    return x < len ? x : len;
}

/* Smallest 1-based j with x < s[j-1], or n + 1 if there is none. */
__device__ static size_t first_above(const uint64_t *s, size_t n, uint64_t x)
{
    size_t lo = 0, hi = n;      /* the answer, minus 1, lies in [lo, hi] */
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (x < s[mid])
            hi = mid;
        else
            lo = mid + 1;
    }
    return lo + 1;
}

/* The same over the pivots of a list: smallest j in 1..p-1 with x below the
 * j-th pivot, or p if there is none. */
__device__ static int first_above_pivot(const uint64_t *list, size_t len, size_t chunk, int p,
                                        uint64_t x)
{
    int lo = 0, hi = p - 1;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (x < list[pivot_pos(mid + 1, chunk, len) - 1])
            hi = mid;
        else
            lo = mid + 1;
    }
    return lo + 1;
}

/* Steps 1 and 2. a'_i has i-1 pivots of A' and j-1 of B' before it, where j
 * is the smallest index with a'_i < b'_j (j = p if there is none), so it goes
 * to V[i+j-1]; symmetrically for b'_i. */
__global__ static void pivots_kernel(const uint64_t *a, size_t r, const uint64_t *b, size_t s,
                                     int p, size_t ca, size_t cb, CrewTriple *v)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x) + 1;
    if (i > p - 1)
        return;
    uint64_t ap = a[pivot_pos(i, ca, r) - 1], bp = b[pivot_pos(i, cb, s) - 1];
    CrewTriple ta = { ap, i, 'A' }, tb = { bp, i, 'B' };
    v[i + first_above_pivot(b, s, cb, p, ap) - 1] = ta;
    v[i + first_above_pivot(a, r, ca, p, bp) - 1] = tb;
}

/* Q(i) = (x, y): Q(1) = (1, 1), Q(p+1) = (r+1, s+1), and otherwise where
 * V[2i-2] splits A and B. The pivot's own list starts at the pivot; the other
 * list starts at its first element above the pivot. */
__device__ static void q_of(int i, int p, const CrewTriple *v, const uint64_t *a, size_t r,
                            const uint64_t *b, size_t s, size_t ca, size_t cb,
                            size_t *x, size_t *y)
{
    if (i == 1) {
        *x = *y = 1;
    } else if (i == p + 1) {
        *x = r + 1;
        *y = s + 1;
    } else {
        CrewTriple t = v[2 * i - 2];
        if (t.origin == 'A') {
            *x = pivot_pos(t.k, ca, r);
            *y = first_above(b, s, t.value);
        } else {
            *x = first_above(a, r, t.value);
            *y = pivot_pos(t.k, cb, s);
        }
    }
}

/* SEQUENTIAL MERGE of a[0..na) and b[0..nb) into c, ties to A. */
__device__ static void seq_merge_dev(const uint64_t *__restrict__ a, size_t na,
                                     const uint64_t *__restrict__ b, size_t nb,
                                     uint64_t *__restrict__ c)
{
    size_t i = 0, j = 0, k = 0;
    while (i < na && j < nb) {
        uint64_t x = a[i], y = b[j];
        int take_b = y < x;
        c[k++] = take_b ? y : x;
        i += !take_b;
        j += take_b;
    }
    while (i < na)
        c[k++] = a[i++];
    while (j < nb)
        c[k++] = b[j++];
}

/* Step 3. Writes Q(i) to qx, qy if they are not NULL (for the trace). */
__global__ static void merge_kernel(const uint64_t *__restrict__ a, size_t r,
                                    const uint64_t *__restrict__ b, size_t s,
                                    uint64_t *__restrict__ c, int p, size_t ca, size_t cb,
                                    const CrewTriple *v, size_t *qx, size_t *qy)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x) + 1;
    if (i > p)
        return;
    size_t x0, y0, x1, y1;
    q_of(i, p, v, a, r, b, s, ca, cb, &x0, &y0);
    q_of(i + 1, p, v, a, r, b, s, ca, cb, &x1, &y1);
    if (qx) {
        qx[i] = x0;
        qy[i] = y0;
    }
    seq_merge_dev(a + x0 - 1, x1 - x0, b + y0 - 1, y1 - y0, c + x0 + y0 - 2);
}

/* A or B empty: C is a copy of the other list, split into p chunks. */
__global__ static void copy_kernel(const uint64_t *from, size_t n, uint64_t *c, int p)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x) + 1;
    if (i > p)
        return;
    size_t chunk = (n + (size_t)p - 1) / (size_t)p;
    size_t lo = (size_t)(i - 1) * chunk, hi = lo + chunk;
    for (size_t k = lo; k < hi && k < n; k++)
        c[k] = from[k];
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
    const size_t ca = (r + (size_t)p - 1) / (size_t)p;     /* ceil(r/p) */
    const size_t cb = (s + (size_t)p - 1) / (size_t)p;     /* ceil(s/p) */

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
        pivots_kernel<<<blocks, threads>>>(g->a, r, g->b, s, p, ca, cb, g->v);
    GPU_CHECK(cudaGetLastError());
    GPU_CHECK(cudaEventRecord(g->ev[2]));
    if (copy)
        copy_kernel<<<blocks, threads>>>(r ? g->a : g->b, n, g->c, p);
    else
        merge_kernel<<<blocks, threads>>>(g->a, r, g->b, s, g->c, p, ca, cb, g->v, qx, qy);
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
        trace->pa[i] = pivot_pos(i, ca, r);
        trace->pb[i] = pivot_pos(i, cb, s);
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
