/* CREW SORT on the GPU, following the spec in CLAUDE.md.
 *
 * Processor t (0-based here; the merges number their processors from 1) is
 * the CUDA thread with global index t. With m = ceil(n/p), processor t owns
 * keys [t m, (t+1) m) of the array, clamped to n: the last chunks are shorter
 * or empty instead of padded. Padding with +inf keys would give the same
 * result (they would all stay at the end), but they would be equal keys, and
 * CREW MERGE assumes distinct ones.
 *
 * Kernels, in order (each kernel boundary is a barrier):
 *
 *   local_sort_kernel: processor t sorts its chunk with QUICKSORT.
 *   then for each round, w = 1, 2, 4, ... < p (sequences of w processors):
 *     pivots_kernel: the processors are in groups [g, g + 2w); the first w
 *            made sequence A and the rest made B. Processor i of a group (from
 *            1) places its pivots in the group's V, as in crew_merge_cuda.cu.
 *     merge_kernel: each processor writes its segment of the merged pair to
 *            the other buffer. A group with no B (its A is the last sequence
 *            and has no partner) copies its keys unchanged.
 *   The buffers swap after each round (ping-pong).
 *
 * A group of np processors uses V[1..2np-2] starting at entry 2g of one shared
 * array, so groups never overlap.
 */
#include "crew_sort_cuda.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "crew_merge_dev.cuh"
#include "gpu.h"

/* Events: start, after h2d, after the local sort, two per round, after d2h. */
#define N_EVENTS (4 + 2 * CREW_SORT_MAX_ROUNDS)

struct CrewSortCuda {
    size_t n;
    uint64_t *buf[2];           /* device, ping-pong */
    CrewTriple *v;              /* device, V of every group */
    size_t *qx, *qy;            /* device, Q of every group (written only for a trace) */
    int p_cap;                  /* the largest p v, qx and qy have room for */
    cudaEvent_t ev[N_EVENTS];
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

/* ---- QUICKSORT for one thread, as seq_sort.c ---- */

/* Ranges of at most this many keys are left to insertion sort. */
#define SMALL 16

__device__ static void insertion_sort_dev(uint64_t *a, size_t n)
{
    for (size_t i = 1; i < n; i++) {
        uint64_t key = a[i];
        size_t j = i;
        for (; j > 0 && a[j - 1] > key; j--)
            a[j] = a[j - 1];
        a[j] = key;
    }
}

__device__ static inline void swap_dev(uint64_t *x, uint64_t *y)
{
    uint64_t t = *x;
    *x = *y;
    *y = t;
}

/* Hoare partition of a[0..n), n > SMALL, around the median of the first,
 * middle and last keys. Returns m, 0 < m < n, with every key of a[0..m) <=
 * every key of a[m..n). */
__device__ static size_t partition_dev(uint64_t *a, size_t n)
{
    size_t mid = n / 2;
    if (a[mid] < a[0])
        swap_dev(&a[mid], &a[0]);
    if (a[n - 1] < a[0])
        swap_dev(&a[n - 1], &a[0]);
    if (a[n - 1] < a[mid])
        swap_dev(&a[n - 1], &a[mid]);
    uint64_t pivot = a[mid];

    /* a[0] <= pivot <= a[n-1] stop both scans, so they need no bounds test. */
    size_t i = 0, j = n - 1;
    for (;;) {
        do i++; while (a[i] < pivot);
        do j--; while (a[j] > pivot);
        if (i >= j)
            return j + 1;
        swap_dev(&a[i], &a[j]);
    }
}

/* Iterative: the larger side is pushed and the smaller one sorted first, so
 * the stack never holds more than log2(n) entries. */
__device__ static void quicksort_dev(uint64_t *a, size_t n)
{
    struct {
        uint64_t *a;
        size_t n;
    } stack[64];
    int top = 0;

    for (;;) {
        while (n > SMALL) {
            size_t m = partition_dev(a, n);
            if (m < n - m) {
                stack[top].a = a + m;
                stack[top].n = n - m;
                n = m;
            } else {
                stack[top].a = a;
                stack[top].n = m;
                a += m;
                n -= m;
            }
            top++;
        }
        insertion_sort_dev(a, n);
        if (top == 0)
            return;
        top--;
        a = stack[top].a;
        n = stack[top].n;
    }
}

/* ---- The kernels ---- */

/* Start of processor t's chunk, clamped to n. Processors [t0, t1) own keys
 * [chunk_start(t0), chunk_start(t1)). */
__host__ __device__ static inline size_t chunk_start(int t, size_t m, size_t n)
{
    size_t x = (size_t)t * m;
    return x < n ? x : n;
}

__global__ static void local_sort_kernel(uint64_t *x, size_t n, size_t m, int p)
{
    int t = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= p)
        return;
    size_t lo = chunk_start(t, m, n), hi = chunk_start(t + 1, m, n);
    quicksort_dev(x + lo, hi - lo);
}

/* Processor t's group in the round with sequences of w processors: it merges
 * the sequence of processors [first, mid) (A) with that of [mid, end) (B).
 * mid >= p: A has no partner. */
typedef struct {
    int first, mid, end;
    int np;     /* processors in the merge */
    int i;      /* t is processor i of the merge, from 1 */
    const uint64_t *a, *b;
    size_t r, s;
    size_t out; /* where the merged pair starts */
} Group;

__host__ __device__ static inline Group group_of(int t, int w, int p, const uint64_t *src, size_t m,
                                        size_t n)
{
    Group g;
    g.first = t / (2 * w) * (2 * w);
    g.mid = g.first + w < p ? g.first + w : p;
    g.end = g.first + 2 * w < p ? g.first + 2 * w : p;
    g.np = g.end - g.first;
    g.i = t - g.first + 1;
    size_t k0 = chunk_start(g.first, m, n), k1 = chunk_start(g.mid, m, n),
           k2 = chunk_start(g.end, m, n);
    g.a = src + k0;
    g.r = k1 - k0;
    g.b = src + k1;
    g.s = k2 - k1;
    g.out = k0;
    return g;
}

__global__ static void pivots_kernel(const uint64_t *src, size_t n, size_t m, int p, int w,
                                     CrewTriple *v)
{
    int t = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= p)
        return;
    Group g = group_of(t, w, p, src, m, n);
    if (g.mid < p && g.r > 0 && g.s > 0 && g.i <= g.np - 1)
        crew_place_pivots(g.a, g.r, g.b, g.s, g.np, g.i, v + 2 * (size_t)g.first);
}

/* Writes Q(i) of processor i of a group to qx[first + i], qy[first + i] if qx
 * is not NULL (for a trace). */
__global__ static void merge_kernel(const uint64_t *src, uint64_t *dst, size_t n, size_t m,
                                    int p, int w, const CrewTriple *v, size_t *qx, size_t *qy)
{
    int t = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= p)
        return;
    Group g = group_of(t, w, p, src, m, n);
    if (g.mid >= p) {
        /* No partner: the sequence passes unchanged, each processor copying
         * its own chunk. */
        size_t lo = chunk_start(t, m, n), hi = chunk_start(t + 1, m, n);
        for (size_t k = lo; k < hi; k++)
            dst[k] = src[k];
        return;
    }
    crew_merge_segment(g.a, g.r, g.b, g.s, dst + g.out, g.np, g.i, v + 2 * (size_t)g.first,
                       qx ? qx + g.first : NULL, qy ? qy + g.first : NULL);
}

/* ---- Trace (small inputs only: every round is copied back) ---- */

static void trace_start(CrewSortTrace *t, const uint64_t *in, size_t n, size_t m, int p,
                        int threads, int rounds)
{
    memset(t, 0, sizeof *t);
    t->p = p;
    t->block_dim = threads;
    t->n = n;
    t->m = m;
    t->rounds = rounds;
    t->input = (uint64_t *)xmalloc(n * sizeof *t->input);
    memcpy(t->input, in, n * sizeof *t->input);
    t->local = (uint64_t *)xmalloc(n * sizeof *t->local);
    t->round = (CrewSortRound *)xmalloc((size_t)(rounds ? rounds : 1) * sizeof *t->round);
}

/* The CREW MERGE trace of one group, from the shared V and Q on the host. */
static void trace_merge(CrewTrace *mt, const Group *gr, const CrewTriple *v, const size_t *qx,
                        const size_t *qy, int threads)
{
    const int np = gr->np;
    const size_t r = gr->r, s = gr->s;
    memset(mt, 0, sizeof *mt);
    mt->p = np;
    mt->r = r;
    mt->s = s;
    mt->copy = r == 0 || s == 0;
    mt->block_dim = threads;
    mt->thread = (int *)xmalloc((size_t)(np + 1) * sizeof *mt->thread);
    for (int i = 1; i <= np; i++)
        mt->thread[i] = gr->first + i - 1;
    if (mt->copy)
        return;
    mt->ca = crew_chunk(r, np);
    mt->cb = crew_chunk(s, np);
    mt->pa = (size_t *)xmalloc((size_t)np * sizeof *mt->pa);
    mt->pb = (size_t *)xmalloc((size_t)np * sizeof *mt->pb);
    for (int i = 1; i <= np - 1; i++) {
        mt->pa[i] = crew_pivot_pos(i, mt->ca, r);
        mt->pb[i] = crew_pivot_pos(i, mt->cb, s);
    }
    mt->v = (CrewTriple *)xmalloc((size_t)(2 * np - 1) * sizeof *mt->v);
    memcpy(mt->v + 1, v + 2 * (size_t)gr->first + 1, (size_t)(2 * np - 2) * sizeof *mt->v);
    mt->qx = (size_t *)xmalloc((size_t)(np + 2) * sizeof *mt->qx);
    mt->qy = (size_t *)xmalloc((size_t)(np + 2) * sizeof *mt->qy);
    memcpy(mt->qx + 1, qx + gr->first + 1, (size_t)np * sizeof *mt->qx);
    memcpy(mt->qy + 1, qy + gr->first + 1, (size_t)np * sizeof *mt->qy);
    mt->qx[np + 1] = r + 1;
    mt->qy[np + 1] = s + 1;
}

/* Round u has just written dst: copy it, V and Q back and describe its groups. */
static void trace_round(CrewSortTrace *t, int u, const CrewSortCuda *g, const uint64_t *dst)
{
    const int p = t->p, w = 1 << u;
    const size_t n = t->n, m = t->m;
    CrewSortRound *rd = &t->round[u];
    rd->w = w;
    rd->out = (uint64_t *)xmalloc(n * sizeof *rd->out);
    GPU_CHECK(cudaMemcpy(rd->out, dst, n * sizeof *rd->out, cudaMemcpyDeviceToHost));
    CrewTriple *v = (CrewTriple *)xmalloc((size_t)(2 * p) * sizeof *v);
    size_t *qx = (size_t *)xmalloc((size_t)(p + 1) * sizeof *qx);
    size_t *qy = (size_t *)xmalloc((size_t)(p + 1) * sizeof *qy);
    GPU_CHECK(cudaMemcpy(v, g->v, (size_t)(2 * p) * sizeof *v, cudaMemcpyDeviceToHost));
    GPU_CHECK(cudaMemcpy(qx, g->qx, (size_t)(p + 1) * sizeof *qx, cudaMemcpyDeviceToHost));
    GPU_CHECK(cudaMemcpy(qy, g->qy, (size_t)(p + 1) * sizeof *qy, cudaMemcpyDeviceToHost));

    rd->n_groups = (int)(((long long)p + 2 * w - 1) / (2 * w));
    rd->group = (CrewSortGroup *)xmalloc((size_t)rd->n_groups * sizeof *rd->group);
    const uint64_t *src = u ? t->round[u - 1].out : t->local;
    for (int k = 0; k < rd->n_groups; k++) {
        Group gr = group_of(k * 2 * w, w, p, src, m, n);
        CrewSortGroup *cg = &rd->group[k];
        memset(cg, 0, sizeof *cg);
        cg->first = gr.first;
        cg->mid = gr.mid;
        cg->end = gr.end;
        cg->lo = gr.out;
        cg->split = gr.out + gr.r;
        cg->hi = gr.out + gr.r + gr.s;
        cg->leftover = gr.mid >= p;
        if (!cg->leftover)
            trace_merge(&cg->merge, &gr, v, qx, qy, t->block_dim);
    }
    free(v);
    free(qx);
    free(qy);
}

/* ---- Host side ---- */

int crew_sort_rounds(int p)
{
    int rounds = 0;
    for (long long w = 1; w < p; w *= 2)
        rounds++;
    return rounds;
}

CrewSortCuda *crew_sort_cuda_create(size_t n)
{
    CrewSortCuda *g = (CrewSortCuda *)xmalloc(sizeof *g);
    memset(g, 0, sizeof *g);
    g->n = n;
    for (int k = 0; k < 2; k++)
        GPU_CHECK(cudaMalloc((void **)&g->buf[k], (n ? n : 1) * sizeof *g->buf[k]));
    for (int k = 0; k < N_EVENTS; k++)
        GPU_CHECK(cudaEventCreate(&g->ev[k]));
    return g;
}

void crew_sort_cuda_destroy(CrewSortCuda *g)
{
    for (int k = 0; k < 2; k++)
        GPU_CHECK(cudaFree(g->buf[k]));
    GPU_CHECK(cudaFree(g->v));
    GPU_CHECK(cudaFree(g->qx));
    GPU_CHECK(cudaFree(g->qy));
    for (int k = 0; k < N_EVENTS; k++)
        GPU_CHECK(cudaEventDestroy(g->ev[k]));
    free(g);
}

void crew_sort_cuda_sort(CrewSortCuda *g, const uint64_t *in, uint64_t *out,
                         int blocks, int threads, CrewSortCudaTimes *times,
                         CrewSortTrace *trace)
{
    const size_t n = g->n;
    if (blocks < 1 || threads < 1 || threads > 1024
        || (long long)blocks * threads > CREW_SORT_MAX_P) {
        fprintf(stderr, "crew_sort_cuda_sort: bad launch %d x %d (p at most %d)\n", blocks,
                threads, CREW_SORT_MAX_P);
        exit(EXIT_FAILURE);
    }
    if (n > (size_t)UINT32_MAX + 1) {
        fprintf(stderr, "crew_sort_cuda_sort: n = %zu is more than 2^32 keys\n", n);
        exit(EXIT_FAILURE);
    }
    const int p = blocks * threads, rounds = crew_sort_rounds(p);
    const size_t m = crew_chunk(n, p);

    /* Untimed setup: room for V and Q (2p - 2 and p entries, from 1). */
    if (p > g->p_cap) {
        GPU_CHECK(cudaFree(g->v));
        GPU_CHECK(cudaFree(g->qx));
        GPU_CHECK(cudaFree(g->qy));
        GPU_CHECK(cudaMalloc((void **)&g->v, (size_t)(2 * p) * sizeof *g->v));
        GPU_CHECK(cudaMalloc((void **)&g->qx, (size_t)(p + 1) * sizeof *g->qx));
        GPU_CHECK(cudaMalloc((void **)&g->qy, (size_t)(p + 1) * sizeof *g->qy));
        g->p_cap = p;
    }
    size_t *qx = trace ? g->qx : NULL, *qy = trace ? g->qy : NULL;
    if (trace)
        trace_start(trace, in, n, m, p, threads, rounds);

    cudaEvent_t *ev = g->ev;
    int e = 0;
    GPU_CHECK(cudaEventRecord(ev[e++]));
    GPU_CHECK(cudaMemcpy(g->buf[0], in, n * sizeof *in, cudaMemcpyHostToDevice));
    GPU_CHECK(cudaEventRecord(ev[e++]));
    local_sort_kernel<<<blocks, threads>>>(g->buf[0], n, m, p);
    GPU_CHECK(cudaGetLastError());
    GPU_CHECK(cudaEventRecord(ev[e++]));
    if (trace)
        GPU_CHECK(cudaMemcpy(trace->local, g->buf[0], n * sizeof *in, cudaMemcpyDeviceToHost));
    int cur = 0;
    for (int w = 1, u = 0; u < rounds; w *= 2, u++) {
        pivots_kernel<<<blocks, threads>>>(g->buf[cur], n, m, p, w, g->v);
        GPU_CHECK(cudaGetLastError());
        GPU_CHECK(cudaEventRecord(ev[e++]));
        merge_kernel<<<blocks, threads>>>(g->buf[cur], g->buf[1 - cur], n, m, p, w, g->v,
                                          qx, qy);
        GPU_CHECK(cudaGetLastError());
        GPU_CHECK(cudaEventRecord(ev[e++]));
        if (trace)
            trace_round(trace, u, g, g->buf[1 - cur]);
        cur = 1 - cur;
    }
    GPU_CHECK(cudaMemcpy(out, g->buf[cur], n * sizeof *out, cudaMemcpyDeviceToHost));
    GPU_CHECK(cudaEventRecord(ev[e++]));
    GPU_CHECK(cudaEventSynchronize(ev[e - 1]));

    if (!times)
        return;
    memset(times, 0, sizeof *times);
    times->rounds = rounds;
    GPU_CHECK(cudaEventElapsedTime(&times->h2d_ms, ev[0], ev[1]));
    GPU_CHECK(cudaEventElapsedTime(&times->local_ms, ev[1], ev[2]));
    for (int u = 0; u < rounds; u++) {
        GPU_CHECK(cudaEventElapsedTime(&times->v_ms[u], ev[2 + 2 * u], ev[3 + 2 * u]));
        GPU_CHECK(cudaEventElapsedTime(&times->merge_ms[u], ev[3 + 2 * u], ev[4 + 2 * u]));
    }
    GPU_CHECK(cudaEventElapsedTime(&times->kernel_ms, ev[1], ev[e - 2]));
    GPU_CHECK(cudaEventElapsedTime(&times->d2h_ms, ev[e - 2], ev[e - 1]));
    GPU_CHECK(cudaEventElapsedTime(&times->total_ms, ev[0], ev[e - 1]));
}
