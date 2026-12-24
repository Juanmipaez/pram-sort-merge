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
 *
 * v1 variants (CrewSortVariant in crew_sort_cuda.h) change only where the
 * barriers are and where the keys live:
 *
 *   block_sort_kernel (BLOCK, SHARED) replaces local_sort_kernel and the first
 *            rounds. With T threads per block and 2w dividing T, every merge
 *            group [g, g + 2w) lies inside one block, so its barrier can be
 *            __syncthreads() instead of a kernel boundary. Block b's processors
 *            [bT, (b+1)T) own keys [crew_chunk_start(bT), crew_chunk_start((b+1)T)),
 *            and in local numbering (processor t - bT, key k - that start) the
 *            block is a CREW SORT of its own keys by T processors: the same
 *            crew_group_of, crew_place_pivots and crew_merge_segment, with
 *            p = T. V lives in shared memory. SHARED also copies the block's
 *            keys to shared memory first (coalesced: consecutive threads read
 *            consecutive keys) and back at the end; BLOCK works on them in
 *            global memory, ping-ponging between the two buffers.
 *   NET, SHARED_NET: a chunk of at most CREW_SORT_NET_MAX keys is loaded into
 *            registers, padded with UINT64_MAX to 8, 16 or 32 keys, and sorted
 *            with a bitonic network (fully unrolled, so the registers are
 *            indexed with constants). The padding sorts last and is dropped.
 */
#include "crew_sort_cuda.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "crew_merge_dev.cuh"
#include "gpu.h"

/* Events: start, after h2d, after the local sort, two per round, after d2h. */
#define N_EVENTS (4 + 2 * CREW_SORT_MAX_ROUNDS)

const char *const CREW_SORT_VARIANT_NAMES[CREW_SORT_N_VARIANTS] = {
    "v0", "net", "block", "shared", "shared-net"
};

struct CrewSortCuda {
    size_t n;
    size_t smem_optin;          /* most dynamic shared memory a block may use */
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

/* ---- Sorting network for small chunks (NET, SHARED_NET) ---- */

/* Bitonic sort of a[0..len), len <= N, in N registers; N a power of two. With
 * every loop unrolled, r[] is indexed by constants and stays in registers. */
#define DEFINE_NET_SORT(N)                                                     \
    __device__ static void net_sort_##N(uint64_t *a, size_t len)              \
    {                                                                          \
        uint64_t r[N];                                                         \
        _Pragma("unroll") for (int i = 0; i < N; i++)                          \
            r[i] = (size_t)i < len ? a[i] : UINT64_MAX;                        \
        _Pragma("unroll") for (int k = 2; k <= N; k *= 2)                      \
            _Pragma("unroll") for (int j = k / 2; j > 0; j /= 2)               \
                _Pragma("unroll") for (int i = 0; i < N; i++) {                \
                    int l = i ^ j;                                             \
                    if (l > i) {                                               \
                        uint64_t x = r[i], y = r[l];                           \
                        uint64_t lo = x < y ? x : y, hi = x < y ? y : x;       \
                        int up = (i & k) == 0;                                 \
                        r[i] = up ? lo : hi;                                   \
                        r[l] = up ? hi : lo;                                   \
                    }                                                          \
                }                                                              \
        _Pragma("unroll") for (int i = 0; i < N; i++)                          \
            if ((size_t)i < len)                                               \
                a[i] = r[i];                                                   \
    }
DEFINE_NET_SORT(8)
DEFINE_NET_SORT(16)
DEFINE_NET_SORT(32)

/* Sorts one processor's chunk: with the network if net and it is small
 * enough, else with QUICKSORT. Always inlined, and every kernel passes a
 * constant net, so that the kernels without the network don't pay for its
 * registers (net_sort_32 needs 64 of them). */
__device__ __forceinline__ static void local_sort_dev(uint64_t *a, size_t len, int net)
{
    if (!net || len > CREW_SORT_NET_MAX)
        quicksort_dev(a, len);
    else if (len > 16)
        net_sort_32(a, len);
    else if (len > 8)
        net_sort_16(a, len);
    else if (len > 1)
        net_sort_8(a, len);
}

/* ---- The kernels ---- */

__device__ __forceinline__ static void local_sort_body(uint64_t *x, size_t n, size_t m, int p,
                                                       int net)
{
    int t = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= p)
        return;
    size_t lo = crew_chunk_start(t, m, n), hi = crew_chunk_start(t + 1, m, n);
    local_sort_dev(x + lo, hi - lo, net);
}

__global__ static void local_sort_kernel(uint64_t *x, size_t n, size_t m, int p)
{
    local_sort_body(x, n, m, p, 0);
}

__global__ static void local_net_kernel(uint64_t *x, size_t n, size_t m, int p)
{
    local_sort_body(x, n, m, p, 1);
}

/* Where block_sort_kernel copies what it did, for a trace (all NULL if none):
 * local[0..n) after the local sort; for in-block round u, out[u n ..] its
 * keys, v[u 2p ..] its V and qx, qy[u (p+1) ..] its Q, indexed as the global
 * rounds index g->v, g->qx and g->qy. */
typedef struct {
    uint64_t *local, *out;
    CrewTriple *v;
    size_t *qx, *qy;
} BlockTrace;

/* BLOCK and SHARED: block b sorts its chunks and runs `rounds` in-block
 * rounds (see the comment at the top). The result is in x if shared, else in
 * x after an even number of rounds and y after an odd one. Dynamic shared
 * memory: 2T CrewTriples for V, then, if shared, two buffers of T m keys. */
__device__ __forceinline__ static void block_sort_body(uint64_t *x, uint64_t *y, size_t n,
                                                       size_t m, int p, int rounds, int shared,
                                                       int net, BlockTrace tr)
{
    extern __shared__ uint64_t smem[];
    const int T = (int)blockDim.x, t = (int)threadIdx.x, b0 = (int)blockIdx.x * T;
    const size_t base = crew_chunk_start(b0, m, n), len = crew_chunk_start(b0 + T, m, n) - base;
    CrewTriple *v = (CrewTriple *)smem;
    uint64_t *cur, *other;
    if (shared) {
        cur = (uint64_t *)(v + 2 * T);
        other = cur + (size_t)T * m;
        for (size_t k = (size_t)t; k < len; k += (size_t)T)
            cur[k] = x[base + k];
        __syncthreads();
    } else {
        cur = x + base;
        other = y + base;
    }

    const size_t lo = crew_chunk_start(t, m, len), hi = crew_chunk_start(t + 1, m, len);
    local_sort_dev(cur + lo, hi - lo, net);
    if (tr.local)
        for (size_t k = lo; k < hi; k++)
            tr.local[base + k] = cur[k];
    __syncthreads();

    for (int u = 0, w = 1; u < rounds; u++, w *= 2) {
        CrewGroup g = crew_group_of(t, w, T, cur, m, len);
        if (g.mid < T && g.r > 0 && g.s > 0 && g.i <= g.np - 1)
            crew_place_pivots(g.a, g.r, g.b, g.s, g.np, g.i, v + 2 * g.first);
        __syncthreads();
        if (g.mid >= T) {
            /* No partner (not reached: 2w divides T); copy the chunk. */
            for (size_t k = lo; k < hi; k++)
                other[k] = cur[k];
        } else {
            size_t *qx = tr.qx ? tr.qx + (size_t)u * (p + 1) + b0 + g.first : NULL;
            size_t *qy = tr.qy ? tr.qy + (size_t)u * (p + 1) + b0 + g.first : NULL;
            crew_merge_segment(g.a, g.r, g.b, g.s, other + g.out, g.np, g.i, v + 2 * g.first,
                               qx, qy);
        }
        if (tr.v) {
            CrewTriple *tv = tr.v + (size_t)u * 2 * p + 2 * (size_t)b0;
            tv[2 * t] = v[2 * t];
            tv[2 * t + 1] = v[2 * t + 1];
        }
        __syncthreads();   /* the merge is done; V may be overwritten */
        if (tr.out)
            for (size_t k = lo; k < hi; k++)
                tr.out[(size_t)u * n + base + k] = other[k];
        uint64_t *tmp = cur;
        cur = other;
        other = tmp;
    }

    if (shared)
        for (size_t k = (size_t)t; k < len; k += (size_t)T)
            x[base + k] = cur[k];
}

/* BLOCK and SHARED (shared says which), and SHARED_NET. */
__global__ static void block_sort_kernel(uint64_t *x, uint64_t *y, size_t n, size_t m, int p,
                                         int rounds, int shared, BlockTrace tr)
{
    block_sort_body(x, y, n, m, p, rounds, shared, 0, tr);
}

__global__ static void block_net_kernel(uint64_t *x, uint64_t *y, size_t n, size_t m, int p,
                                        int rounds, BlockTrace tr)
{
    block_sort_body(x, y, n, m, p, rounds, 1, 1, tr);
}

__global__ static void pivots_kernel(const uint64_t *src, size_t n, size_t m, int p, int w,
                                     CrewTriple *v)
{
    int t = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= p)
        return;
    CrewGroup g = crew_group_of(t, w, p, src, m, n);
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
    CrewGroup g = crew_group_of(t, w, p, src, m, n);
    if (g.mid >= p) {
        /* No partner: the sequence passes unchanged, each processor copying
         * its own chunk. */
        size_t lo = crew_chunk_start(t, m, n), hi = crew_chunk_start(t + 1, m, n);
        for (size_t k = lo; k < hi; k++)
            dst[k] = src[k];
        return;
    }
    crew_merge_segment(g.a, g.r, g.b, g.s, dst + g.out, g.np, g.i, v + 2 * (size_t)g.first,
                       qx ? qx + g.first : NULL, qy ? qy + g.first : NULL);
}

/* ---- Trace (small inputs only: every round is copied back) ---- */

/* Round u has just written dst: copy it, V and Q back and record the round. */
static void trace_round(CrewSortTrace *t, int u, const CrewSortCuda *g, const uint64_t *dst)
{
    const int p = t->p;
    const size_t n = t->n;
    uint64_t *out = (uint64_t *)xmalloc(n * sizeof *out);
    CrewTriple *v = (CrewTriple *)xmalloc((size_t)(2 * p) * sizeof *v);
    size_t *qx = (size_t *)xmalloc((size_t)(p + 1) * sizeof *qx);
    size_t *qy = (size_t *)xmalloc((size_t)(p + 1) * sizeof *qy);
    GPU_CHECK(cudaMemcpy(out, dst, n * sizeof *out, cudaMemcpyDeviceToHost));
    GPU_CHECK(cudaMemcpy(v, g->v, (size_t)(2 * p) * sizeof *v, cudaMemcpyDeviceToHost));
    GPU_CHECK(cudaMemcpy(qx, g->qx, (size_t)(p + 1) * sizeof *qx, cudaMemcpyDeviceToHost));
    GPU_CHECK(cudaMemcpy(qy, g->qy, (size_t)(p + 1) * sizeof *qy, cudaMemcpyDeviceToHost));
    crew_sort_trace_round(t, u, out, v, qx, qy);
    free(out);
    free(v);
    free(qx);
    free(qy);
}

/* After the local sort kernel (or block_sort_kernel, if fused): copies the
 * local sort and each in-block round into the trace, then frees bt. */
static void trace_block_rounds(CrewSortTrace *t, BlockTrace *bt, int block_rounds,
                               const uint64_t *buf0, int fused)
{
    const size_t n = t->n, p = (size_t)t->p;
    if (!fused) {
        GPU_CHECK(cudaMemcpy(t->local, buf0, n * sizeof *t->local, cudaMemcpyDeviceToHost));
        return;
    }
    GPU_CHECK(cudaMemcpy(t->local, bt->local, n * sizeof *t->local, cudaMemcpyDeviceToHost));
    uint64_t *out = (uint64_t *)xmalloc(n * sizeof *out);
    CrewTriple *v = (CrewTriple *)xmalloc(2 * p * sizeof *v);
    size_t *qx = (size_t *)xmalloc((p + 1) * sizeof *qx);
    size_t *qy = (size_t *)xmalloc((p + 1) * sizeof *qy);
    for (int u = 0; u < block_rounds; u++) {
        GPU_CHECK(cudaMemcpy(out, bt->out + u * n, n * sizeof *out, cudaMemcpyDeviceToHost));
        GPU_CHECK(cudaMemcpy(v, bt->v + u * 2 * p, 2 * p * sizeof *v, cudaMemcpyDeviceToHost));
        GPU_CHECK(cudaMemcpy(qx, bt->qx + u * (p + 1), (p + 1) * sizeof *qx,
                             cudaMemcpyDeviceToHost));
        GPU_CHECK(cudaMemcpy(qy, bt->qy + u * (p + 1), (p + 1) * sizeof *qy,
                             cudaMemcpyDeviceToHost));
        crew_sort_trace_round(t, u, out, v, qx, qy);
    }
    free(out);
    free(v);
    free(qx);
    free(qy);
    GPU_CHECK(cudaFree(bt->local));
    GPU_CHECK(cudaFree(bt->out));
    GPU_CHECK(cudaFree(bt->v));
    GPU_CHECK(cudaFree(bt->qx));
    GPU_CHECK(cudaFree(bt->qy));
}

/* ---- Host side ---- */

CrewSortCuda *crew_sort_cuda_create(size_t n)
{
    CrewSortCuda *g = (CrewSortCuda *)xmalloc(sizeof *g);
    memset(g, 0, sizeof *g);
    g->n = n;
    int dev, optin;
    GPU_CHECK(cudaGetDevice(&dev));
    GPU_CHECK(cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    g->smem_optin = (size_t)optin;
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

static int is_fused(CrewSortVariant v)
{
    return v == CREW_SORT_BLOCK || v == CREW_SORT_SHARED || v == CREW_SORT_SHARED_NET;
}

static int is_shared(CrewSortVariant v)
{
    return v == CREW_SORT_SHARED || v == CREW_SORT_SHARED_NET;
}

static int uses_net(CrewSortVariant v)
{
    return v == CREW_SORT_NET || v == CREW_SORT_SHARED_NET;
}

int crew_sort_cuda_block_rounds(CrewSortVariant variant, int p, int threads)
{
    if (!is_fused(variant))
        return 0;
    int rounds = crew_sort_rounds(p), u = 0;
    while (u < rounds && threads % (2 << u) == 0)
        u++;
    return u;
}

/* Dynamic shared memory block_sort_kernel needs: V, and the keys if shared. */
static size_t block_smem(size_t n, int p, int threads, CrewSortVariant variant)
{
    size_t bytes = 2 * (size_t)threads * sizeof(CrewTriple);
    if (is_shared(variant))
        bytes += 2 * (size_t)threads * crew_chunk(n, p) * sizeof(uint64_t);
    return bytes;
}

int crew_sort_cuda_supported(const CrewSortCuda *g, int blocks, int threads,
                             CrewSortVariant variant, char *why, size_t len)
{
    if (uses_net(variant)) {
        /* The network's registers (about 96 a thread) cap the block size. */
        cudaFuncAttributes fa;
        if (variant == CREW_SORT_NET)
            GPU_CHECK(cudaFuncGetAttributes(&fa, local_net_kernel));
        else
            GPU_CHECK(cudaFuncGetAttributes(&fa, block_net_kernel));
        if (threads > fa.maxThreadsPerBlock) {
            snprintf(why, len, "%s uses %d registers a thread, so at most %d threads per block",
                     CREW_SORT_VARIANT_NAMES[variant], fa.numRegs, fa.maxThreadsPerBlock);
            return 0;
        }
    }
    if (!is_fused(variant))
        return 1;
    size_t bytes = block_smem(g->n, blocks * threads, threads, variant);
    if (bytes <= g->smem_optin)
        return 1;
    snprintf(why, len, "%s needs %zu bytes of shared memory per block, the GPU allows %zu",
             CREW_SORT_VARIANT_NAMES[variant], bytes, g->smem_optin);
    return 0;
}

void crew_sort_cuda_sort(CrewSortCuda *g, const uint64_t *in, uint64_t *out,
                         int blocks, int threads, CrewSortVariant variant,
                         CrewSortCudaTimes *times, CrewSortTrace *trace)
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
    char why[256];
    if ((unsigned)variant >= CREW_SORT_N_VARIANTS
        || !crew_sort_cuda_supported(g, blocks, threads, variant, why, sizeof why)) {
        fprintf(stderr, "crew_sort_cuda_sort: %s\n",
                (unsigned)variant >= CREW_SORT_N_VARIANTS ? "bad variant" : why);
        exit(EXIT_FAILURE);
    }
    const int p = blocks * threads, rounds = crew_sort_rounds(p);
    const int block_rounds = crew_sort_cuda_block_rounds(variant, p, threads);
    const size_t m = crew_chunk(n, p);
    const size_t smem = block_smem(n, p, threads, variant);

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
    BlockTrace bt = { NULL, NULL, NULL, NULL, NULL };
    if (trace) {
        crew_sort_trace_start(trace, in, n, m, p, threads, rounds);
        if (is_fused(variant)) {
            size_t nr = (size_t)block_rounds;
            GPU_CHECK(cudaMalloc((void **)&bt.local, (n ? n : 1) * sizeof *bt.local));
            GPU_CHECK(cudaMalloc((void **)&bt.out, (nr * n ? nr * n : 1) * sizeof *bt.out));
            GPU_CHECK(cudaMalloc((void **)&bt.v, (nr ? nr : 1) * 2 * p * sizeof *bt.v));
            GPU_CHECK(cudaMalloc((void **)&bt.qx, (nr ? nr : 1) * (p + 1) * sizeof *bt.qx));
            GPU_CHECK(cudaMalloc((void **)&bt.qy, (nr ? nr : 1) * (p + 1) * sizeof *bt.qy));
        }
    }
    if (is_fused(variant) && smem > 48 * 1024) {
        if (uses_net(variant))
            GPU_CHECK(cudaFuncSetAttribute(block_net_kernel,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           (int)smem));
        else
            GPU_CHECK(cudaFuncSetAttribute(block_sort_kernel,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           (int)smem));
    }

    cudaEvent_t *ev = g->ev;
    int e = 0;
    GPU_CHECK(cudaEventRecord(ev[e++]));
    GPU_CHECK(cudaMemcpy(g->buf[0], in, n * sizeof *in, cudaMemcpyHostToDevice));
    GPU_CHECK(cudaEventRecord(ev[e++]));
    int cur = 0;
    if (variant == CREW_SORT_SHARED_NET) {
        block_net_kernel<<<blocks, threads, smem>>>(g->buf[0], g->buf[1], n, m, p,
                                                    block_rounds, bt);
    } else if (is_fused(variant)) {
        block_sort_kernel<<<blocks, threads, smem>>>(g->buf[0], g->buf[1], n, m, p,
                                                     block_rounds, is_shared(variant), bt);
        if (!is_shared(variant))
            cur = block_rounds % 2;
    } else if (variant == CREW_SORT_NET) {
        local_net_kernel<<<blocks, threads>>>(g->buf[0], n, m, p);
    } else {
        local_sort_kernel<<<blocks, threads>>>(g->buf[0], n, m, p);
    }
    GPU_CHECK(cudaGetLastError());
    GPU_CHECK(cudaEventRecord(ev[e++]));
    if (trace)
        trace_block_rounds(trace, &bt, block_rounds, g->buf[0], is_fused(variant));
    for (int w = 1 << block_rounds, u = block_rounds; u < rounds; w *= 2, u++) {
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
    times->block_rounds = block_rounds;
    GPU_CHECK(cudaEventElapsedTime(&times->h2d_ms, ev[0], ev[1]));
    GPU_CHECK(cudaEventElapsedTime(&times->local_ms, ev[1], ev[2]));
    for (int u = 0; u < block_rounds; u++)
        times->v_ms[u] = times->merge_ms[u] = -1;
    for (int u = block_rounds; u < rounds; u++) {
        int k = 2 + 2 * (u - block_rounds);
        GPU_CHECK(cudaEventElapsedTime(&times->v_ms[u], ev[k], ev[k + 1]));
        GPU_CHECK(cudaEventElapsedTime(&times->merge_ms[u], ev[k + 1], ev[k + 2]));
    }
    GPU_CHECK(cudaEventElapsedTime(&times->kernel_ms, ev[1], ev[e - 2]));
    GPU_CHECK(cudaEventElapsedTime(&times->d2h_ms, ev[e - 2], ev[e - 1]));
    GPU_CHECK(cudaEventElapsedTime(&times->total_ms, ev[0], ev[e - 1]));
}
