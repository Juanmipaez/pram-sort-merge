/* Library GPU sorts (Thrust, CUB) behind the C API of baselines_gpu.h. This is
 * the project's only C++: the libraries are template headers. The timing
 * follows crew_sort_cuda.cu: events around the h2d copy, the sort and the d2h
 * copy, all on the default stream. */
#include "baselines_gpu.h"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <cub/device/device_merge_sort.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>

#include "gpu.h"

const char *const GPU_LIB_NAMES[GPU_LIB_N] = { "thrust", "thrust-merge", "cub-radix",
                                               "cub-merge" };

namespace {

/* "<" on keys, as a type Thrust doesn't recognise as thrust::less, so that
 * thrust::sort takes its comparison (merge sort) path instead of radix sort. */
struct KeyLess {
    __host__ __device__ bool operator()(uint64_t a, uint64_t b) const { return a < b; }
};

/* Thrust's scratch allocator: keeps the largest block it has handed out and
 * gives it again, so cudaMalloc runs only on the first (warm-up) call. Thrust
 * asks for one block per sort. */
struct CachedAlloc {
    typedef char value_type;
    char *block;
    size_t bytes;
    bool in_use;

    char *allocate(std::ptrdiff_t n)
    {
        if (in_use) {   /* a second block at once: not expected, but be correct */
            char *p = nullptr;
            GPU_CHECK(cudaMalloc((void **)&p, (size_t)n));
            return p;
        }
        if ((size_t)n > bytes) {
            GPU_CHECK(cudaFree(block));
            block = nullptr;
            GPU_CHECK(cudaMalloc((void **)&block, (size_t)n));
            bytes = (size_t)n;
        }
        in_use = true;
        return block;
    }

    void deallocate(char *p, size_t)
    {
        if (p == block)
            in_use = false;
        else
            GPU_CHECK(cudaFree(p));
    }
};

}  // namespace

enum { EV_START, EV_H2D, EV_SORT, EV_D2H, N_EV };

struct GpuLibSort {
    size_t cap;
    uint64_t *buf[2];       /* buf[1]: CUB radix sort's second DoubleBuffer half */
    void *temp;             /* CUB scratch, sized for both CUB sorts */
    size_t temp_bytes;
    CachedAlloc thrust_alloc;
    cudaEvent_t ev[N_EV];
};

static void check_n(size_t n)
{
    if (n > INT_MAX) {
        fprintf(stderr, "gpu_lib_sort: at most %d keys\n", INT_MAX);
        exit(EXIT_FAILURE);
    }
}

GpuLibSort *gpu_lib_sort_create(size_t n)
{
    check_n(n);
    GpuLibSort *g = (GpuLibSort *)calloc(1, sizeof *g);
    if (!g) {
        perror("calloc");
        exit(EXIT_FAILURE);
    }
    g->cap = n;
    for (int k = 0; k < 2; k++)
        GPU_CHECK(cudaMalloc((void **)&g->buf[k], (n ? n : 1) * sizeof(uint64_t)));

    /* Scratch sizes (null temp pointer: a query, nothing runs). */
    size_t radix = 0, merge = 0;
    cub::DoubleBuffer<uint64_t> db(g->buf[0], g->buf[1]);
    GPU_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, radix, db, (int)n));
    GPU_CHECK(cub::DeviceMergeSort::SortKeys(nullptr, merge, g->buf[0], (int)n, KeyLess()));
    g->temp_bytes = radix > merge ? radix : merge;
    GPU_CHECK(cudaMalloc(&g->temp, g->temp_bytes ? g->temp_bytes : 1));

    for (int k = 0; k < N_EV; k++)
        GPU_CHECK(cudaEventCreate(&g->ev[k]));
    return g;
}

void gpu_lib_sort_destroy(GpuLibSort *g)
{
    for (int k = 0; k < 2; k++)
        GPU_CHECK(cudaFree(g->buf[k]));
    GPU_CHECK(cudaFree(g->temp));
    GPU_CHECK(cudaFree(g->thrust_alloc.block));
    for (int k = 0; k < N_EV; k++)
        GPU_CHECK(cudaEventDestroy(g->ev[k]));
    free(g);
}

/* Sorts buf[0][0..n) on the GPU; returns the buffer holding the result. */
static uint64_t *run(GpuLibSort *g, size_t n, GpuLibSortKind kind)
{
    uint64_t *d = g->buf[0];
    if (n < 2)
        return d;
    size_t bytes = g->temp_bytes;
    switch (kind) {
    case GPU_LIB_THRUST:
        thrust::sort(thrust::cuda::par(g->thrust_alloc), d, d + n);
        break;
    case GPU_LIB_THRUST_MERGE:
        thrust::sort(thrust::cuda::par(g->thrust_alloc), d, d + n, KeyLess());
        break;
    case GPU_LIB_CUB_RADIX: {
        cub::DoubleBuffer<uint64_t> db(g->buf[0], g->buf[1]);
        GPU_CHECK(cub::DeviceRadixSort::SortKeys(g->temp, bytes, db, (int)n));
        return db.Current();
    }
    case GPU_LIB_CUB_MERGE:
        GPU_CHECK(cub::DeviceMergeSort::SortKeys(g->temp, bytes, d, (int)n, KeyLess()));
        break;
    default:
        fprintf(stderr, "gpu_lib_sort: unknown kind %d\n", (int)kind);
        exit(EXIT_FAILURE);
    }
    GPU_CHECK(cudaGetLastError());
    return d;
}

void gpu_lib_sort(GpuLibSort *g, const uint64_t *in, uint64_t *out, size_t n,
                  GpuLibSortKind kind, GpuLibSortTimes *times)
{
    if (n > g->cap) {
        fprintf(stderr, "gpu_lib_sort: %zu keys, created for %zu\n", n, g->cap);
        exit(EXIT_FAILURE);
    }
    cudaEvent_t *ev = g->ev;
    GPU_CHECK(cudaEventRecord(ev[EV_START]));
    GPU_CHECK(cudaMemcpy(g->buf[0], in, n * sizeof *in, cudaMemcpyHostToDevice));
    GPU_CHECK(cudaEventRecord(ev[EV_H2D]));
    uint64_t *result = run(g, n, kind);
    GPU_CHECK(cudaEventRecord(ev[EV_SORT]));
    GPU_CHECK(cudaMemcpy(out, result, n * sizeof *out, cudaMemcpyDeviceToHost));
    GPU_CHECK(cudaEventRecord(ev[EV_D2H]));
    GPU_CHECK(cudaEventSynchronize(ev[EV_D2H]));
    if (times) {
        GPU_CHECK(cudaEventElapsedTime(&times->h2d_ms, ev[EV_START], ev[EV_H2D]));
        GPU_CHECK(cudaEventElapsedTime(&times->sort_ms, ev[EV_H2D], ev[EV_SORT]));
        GPU_CHECK(cudaEventElapsedTime(&times->d2h_ms, ev[EV_SORT], ev[EV_D2H]));
        GPU_CHECK(cudaEventElapsedTime(&times->total_ms, ev[EV_START], ev[EV_D2H]));
    }
}
