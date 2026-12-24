/* Library GPU sorts on the same uint64 keys as CREW SORT (ROADMAP M8): the
 * baselines CREW SORT is compared with. The implementation is a small C++
 * wrapper (baselines_gpu.cu) around Thrust and CUB; this header is plain C. */
#ifndef BASELINES_GPU_H
#define BASELINES_GPU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*   THRUST        thrust::sort with the default order. For 64-bit integer keys
 *                 Thrust dispatches to CUB's radix sort.
 *   THRUST_MERGE  thrust::sort with a user comparator, which Thrust can't
 *                 prove is "<" on integers, so it runs its comparison-based
 *                 merge sort: the closest library match to CREW SORT.
 *   CUB_RADIX     cub::DeviceRadixSort::SortKeys over all 64 bits, with a
 *                 DoubleBuffer (no extra copy).
 *   CUB_MERGE     cub::DeviceMergeSort::SortKeys with cub's default "<".
 *
 * Every library's scratch memory is allocated before the timed region (once,
 * at create, for CUB; on the first call and then reused for Thrust), so the
 * times measure sorting, not cudaMalloc. */
typedef enum {
    GPU_LIB_THRUST,
    GPU_LIB_THRUST_MERGE,
    GPU_LIB_CUB_RADIX,
    GPU_LIB_CUB_MERGE,
    GPU_LIB_N
} GpuLibSortKind;

/* "thrust", "thrust-merge", "cub-radix", "cub-merge". */
extern const char *const GPU_LIB_NAMES[GPU_LIB_N];

/* Milliseconds per phase of one call (cudaEvent). sort_ms is the library
 * call alone; total_ms runs from the start of the first copy to the end of
 * the last one. */
typedef struct {
    float h2d_ms, sort_ms, d2h_ms, total_ms;
} GpuLibSortTimes;

/* Device buffers for sorting up to n keys, and the events that time a call. */
typedef struct GpuLibSort GpuLibSort;

GpuLibSort *gpu_lib_sort_create(size_t n);
void gpu_lib_sort_destroy(GpuLibSort *g);

/* Copies in[0..n) to the GPU, sorts it there with `kind` and copies the
 * result to out[0..n) (in and out may be the same). n must not exceed the
 * create size. For full copy speed, in and out should come from
 * gpu_host_alloc. times may be NULL. Exits on a CUDA error. */
void gpu_lib_sort(GpuLibSort *g, const uint64_t *in, uint64_t *out, size_t n,
                  GpuLibSortKind kind, GpuLibSortTimes *times);

#ifdef __cplusplus
}
#endif

#endif
