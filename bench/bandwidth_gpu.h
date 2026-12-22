/* GPU memory-bandwidth probe: the ceiling for the GPU merge (device memory)
 * and for its transfers (PCIe, from page-locked host memory). Callable from C. */
#ifndef BANDWIDTH_GPU_H
#define BANDWIDTH_GPU_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    GPU_BW_READ,        /* kernel: sum += a[i] */
    GPU_BW_WRITE,       /* kernel: c[i] = i */
    GPU_BW_COPY,        /* kernel: c[i] = a[i], 8-byte loads and stores like the merge */
    GPU_BW_MEMCPY,      /* cudaMemcpy device to device */
    GPU_BW_H2D,         /* cudaMemcpy host (pinned) to device */
    GPU_BW_D2H,         /* cudaMemcpy device to host (pinned) */
    GPU_BW_KINDS
} GpuBwKind;

/* "read", "write", "copy", "memcpy", "h2d", "d2h". */
extern const char *const GPU_BW_NAMES[GPU_BW_KINDS];

typedef struct GpuBw GpuBw;

/* Two device arrays and one pinned host array of n uint64 each. */
GpuBw *gpu_bw_create(size_t n);
void gpu_bw_destroy(GpuBw *g);

/* Runs kind once and returns its time in ms (cudaEvent). The kernels use a
 * grid-stride loop over 8-byte words, 256 threads per block and enough
 * blocks to fill every SM four times over. */
float gpu_bw_run(GpuBw *g, GpuBwKind kind);

/* Blocks per launch of the probe kernels (256 threads each). */
int gpu_bw_blocks(const GpuBw *g);

/* Bytes one run moves: n * 8 for read, write, h2d and d2h, n * 16 for copy and
 * memcpy (each word read once and written once). */
double gpu_bw_bytes(GpuBwKind kind, size_t n);

#ifdef __cplusplus
}
#endif

#endif
