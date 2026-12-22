/* Small CUDA helpers shared by the GPU code. The functions are callable from C;
 * GPU_CHECK is only for CUDA code. */
#ifndef GPU_H
#define GPU_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1 if there is a usable CUDA device. */
int gpu_available(void);

/* Device 0's name, e.g. "NVIDIA GeForce RTX 5070 Laptop GPU", and the CUDA
 * versions, compute capability and architecture this binary was built for,
 * e.g. "runtime 13.5, driver 13.5, cc 12.0, built for sm_120". */
void gpu_describe(char *name, size_t name_len, char *cuda, size_t cuda_len);

/* Page-locked host memory (exits on failure): the GPU copies to and from it at
 * full PCIe speed, and timed copies use it. */
void *gpu_host_alloc(size_t bytes);
void gpu_host_free(void *p);

#ifdef __cplusplus
}
#endif

#ifdef __CUDACC__
#include <cuda_runtime.h>

void gpu_fail(cudaError_t err, const char *what, const char *file, int line);

/* Exits with a message if a CUDA call fails. */
#define GPU_CHECK(call)                                            \
    do {                                                           \
        cudaError_t gpu_err_ = (call);                             \
        if (gpu_err_ != cudaSuccess)                               \
            gpu_fail(gpu_err_, #call, __FILE__, __LINE__);         \
    } while (0)
#endif

#endif
