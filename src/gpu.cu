#include "gpu.h"

#include <stdio.h>
#include <stdlib.h>

#ifndef GPU_ARCH
#define GPU_ARCH "?"
#endif

void gpu_fail(cudaError_t err, const char *what, const char *file, int line)
{
    fprintf(stderr, "%s:%d: %s: %s\n", file, line, what, cudaGetErrorString(err));
    exit(EXIT_FAILURE);
}

int gpu_available(void)
{
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

void gpu_describe(char *name, size_t name_len, char *cuda, size_t cuda_len)
{
    cudaDeviceProp prop;
    int runtime = 0, driver = 0;
    GPU_CHECK(cudaGetDeviceProperties(&prop, 0));
    GPU_CHECK(cudaRuntimeGetVersion(&runtime));
    GPU_CHECK(cudaDriverGetVersion(&driver));
    snprintf(name, name_len, "%s", prop.name);
    snprintf(cuda, cuda_len, "runtime %d.%d, driver %d.%d, cc %d.%d, built for %s",
             runtime / 1000, runtime % 1000 / 10, driver / 1000, driver % 1000 / 10,
             prop.major, prop.minor, GPU_ARCH);
}

void *gpu_host_alloc(size_t bytes)
{
    void *p = NULL;
    GPU_CHECK(cudaMallocHost(&p, bytes ? bytes : 1));
    return p;
}

void gpu_host_free(void *p)
{
    GPU_CHECK(cudaFreeHost(p));
}
