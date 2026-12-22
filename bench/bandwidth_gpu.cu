#include "bandwidth_gpu.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gpu.h"

#define THREADS 256

const char *const GPU_BW_NAMES[GPU_BW_KINDS] = { "read", "write", "copy", "memcpy", "h2d", "d2h" };

struct GpuBw {
    size_t n;
    int blocks;
    uint64_t *a, *c, *host, *sums;      /* sums: one per thread, so reads aren't dead code */
    cudaEvent_t start, stop;
};

__global__ static void read_kernel(const uint64_t *__restrict__ a, size_t n,
                                   uint64_t *__restrict__ sums)
{
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint64_t sum = 0;
    for (size_t i = tid; i < n; i += stride)
        sum += a[i];
    sums[tid] = sum;
}

__global__ static void write_kernel(uint64_t *__restrict__ c, size_t n)
{
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        c[i] = i;
}

__global__ static void copy_kernel(const uint64_t *__restrict__ a, uint64_t *__restrict__ c,
                                   size_t n)
{
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        c[i] = a[i];
}

GpuBw *gpu_bw_create(size_t n)
{
    GpuBw *g = (GpuBw *)malloc(sizeof *g);
    if (!g) {
        perror("malloc");
        exit(EXIT_FAILURE);
    }
    memset(g, 0, sizeof *g);
    g->n = n;

    /* Enough resident blocks to fill every SM, a few times over. */
    cudaDeviceProp prop;
    int per_sm = 0;
    GPU_CHECK(cudaGetDeviceProperties(&prop, 0));
    GPU_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, copy_kernel, THREADS, 0));
    g->blocks = 4 * prop.multiProcessorCount * (per_sm > 0 ? per_sm : 1);

    GPU_CHECK(cudaMalloc((void **)&g->a, (n ? n : 1) * sizeof *g->a));
    GPU_CHECK(cudaMalloc((void **)&g->c, (n ? n : 1) * sizeof *g->c));
    GPU_CHECK(cudaMalloc((void **)&g->sums, (size_t)g->blocks * THREADS * sizeof *g->sums));
    g->host = (uint64_t *)gpu_host_alloc(n * sizeof *g->host);
    for (size_t i = 0; i < n; i++)
        g->host[i] = i * 0x9E3779B97F4A7C15u;
    GPU_CHECK(cudaMemcpy(g->a, g->host, n * sizeof *g->a, cudaMemcpyHostToDevice));
    GPU_CHECK(cudaEventCreate(&g->start));
    GPU_CHECK(cudaEventCreate(&g->stop));
    return g;
}

void gpu_bw_destroy(GpuBw *g)
{
    GPU_CHECK(cudaFree(g->a));
    GPU_CHECK(cudaFree(g->c));
    GPU_CHECK(cudaFree(g->sums));
    gpu_host_free(g->host);
    GPU_CHECK(cudaEventDestroy(g->start));
    GPU_CHECK(cudaEventDestroy(g->stop));
    free(g);
}

float gpu_bw_run(GpuBw *g, GpuBwKind kind)
{
    const size_t n = g->n, bytes = n * sizeof *g->a;
    GPU_CHECK(cudaEventRecord(g->start));
    switch (kind) {
    case GPU_BW_READ:
        read_kernel<<<g->blocks, THREADS>>>(g->a, n, g->sums);
        break;
    case GPU_BW_WRITE:
        write_kernel<<<g->blocks, THREADS>>>(g->c, n);
        break;
    case GPU_BW_COPY:
        copy_kernel<<<g->blocks, THREADS>>>(g->a, g->c, n);
        break;
    case GPU_BW_MEMCPY:
        GPU_CHECK(cudaMemcpy(g->c, g->a, bytes, cudaMemcpyDeviceToDevice));
        break;
    case GPU_BW_H2D:
        GPU_CHECK(cudaMemcpy(g->c, g->host, bytes, cudaMemcpyHostToDevice));
        break;
    case GPU_BW_D2H:
        GPU_CHECK(cudaMemcpy(g->host, g->a, bytes, cudaMemcpyDeviceToHost));
        break;
    default:
        fprintf(stderr, "gpu_bw_run: bad kind %d\n", (int)kind);
        exit(EXIT_FAILURE);
    }
    GPU_CHECK(cudaGetLastError());
    GPU_CHECK(cudaEventRecord(g->stop));
    GPU_CHECK(cudaEventSynchronize(g->stop));
    float ms = 0;
    GPU_CHECK(cudaEventElapsedTime(&ms, g->start, g->stop));
    return ms;
}

int gpu_bw_blocks(const GpuBw *g)
{
    return g->blocks;
}

double gpu_bw_bytes(GpuBwKind kind, size_t n)
{
    return (double)n * sizeof(uint64_t) * (kind == GPU_BW_COPY || kind == GPU_BW_MEMCPY ? 2 : 1);
}
