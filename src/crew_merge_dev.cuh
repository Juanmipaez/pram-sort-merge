/* What one PRAM processor does in step 3 of CREW MERGE, as device functions.
 * Shared by crew_merge_cuda.cu (one merge that uses every thread) and
 * crew_sort_cuda.cu (each round runs many merges, each with its own group of
 * threads). Steps 1 and 2 (crew_place_pivots) and Q(i) (crew_q) are in
 * crew_common.h, shared with the OpenMP code, which also explains why one
 * barrier per merge is enough.
 *
 * Kernel 1 runs crew_place_pivots for processors 1..p-1 and kernel 2 runs
 * crew_merge_segment for processors 1..p; the kernel boundary is the barrier.
 *
 * Only for .cu files: everything is static, so each one gets its own copy. */
#ifndef CREW_MERGE_DEV_CUH
#define CREW_MERGE_DEV_CUH

#include <stddef.h>
#include <stdint.h>

#include "crew_common.h"
#include "crew_trace.h"

/* SEQUENTIAL MERGE of a[0..na) and b[0..nb) into c, ties to A. */
__device__ static inline void crew_seq_merge(const uint64_t *__restrict__ a, size_t na,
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

/* Step 3 for processor i, 1 <= i <= p: writes its segment of C = c[0..r+s).
 * If A or B is empty there are no pivots, and merging is a copy of the other
 * list split into p chunks: processor i copies chunk i.
 *
 * Writes Q(i) to qx[i], qy[i] if qx is not NULL (for a trace). */
__device__ static inline void crew_merge_segment(const uint64_t *__restrict__ a, size_t r,
                                                 const uint64_t *__restrict__ b, size_t s,
                                                 uint64_t *__restrict__ c, int p, int i,
                                                 const CrewTriple *v, size_t *qx, size_t *qy)
{
    if (r == 0 || s == 0) {
        const uint64_t *from = r ? a : b;
        size_t n = r + s, chunk = crew_chunk(n, p);
        size_t lo = (size_t)(i - 1) * chunk, hi = lo + chunk < n ? lo + chunk : n;
        for (size_t k = lo; k < hi; k++)
            c[k] = from[k];
        return;
    }
    size_t x0, y0, x1, y1;
    crew_q(i, p, v, a, r, b, s, &x0, &y0);
    crew_q(i + 1, p, v, a, r, b, s, &x1, &y1);
    if (qx) {
        qx[i] = x0;
        qy[i] = y0;
    }
    crew_seq_merge(a + x0 - 1, x1 - x0, b + y0 - 1, y1 - y0, c + x0 + y0 - 2);
}

#endif
