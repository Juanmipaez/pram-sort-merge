/* What one PRAM processor does in CREW MERGE, as device functions. Shared by
 * crew_merge_cuda.cu (one merge that uses every thread) and crew_sort_cuda.cu
 * (each round runs many merges, each with its own group of threads). The spec
 * is in CLAUDE.md ("Algorithm spec: CREW MERGE").
 *
 * The functions take one merge: sorted A = a[0..r) and B = b[0..s) with all
 * keys distinct, p processors, and the merge's own V. As in
 * crew_merge_omp.c, the small arrays (V, Q) are indexed from 1 so the code
 * reads like the notes, and the 1-based position x of A is a[x - 1].
 *
 * Kernel 1 runs crew_place_pivots for processors 1..p-1 (steps 1 and 2) and
 * kernel 2 runs crew_merge_segment for processors 1..p (step 3). The boundary
 * between the two kernels is the only barrier:
 *
 *   - Steps 1 and 2 need no barrier in between, because the pivots are keys of
 *     A and B at known positions: the search reads b'_j = b[min(j ceil(s/p), s)]
 *     straight from B.
 *   - In step 3, processor i merges until both next keys are >= V[2i]. That
 *     stop point is Q(i+1) (see crew_merge_omp.c), which processor i computes
 *     from V[2i] itself: a concurrent read of V, no barrier needed.
 *
 * Only for .cu files: everything is static, so each one gets its own copy. */
#ifndef CREW_MERGE_DEV_CUH
#define CREW_MERGE_DEV_CUH

#include <stddef.h>
#include <stdint.h>

#include "crew_trace.h"

/* ceil(len / p): the spacing of the pivots of a list of len keys. */
__host__ __device__ static inline size_t crew_chunk(size_t len, int p)
{
    return (len + (size_t)p - 1) / (size_t)p;
}

/* Position (1-based) of the j-th pivot of a list of len keys split into
 * chunks of `chunk`: j ceil(len/p), clamped to len. */
__host__ __device__ static inline size_t crew_pivot_pos(int j, size_t chunk, size_t len)
{
    size_t x = (size_t)j * chunk;
    return x < len ? x : len;
}

/* Smallest 1-based j with x < list[j-1], or n + 1 if there is none. */
__device__ static inline size_t crew_first_above(const uint64_t *list, size_t n, uint64_t x)
{
    size_t lo = 0, hi = n;      /* the answer, minus 1, lies in [lo, hi] */
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (x < list[mid])
            hi = mid;
        else
            lo = mid + 1;
    }
    return lo + 1;
}

/* The same over the pivots of a list: smallest j in 1..p-1 with x below the
 * j-th pivot, or p if there is none. */
__device__ static inline int crew_first_above_pivot(const uint64_t *list, size_t len,
                                                    size_t chunk, int p, uint64_t x)
{
    int lo = 0, hi = p - 1;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (x < list[crew_pivot_pos(mid + 1, chunk, len) - 1])
            hi = mid;
        else
            lo = mid + 1;
    }
    return lo + 1;
}

/* Steps 1 and 2 for processor i, 1 <= i <= p-1 (needs r, s >= 1). a'_i has
 * i-1 pivots of A' and j-1 of B' before it, where j is the smallest index with
 * a'_i < b'_j (j = p if there is none), so it goes to V[i+j-1]; symmetrically
 * for b'_i. */
__device__ static inline void crew_place_pivots(const uint64_t *a, size_t r,
                                                const uint64_t *b, size_t s, int p, int i,
                                                CrewTriple *v)
{
    size_t ca = crew_chunk(r, p), cb = crew_chunk(s, p);
    uint64_t ap = a[crew_pivot_pos(i, ca, r) - 1], bp = b[crew_pivot_pos(i, cb, s) - 1];
    CrewTriple ta = { ap, i, 'A' }, tb = { bp, i, 'B' };
    v[i + crew_first_above_pivot(b, s, cb, p, ap) - 1] = ta;
    v[i + crew_first_above_pivot(a, r, ca, p, bp) - 1] = tb;
}

/* Q(i) = (x, y): Q(1) = (1, 1), Q(p+1) = (r+1, s+1), and otherwise where
 * V[2i-2] splits A and B. The pivot's own list starts at the pivot; the other
 * list starts at its first key above the pivot. */
__device__ static inline void crew_q(int i, int p, const CrewTriple *v, const uint64_t *a,
                                     size_t r, const uint64_t *b, size_t s,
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
            *x = crew_pivot_pos(t.k, crew_chunk(r, p), r);
            *y = crew_first_above(b, s, t.value);
        } else {
            *x = crew_first_above(a, r, t.value);
            *y = crew_pivot_pos(t.k, crew_chunk(s, p), s);
        }
    }
}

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
