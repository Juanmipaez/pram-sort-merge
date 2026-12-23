/* The index arithmetic of CREW MERGE and CREW SORT that the OpenMP and CUDA
 * versions share: where the pivots are, where each one goes in V, Q(i), and
 * which merge each processor of a CREW SORT round belongs to. The specs are in
 * CLAUDE.md ("Algorithm spec: CREW MERGE" and "... CREW SORT").
 *
 * Plain C that nvcc also compiles: under nvcc every function is
 * __host__ __device__, so kernels and host code call the same ones. All of
 * them are static inline, so each file that includes this gets its own copy.
 *
 * As in crew_merge_omp.c, the small arrays of one merge (V, Q) are indexed
 * from 1 so the code reads like the notes, and the 1-based position x of A is
 * a[x - 1].
 *
 * What one processor does in CREW MERGE, with no barrier needed between the
 * steps it is given here as one function:
 *
 *   - crew_place_pivots (steps 1 and 2, processors 1..p-1): the pivots are
 *     keys of A and B at known positions, so the binary search reads
 *     b'_j = b[min(j ceil(s/p), s)] straight from B, without a pivot array.
 *   - crew_q (step 3, processors 1..p): processor i merges until both next
 *     keys are >= V[2i]. That stop point is Q(i+1) (see crew_merge_omp.c), and
 *     processor i computes it from V[2i] itself: a concurrent read of V.
 *
 * So one merge needs a single barrier, between placing the pivots and
 * merging. */
#ifndef CREW_COMMON_H
#define CREW_COMMON_H

#include <stddef.h>
#include <stdint.h>

#include "crew_trace.h"

#ifdef __CUDACC__
#define CREW_HD __host__ __device__
#else
#define CREW_HD
#endif

/* ---- CREW MERGE ---- */

/* ceil(len / p): the spacing of the pivots of a list of len keys. */
CREW_HD static inline size_t crew_chunk(size_t len, int p)
{
    return (len + (size_t)p - 1) / (size_t)p;
}

/* Position (1-based) of the j-th pivot of a list of len keys split into
 * chunks of `chunk`: j ceil(len/p), clamped to len. */
CREW_HD static inline size_t crew_pivot_pos(int j, size_t chunk, size_t len)
{
    size_t x = (size_t)j * chunk;
    return x < len ? x : len;
}

/* Smallest 1-based j with x < list[j-1], or n + 1 if there is none. */
CREW_HD static inline size_t crew_first_above(const uint64_t *list, size_t n, uint64_t x)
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
CREW_HD static inline int crew_first_above_pivot(const uint64_t *list, size_t len,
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
CREW_HD static inline void crew_place_pivots(const uint64_t *a, size_t r, const uint64_t *b,
                                             size_t s, int p, int i, CrewTriple *v)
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
CREW_HD static inline void crew_q(int i, int p, const CrewTriple *v, const uint64_t *a,
                                  size_t r, const uint64_t *b, size_t s, size_t *x, size_t *y)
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

/* ---- CREW SORT ---- */

/* ceil(log2 p) for p >= 1: the number of merge rounds. */
CREW_HD static inline int crew_sort_rounds(int p)
{
    int rounds = 0;
    for (long long w = 1; w < p; w *= 2)
        rounds++;
    return rounds;
}

/* Start of processor t's chunk (0-based t, chunks of m keys), clamped to n.
 * Processors [t0, t1) own keys [crew_chunk_start(t0), crew_chunk_start(t1)):
 * the last chunks are shorter or empty instead of padded with +inf keys, which
 * would be equal keys, and CREW MERGE assumes distinct ones. */
CREW_HD static inline size_t crew_chunk_start(int t, size_t m, size_t n)
{
    size_t x = (size_t)t * m;
    return x < n ? x : n;
}

/* Processor t's merge in the round that merges sequences of w processors in
 * pairs: the sequence made by processors [first, mid) (A) with the one made by
 * [mid, end) (B). mid >= p: A is the last sequence and has no partner. */
typedef struct {
    int first, mid, end;
    int np;     /* processors in the merge */
    int i;      /* t is processor i of the merge, from 1 */
    const uint64_t *a, *b;
    size_t r, s;
    size_t out; /* where the merged pair starts */
} CrewGroup;

CREW_HD static inline CrewGroup crew_group_of(int t, int w, int p, const uint64_t *src,
                                              size_t m, size_t n)
{
    CrewGroup g;
    g.first = t / (2 * w) * (2 * w);
    g.mid = g.first + w < p ? g.first + w : p;
    g.end = g.first + 2 * w < p ? g.first + 2 * w : p;
    g.np = g.end - g.first;
    g.i = t - g.first + 1;
    size_t k0 = crew_chunk_start(g.first, m, n), k1 = crew_chunk_start(g.mid, m, n),
           k2 = crew_chunk_start(g.end, m, n);
    g.a = src + k0;
    g.r = k1 - k0;
    g.b = src + k1;
    g.s = k2 - k1;
    g.out = k0;
    return g;
}

#endif
