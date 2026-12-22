/* CREW MERGE, following the spec in CLAUDE.md step by step.
 *
 * The small shared arrays (pivots, V, Q) are indexed from 1 so the code reads
 * like the course notes; a, b and c are ordinary 0-based C arrays, so the
 * 1-based position x of A is a[x - 1].
 *
 * Processor i is iteration i of each `omp for` loop below. With
 * schedule(static, 1) and a team of p threads, thread i-1 runs processor i;
 * if the runtime grants fewer threads, some thread runs several processors in
 * turn and the result is the same. The implicit barrier at the end of each
 * loop separates the PRAM steps.
 */
#include "crew_merge_omp.h"

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Smallest 1-based j with x < s[j-1], or n + 1 if there is none. */
static size_t first_above(const uint64_t *s, size_t n, uint64_t x)
{
    size_t lo = 0, hi = n;      /* the answer, minus 1, lies in [lo, hi] */
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (x < s[mid])
            hi = mid;
        else
            lo = mid + 1;
    }
    return lo + 1;
}

static void *xmalloc(size_t size)
{
    void *p = malloc(size ? size : 1);
    if (!p) {
        perror("malloc");
        exit(EXIT_FAILURE);
    }
    return p;
}

static size_t min_size(size_t x, size_t y)
{
    return x < y ? x : y;
}

void crew_merge_omp(const uint64_t *a, size_t r, const uint64_t *b, size_t s,
                    uint64_t *c, int p, SeqMergeFn *merge, CrewTrace *trace)
{
    int *thread = xmalloc((size_t)(p + 1) * sizeof *thread);

    if (r == 0 || s == 0) {
        /* The pivots a'_i = a[min(i ceil(r/p), r)] don't exist for an empty
         * list. Merging with an empty list is a copy, split into p chunks. */
        const uint64_t *from = r ? a : b;
        size_t n = r + s, chunk = (n + (size_t)p - 1) / (size_t)p;
#pragma omp parallel for num_threads(p) schedule(static, 1)
        for (int i = 1; i <= p; i++) {
            size_t lo = min_size((size_t)(i - 1) * chunk, n), hi = min_size(lo + chunk, n);
            memcpy(c + lo, from + lo, (hi - lo) * sizeof *c);
            thread[i] = omp_get_thread_num();
        }
        if (trace)
            *trace = (CrewTrace){ .p = p, .r = r, .s = s, .copy = 1, .thread = thread };
        else
            free(thread);
        return;
    }

    const size_t ca = (r + (size_t)p - 1) / (size_t)p;     /* ceil(r/p) */
    const size_t cb = (s + (size_t)p - 1) / (size_t)p;     /* ceil(s/p) */
    size_t *pa = xmalloc((size_t)p * sizeof *pa);      /* [1..p-1] */
    size_t *pb = xmalloc((size_t)p * sizeof *pb);
    uint64_t *ap = xmalloc((size_t)p * sizeof *ap);    /* A'[1..p-1] */
    uint64_t *bp = xmalloc((size_t)p * sizeof *bp);    /* B'[1..p-1] */
    CrewTriple *v = xmalloc((size_t)(2 * p - 1) * sizeof *v);  /* V[1..2p-2] */
    size_t *qx = xmalloc((size_t)(p + 2) * sizeof *qx);        /* [1..p+1] */
    size_t *qy = xmalloc((size_t)(p + 2) * sizeof *qy);
    qx[p + 1] = r + 1;
    qy[p + 1] = s + 1;

#pragma omp parallel num_threads(p)
    {
        /* Step 1: processor i (i < p) picks the pivots a'_i and b'_i. The
         * position is clamped to the end of the list when i ceil(r/p) > r. */
#pragma omp for schedule(static, 1)
        for (int i = 1; i <= p - 1; i++) {
            pa[i] = min_size((size_t)i * ca, r);
            pb[i] = min_size((size_t)i * cb, s);
            ap[i] = a[pa[i] - 1];
            bp[i] = b[pb[i] - 1];
        }

        /* Step 2: merge A' and B' into V by binary search. a'_i has i-1
         * pivots of A' and j-1 of B' before it, where j is the smallest index
         * with a'_i < b'_j (j = p if there is none), so it goes to V[i+j-1];
         * symmetrically for b'_i. Clamped pivots may repeat a value within A'
         * (or B'), but never across the two lists, so no slot is taken twice. */
#pragma omp for schedule(static, 1)
        for (int i = 1; i <= p - 1; i++) {
            size_t j = first_above(bp + 1, (size_t)p - 1, ap[i]);
            v[(size_t)i + j - 1] = (CrewTriple){ ap[i], i, 'A' };
            j = first_above(ap + 1, (size_t)p - 1, bp[i]);
            v[(size_t)i + j - 1] = (CrewTriple){ bp[i], i, 'B' };
        }

        /* Step 3.1: Q(1) = (1, 1); for i >= 2, Q(i) is where V[2i-2] splits
         * A and B. The pivot's own list starts at the pivot; the other list
         * starts at its first element above the pivot. */
#pragma omp for schedule(static, 1)
        for (int i = 1; i <= p; i++) {
            if (i == 1) {
                qx[1] = qy[1] = 1;
            } else {
                CrewTriple t = v[2 * i - 2];
                if (t.origin == 'A') {
                    qx[i] = pa[t.k];
                    qy[i] = first_above(b, s, t.value);
                } else {
                    qx[i] = first_above(a, r, t.value);
                    qy[i] = pb[t.k];
                }
            }
        }

        /* Step 3.2: processor i merges from a[x], b[y] into C from x+y-1 and
         * stops when the next elements of A and B are both >= V[2i]. Q(i+1)
         * counts the elements of A and of B below V[2i] (it is built from V[2i]
         * exactly as Q(i) is from V[2i-2]), so the stop point is Q(i+1), and
         * for the last processor Q(p+1) = (r+1, s+1), the ends of the lists.
         * The segment is therefore a SEQUENTIAL MERGE of a[x..x') with
         * b[y..y'), with both lengths known before it starts. */
#pragma omp for schedule(static, 1)
        for (int i = 1; i <= p; i++) {
            size_t x = qx[i], y = qy[i];
            merge(a + x - 1, qx[i + 1] - x, b + y - 1, qy[i + 1] - y, c + x + y - 2);
            thread[i] = omp_get_thread_num();
        }
    }

    free(ap);
    free(bp);
    if (trace) {
        *trace = (CrewTrace){ .p = p, .r = r, .s = s, .ca = ca, .cb = cb, .pa = pa, .pb = pb,
                              .v = v, .qx = qx, .qy = qy, .thread = thread };
    } else {
        free(pa);
        free(pb);
        free(v);
        free(qx);
        free(qy);
        free(thread);
    }
}

void crew_trace_free(CrewTrace *trace)
{
    free(trace->pa);
    free(trace->pb);
    free(trace->v);
    free(trace->qx);
    free(trace->qy);
    free(trace->thread);
    *trace = (CrewTrace){ 0 };
}
