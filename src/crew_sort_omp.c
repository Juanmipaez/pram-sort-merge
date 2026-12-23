/* CREW SORT with OpenMP, following the spec in CLAUDE.md.
 *
 * Processor t (0-based; the merges number their processors from 1) is
 * iteration t of each `omp for` loop below. With schedule(static, 1) and a
 * team of p threads, thread t runs processor t in every loop; if the runtime
 * grants fewer threads, some thread runs several processors in turn and the
 * result is the same. The whole sort is one parallel region, and the implicit
 * barrier at the end of each loop separates the PRAM steps:
 *
 *   local sort: processor t sorts its chunk with QUICKSORT (chunks clamped to
 *          n, see crew_chunk_start).
 *   then for each round, w = 1, 2, 4, ... < p (sequences of w processors):
 *     pivots: the processors are in groups [g, g + 2w); the first w made
 *          sequence A and the rest made B. Processor i of a group (from 1)
 *          places its pivots in the group's V (crew_place_pivots).
 *     merges: each processor writes its segment of the merged pair to the
 *          other buffer (crew_q gives where it starts and stops). A group with
 *          no B (its A is the last sequence and has no partner) copies its
 *          keys unchanged, each processor its own chunk.
 *   The buffers swap after each round (ping-pong).
 *
 * This is the GPU version (crew_sort_cuda.cu) with kernel boundaries replaced
 * by barriers. A group of np processors uses V[1..2np-2] starting at entry 2g
 * of one shared array, so groups never overlap.
 */
#include "crew_sort_omp.h"

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "seq_sort.h"

static void *xmalloc(size_t size)
{
    void *p = malloc(size ? size : 1);
    if (!p) {
        perror("malloc");
        exit(EXIT_FAILURE);
    }
    return p;
}

/* What processor t does in the merge step of the round with sequences of w
 * processors: src -> dst. Writes Q(i) to qx[first + i], qy[first + i] if qx
 * is not NULL (for a trace). */
static void merge_step(int t, int w, int p, const uint64_t *src, uint64_t *dst, size_t m,
                       size_t n, const CrewTriple *v, SeqMergeFn *merge, size_t *qx,
                       size_t *qy)
{
    CrewGroup g = crew_group_of(t, w, p, src, m, n);
    if (g.mid >= p) {
        /* No partner: the sequence passes unchanged. */
        size_t lo = crew_chunk_start(t, m, n), hi = crew_chunk_start(t + 1, m, n);
        memcpy(dst + lo, src + lo, (hi - lo) * sizeof *dst);
        return;
    }
    uint64_t *c = dst + g.out;
    if (g.r == 0 || g.s == 0) {
        /* No pivots: merging is a copy of the other list, in np chunks. */
        const uint64_t *from = g.r ? g.a : g.b;
        size_t len = g.r + g.s, chunk = crew_chunk(len, g.np);
        size_t lo = crew_chunk_start(g.i - 1, chunk, len), hi = crew_chunk_start(g.i, chunk, len);
        memcpy(c + lo, from + lo, (hi - lo) * sizeof *c);
        return;
    }
    const CrewTriple *gv = v + 2 * (size_t)g.first;
    size_t x0, y0, x1, y1;
    crew_q(g.i, g.np, gv, g.a, g.r, g.b, g.s, &x0, &y0);
    crew_q(g.i + 1, g.np, gv, g.a, g.r, g.b, g.s, &x1, &y1);
    if (qx) {
        qx[g.first + g.i] = x0;
        qy[g.first + g.i] = y0;
    }
    merge(g.a + x0 - 1, x1 - x0, g.b + y0 - 1, y1 - y0, c + x0 + y0 - 2);
}

uint64_t *crew_sort_omp(uint64_t *a, uint64_t *tmp, size_t n, int p, SeqMergeFn *merge,
                        CrewSortOmpTimes *times, CrewSortTrace *trace)
{
    if (p < 1 || p > CREW_SORT_OMP_MAX_P) {
        fprintf(stderr, "crew_sort_omp: p = %d is outside 1..%d\n", p, CREW_SORT_OMP_MAX_P);
        exit(EXIT_FAILURE);
    }
    const int rounds = crew_sort_rounds(p);
    const size_t m = crew_chunk(n, p);
    CrewTriple *v = xmalloc((size_t)(2 * p) * sizeof *v);
    size_t *qx = trace ? xmalloc((size_t)(p + 1) * sizeof *qx) : NULL;
    size_t *qy = trace ? xmalloc((size_t)(p + 1) * sizeof *qy) : NULL;
    uint64_t *buf[2] = { a, tmp };
    /* Start, after the local sort, two per round, end. */
    double stamp[3 + 2 * CREW_SORT_OMP_MAX_ROUNDS];
    if (trace)
        crew_sort_trace_start(trace, a, n, m, p, 0, rounds);

    stamp[0] = omp_get_wtime();
#pragma omp parallel num_threads(p)
    {
#pragma omp for schedule(static, 1)
        for (int t = 0; t < p; t++) {
            size_t lo = crew_chunk_start(t, m, n), hi = crew_chunk_start(t + 1, m, n);
            seq_quicksort(a + lo, hi - lo);
            if (trace)
                trace->thread[t] = omp_get_thread_num();
        }
#pragma omp masked
        stamp[1] = omp_get_wtime();
        if (trace) {
#pragma omp single
            memcpy(trace->local, a, n * sizeof *a);
        }

        int cur = 0;   /* every thread keeps its own copy, all in step */
        for (int u = 0, w = 1; u < rounds; u++, w *= 2) {
            const uint64_t *src = buf[cur];
            uint64_t *dst = buf[1 - cur];
#pragma omp for schedule(static, 1)
            for (int t = 0; t < p; t++) {
                CrewGroup g = crew_group_of(t, w, p, src, m, n);
                if (g.mid < p && g.r > 0 && g.s > 0 && g.i <= g.np - 1)
                    crew_place_pivots(g.a, g.r, g.b, g.s, g.np, g.i, v + 2 * (size_t)g.first);
            }
#pragma omp masked
            stamp[2 + 2 * u] = omp_get_wtime();
#pragma omp for schedule(static, 1)
            for (int t = 0; t < p; t++)
                merge_step(t, w, p, src, dst, m, n, v, merge, qx, qy);
#pragma omp masked
            stamp[3 + 2 * u] = omp_get_wtime();
            if (trace) {
#pragma omp single
                crew_sort_trace_round(trace, u, dst, v, qx, qy);
            }
            cur = 1 - cur;
        }
    }
    stamp[2 + 2 * rounds] = omp_get_wtime();

    free(v);
    free(qx);
    free(qy);
    if (times) {
        memset(times, 0, sizeof *times);
        times->rounds = rounds;
        times->local_ms = (stamp[1] - stamp[0]) * 1e3;
        for (int u = 0; u < rounds; u++) {
            times->v_ms[u] = (stamp[2 + 2 * u] - stamp[1 + 2 * u]) * 1e3;
            times->merge_ms[u] = (stamp[3 + 2 * u] - stamp[2 + 2 * u]) * 1e3;
        }
        times->total_ms = (stamp[2 + 2 * rounds] - stamp[0]) * 1e3;
    }
    return buf[rounds % 2];
}
