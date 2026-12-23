/* Checks a CREW SORT trace (crew_sort_trace.h) against the spec, for both the
 * OpenMP and the CUDA sort: every chunk is sorted, the groups of every round
 * are the ones the spec gives, each merge's output is SEQUENTIAL MERGE of its
 * two sequences, and its pivots, V and Q(i) equal those of crew_merge_omp on
 * the same sequences with the same p. */
#ifndef TEST_CHECK_SORT_TRACE_H
#define TEST_CHECK_SORT_TRACE_H

#include <string.h>

#include "check.h"
#include "compare_traces.h"
#include "crew_common.h"
#include "crew_merge_omp.h"
#include "crew_sort_trace.h"
#include "gen.h"
#include "seq_merge.h"
#include "seq_sort.h"

static size_t min_size(size_t x, size_t y)
{
    return x < y ? x : y;
}

/* Checks a trace of sorting in[0..n) with p processors into want[0..n).
 * block_dim: CUDA threads per block, or 0 for OpenMP. */
static void check_sort_trace(const CrewSortTrace *t, const uint64_t *in, size_t n, int p,
                             int block_dim, const uint64_t *want, const char *what)
{
    CHECK(t->n == n && t->p == p && t->block_dim == block_dim
              && t->m == (n + (size_t)p - 1) / (size_t)p && t->rounds == crew_sort_rounds(p),
          "%s: header", what);
    if (t->n != n || t->p != p || t->m != (n + (size_t)p - 1) / (size_t)p)
        return;
    const size_t m = t->m;
    CHECK(check_first_diff(t->input, in, n) == n, "%s: input", what);
    /* CUDA: processor t is global thread t. OpenMP: with schedule(static, 1)
     * and a full team, thread t too (the runtime may grant fewer threads, but
     * the tests run with nothing limiting them). */
    for (int proc = 0; proc < p; proc++)
        CHECK(t->thread[proc] == proc, "%s: thread of P%d is %d", what, proc + 1,
              t->thread[proc]);

    /* Step 1: every chunk is its own keys, sorted. */
    uint64_t *chunk = xmalloc(n * sizeof *chunk);
    memcpy(chunk, in, n * sizeof *chunk);
    for (int proc = 0; proc < p; proc++) {
        size_t lo = min_size((size_t)proc * m, n), hi = min_size(lo + m, n);
        seq_quicksort(chunk + lo, hi - lo);
    }
    CHECK(check_first_diff(t->local, chunk, n) == n, "%s: local sort", what);
    free(chunk);

    uint64_t *c = xmalloc(n * sizeof *c);
    for (int u = 0; u < t->rounds; u++) {
        const CrewSortRound *rd = &t->round[u];
        const uint64_t *src = u ? t->round[u - 1].out : t->local;
        const int w = 1 << u;
        CHECK(rd->w == w && rd->n_groups == (p + 2 * w - 1) / (2 * w), "%s: round %d", what,
              u + 1);
        if (rd->w != w || rd->n_groups != (p + 2 * w - 1) / (2 * w))
            continue;
        for (int k = 0; k < rd->n_groups; k++) {
            const CrewSortGroup *g = &rd->group[k];
            char gwhat[256];
            snprintf(gwhat, sizeof gwhat, "%s: round %d group %d", what, u + 1, k);
            int first = k * 2 * w, mid = first + w < p ? first + w : p,
                end = first + 2 * w < p ? first + 2 * w : p;
            CHECK(g->first == first && g->mid == mid && g->end == end
                      && g->leftover == (mid == p) && g->lo == min_size((size_t)first * m, n)
                      && g->split == min_size((size_t)mid * m, n)
                      && g->hi == min_size((size_t)end * m, n),
                  "%s: bounds", gwhat);
            size_t r = g->split - g->lo, s = g->hi - g->split;
            seq_merge(src + g->lo, r, src + g->split, s, c);
            CHECK(check_first_diff(rd->out + g->lo, c, r + s) == r + s, "%s: output", gwhat);
            if (g->leftover)
                continue;
            CrewTrace want_t;
            crew_merge_omp(src + g->lo, r, src + g->split, s, c, end - first, seq_merge,
                           &want_t);
            compare_traces(&g->merge, &want_t, gwhat);
            for (int i = 1; i <= g->merge.p; i++)
                CHECK(g->merge.thread[i] == t->thread[first + i - 1]
                          && g->merge.block_dim == block_dim,
                      "%s: thread of %d", gwhat, i);
            crew_trace_free(&want_t);
        }
    }
    const uint64_t *sorted = t->rounds ? t->round[t->rounds - 1].out : t->local;
    CHECK(check_first_diff(sorted, want, n) == n, "%s: last round", what);
    free(c);
}

#endif
