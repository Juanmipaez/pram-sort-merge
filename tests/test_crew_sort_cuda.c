/* CREW SORT on the GPU. The keys are distinct, so the sorted output is unique:
 * it must equal seq_quicksort's position by position (which also makes it
 * sorted and a permutation of the input).
 *
 * For small inputs the trace is checked too: every chunk is sorted, the
 * groups of every round are the ones the spec gives, each merge's output is
 * SEQUENTIAL MERGE of its two sequences, and its pivots, V and Q(i) equal
 * those of crew_merge_omp on the same sequences with the same p.
 *
 * Skipped, without failing, if there is no CUDA device. crew_merge_omp runs
 * on a single thread, as in test_crew_merge_cuda.c. */
#include <omp.h>
#include <string.h>

#include "check.h"
#include "compare_traces.h"
#include "crew_merge_omp.h"
#include "crew_sort_cuda.h"
#include "gen.h"
#include "gpu.h"
#include "seq_merge.h"
#include "seq_sort.h"

/* Sizes up to this get every launch below; larger ones get the BIG ones. */
#define SMALL_SIZE 1024

typedef struct {
    int blocks, threads;
} Launch;

/* p = 1..33 in one block (p > n for the small sizes, an odd sequence left
 * over in some round for every p that is not a power of two), then several
 * blocks, so that the processors of one merge sit in different blocks. */
static Launch SMALL[33 + 6];
static size_t n_small;
static const Launch SEVERAL[] = { { 2, 3 }, { 3, 11 }, { 2, 32 }, { 5, 7 }, { 4, 64 },
                                  { 32, 128 } };
/* No small p here: one GPU thread sorting 100 k keys takes a long time. */
static const Launch BIG[] = { { 3, 11 }, { 8, 32 }, { 32, 128 }, { 100, 100 }, { 256, 256 } };

static size_t min_size(size_t x, size_t y)
{
    return x < y ? x : y;
}

/* Checks a trace of sorting in[0..n) with p processors, launched as what. */
static void check_trace(const CrewSortTrace *t, const uint64_t *in, size_t n, int p,
                        int threads, const uint64_t *want, const char *what)
{
    CHECK(t->n == n && t->p == p && t->block_dim == threads
              && t->m == (n + (size_t)p - 1) / (size_t)p && t->rounds == crew_sort_rounds(p),
          "%s: header", what);
    if (t->n != n || t->p != p || t->m != (n + (size_t)p - 1) / (size_t)p)
        return;
    const size_t m = t->m;
    CHECK(check_first_diff(t->input, in, n) == n, "%s: input", what);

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
                CHECK(g->merge.thread[i] == first + i - 1, "%s: thread of %d", gwhat, i);
            crew_trace_free(&want_t);
        }
    }
    const uint64_t *sorted = t->rounds ? t->round[t->rounds - 1].out : t->local;
    CHECK(check_first_diff(sorted, want, n) == n, "%s: last round", what);
    free(c);
}

static void try_sort(size_t n, Pattern pattern, uint64_t *seed)
{
    uint64_t *in = xmalloc(n * sizeof *in), *out = xmalloc(n * sizeof *out);
    uint64_t *want = xmalloc(n * sizeof *want);
    gen_keys(in, n, pattern, 0, seed);
    memcpy(want, in, n * sizeof *want);
    seq_quicksort(want, n);
    CrewSortCuda *g = crew_sort_cuda_create(n);

    int small = n <= SMALL_SIZE;
    const Launch *launches = small ? SMALL : BIG;
    size_t n_launches = small ? n_small : sizeof BIG / sizeof *BIG;
    for (size_t li = 0; li < n_launches; li++) {
        Launch L = launches[li];
        memset(out, 0, n * sizeof *out);
        crew_sort_cuda_sort(g, in, out, L.blocks, L.threads, NULL, NULL);
        size_t diff = check_first_diff(out, want, n);
        char what[128];
        snprintf(what, sizeof what, "%dx%d %s n=%zu", L.blocks, L.threads,
                 PATTERN_NAMES[pattern], n);
        CHECK(diff == n, "%s: first difference at %zu", what, diff);

        if (small) {
            CrewSortTrace t;
            memset(out, 0, n * sizeof *out);
            crew_sort_cuda_sort(g, in, out, L.blocks, L.threads, NULL, &t);
            CHECK(check_first_diff(out, want, n) == n, "%s: traced run", what);
            check_trace(&t, in, n, L.blocks * L.threads, L.threads, want, what);
            crew_sort_trace_free(&t);
        }
    }

    /* in and out may be the same buffer. */
    if (n > 0) {
        memcpy(out, in, n * sizeof *out);
        crew_sort_cuda_sort(g, out, out, 3, 11, NULL, NULL);
        CHECK(check_first_diff(out, want, n) == n, "in place, %s n=%zu", PATTERN_NAMES[pattern],
              n);
    }

    crew_sort_cuda_destroy(g);
    free(in);
    free(out);
    free(want);
}

int main(void)
{
    if (!gpu_available()) {
        puts("test_crew_sort_cuda: skipped (no CUDA device)");
        return EXIT_SUCCESS;
    }
    omp_set_max_active_levels(0);
    for (int p = 1; p <= 33; p++)
        SMALL[n_small++] = (Launch){ 1, p };
    for (size_t k = 0; k < sizeof SEVERAL / sizeof *SEVERAL; k++)
        SMALL[n_small++] = SEVERAL[k];

    CHECK(crew_sort_rounds(1) == 0 && crew_sort_rounds(2) == 1 && crew_sort_rounds(3) == 2
              && crew_sort_rounds(4) == 2 && crew_sort_rounds(5) == 3
              && crew_sort_rounds(4096) == 12 && crew_sort_rounds(4097) == 13
              && crew_sort_rounds(CREW_SORT_MAX_P) == 24,
          "ceil(log2 p)");

    uint64_t seed = 7;
    for (size_t i = 0; i < N_SIZES; i++)
        for (Pattern p = 0; p < N_PATTERNS; p++)
            try_sort(SIZES[i], p, &seed);

    if (failures) {
        fprintf(stderr, "test_crew_sort_cuda: %d failure(s)\n", failures);
        return EXIT_FAILURE;
    }
    puts("test_crew_sort_cuda: ok");
    return EXIT_SUCCESS;
}
