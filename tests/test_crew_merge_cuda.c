/* CREW MERGE on the GPU against SEQUENTIAL MERGE (position by position) and
 * against the OpenMP version: with the same p, V and every Q(i) must be equal
 * (crew_merge_omp is itself checked against the course's example in
 * test_crew_merge.c). Skipped, without failing, if there is no CUDA device.
 *
 * The OpenMP reference runs on a single thread (no parallel region is active),
 * which runs all p processors in turn, as crew_merge_omp allows: a launch of
 * thousands of GPU threads would otherwise ask for as many OS threads. */
#include <omp.h>
#include <string.h>

#include "check.h"
#include "crew_merge_cuda.h"
#include "crew_merge_omp.h"
#include "gen.h"
#include "gpu.h"
#include "seq_merge.h"
#include "seq_sort.h"

/* Sizes up to this get every launch below; larger ones get the BIG ones. */
#define SMALL_SIZE 1024

typedef struct {
    int blocks, threads;
} Launch;

/* One block of p threads for a few p (test_crew_merge.c already covers every
 * p = 1..33 on the CPU), then several blocks (p = 8, 33, 64, 256, and 4096:
 * the course's 32 x 128), so neighbouring processors sit in different blocks. */
static const Launch SMALL[] = {
    { 1, 1 }, { 1, 2 }, { 1, 3 }, { 1, 5 }, { 1, 8 }, { 1, 17 }, { 1, 33 },
    { 2, 4 }, { 3, 11 }, { 2, 32 }, { 4, 64 }, { 32, 128 },
};
/* No small p here: one GPU thread merging 200 k keys takes milliseconds. */
static const Launch BIG[] = { { 3, 11 }, { 8, 32 }, { 32, 128 }, { 256, 256 } };

typedef enum { MIXED, A_FIRST, B_FIRST, N_LAYOUTS } Layout;

/* As in test_crew_merge.c. */
static void make_lists(uint64_t *a, size_t r, uint64_t *b, size_t s, Pattern pattern,
                       Layout layout, uint64_t *seed)
{
    gen_keys(a, r, pattern, 0, seed);
    gen_keys(b, s, pattern, (uint32_t)r, seed);
    if (layout != MIXED) {
        uint64_t *high = layout == A_FIRST ? b : a;
        for (size_t i = 0; i < r; i++)
            a[i] = key_pack(key_value(a[i]) / 2, key_index(a[i]));
        for (size_t i = 0; i < s; i++)
            b[i] = key_pack(key_value(b[i]) / 2, key_index(b[i]));
        for (size_t i = 0; i < (layout == A_FIRST ? s : r); i++)
            high[i] |= (uint64_t)1 << 63;
    }
    seq_qsort(a, r);
    seq_qsort(b, s);
}

/* The GPU's trace equals the OpenMP one (V, Q, pivots), thread mapping aside. */
static void compare_traces(const CrewTrace *g, const CrewTrace *o, const char *what)
{
    CHECK(g->p == o->p && g->copy == o->copy, "%s", what);
    if (g->copy || o->copy)
        return;
    int p = g->p;
    CHECK(g->ca == o->ca && g->cb == o->cb, "%s", what);
    for (int i = 1; i <= p - 1; i++)
        CHECK(g->pa[i] == o->pa[i] && g->pb[i] == o->pb[i], "%s i=%d", what, i);
    for (int k = 1; k <= 2 * p - 2; k++)
        CHECK(g->v[k].value == o->v[k].value && g->v[k].k == o->v[k].k
                  && g->v[k].origin == o->v[k].origin,
              "%s V[%d]", what, k);
    for (int i = 1; i <= p + 1; i++)
        CHECK(g->qx[i] == o->qx[i] && g->qy[i] == o->qy[i], "%s Q(%d) = (%zu, %zu), want (%zu, %zu)",
              what, i, g->qx[i], g->qy[i], o->qx[i], o->qy[i]);
}

static void try_merge(size_t r, size_t s, Pattern pattern, Layout layout, uint64_t *seed)
{
    uint64_t *a = xmalloc(r * sizeof *a), *b = xmalloc(s * sizeof *b);
    uint64_t *c = xmalloc((r + s) * sizeof *c);
    uint64_t *want = xmalloc((r + s) * sizeof *want), *c_omp = xmalloc((r + s) * sizeof *c_omp);
    make_lists(a, r, b, s, pattern, layout, seed);
    seq_merge(a, r, b, s, want);
    CrewCuda *g = crew_cuda_create(r, s);

    int small = r <= SMALL_SIZE && s <= SMALL_SIZE;
    const Launch *launches = small ? SMALL : BIG;
    size_t n_launches = small ? sizeof SMALL / sizeof *SMALL : sizeof BIG / sizeof *BIG;
    for (size_t li = 0; li < n_launches; li++) {
        Launch L = launches[li];
        char what[160];
        snprintf(what, sizeof what, "%dx%d %s layout=%d r=%zu s=%zu", L.blocks, L.threads,
                 PATTERN_NAMES[pattern], layout, r, s);
        memset(c, 0, (r + s) * sizeof *c);
        CrewTrace tg, to;
        crew_cuda_merge(g, a, b, c, L.blocks, L.threads, NULL, &tg);
        CHECK(check_first_diff(c, want, r + s) == r + s, "%s", what);
        crew_merge_omp(a, r, b, s, c_omp, L.blocks * L.threads, seq_merge, &to);
        compare_traces(&tg, &to, what);
        crew_trace_free(&tg);
        crew_trace_free(&to);
    }

    crew_cuda_destroy(g);
    free(a);
    free(b);
    free(c);
    free(want);
    free(c_omp);
}

int main(void)
{
    if (!gpu_available()) {
        puts("test_crew_merge_cuda: skipped (no CUDA device)");
        return EXIT_SUCCESS;
    }
    omp_set_max_active_levels(0);
    uint64_t seed = 5;
    for (size_t i = 0; i < N_SIZES; i++)
        for (size_t j = 0; j < N_SIZES; j++)
            for (Pattern p = 0; p < N_PATTERNS; p++)
                for (Layout l = 0; l < N_LAYOUTS; l++)
                    try_merge(SIZES[i], SIZES[j], p, l, &seed);

    if (failures) {
        fprintf(stderr, "test_crew_merge_cuda: %d failure(s)\n", failures);
        return EXIT_FAILURE;
    }
    puts("test_crew_merge_cuda: ok");
    return EXIT_SUCCESS;
}
