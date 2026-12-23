/* CREW SORT on the GPU. The keys are distinct, so the sorted output is unique:
 * it must equal seq_quicksort's position by position (which also makes it
 * sorted and a permutation of the input).
 *
 * Every variant (crew_sort_cuda.h) runs the same CREW SORT, so each one must
 * give that output and pass the same trace check, the in-block rounds of
 * block and shared included. For small inputs the trace is checked too
 * (check_sort_trace.h).
 *
 * Skipped, without failing, if there is no CUDA device. crew_merge_omp runs
 * on a single thread, as in test_crew_merge_cuda.c. */
#include <omp.h>
#include <string.h>

#include "check.h"
#include "check_sort_trace.h"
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
    for (size_t li = 0; li < n_launches * CREW_SORT_N_VARIANTS; li++) {
        Launch L = launches[li / CREW_SORT_N_VARIANTS];
        CrewSortVariant var = (CrewSortVariant)(li % CREW_SORT_N_VARIANTS);
        char what[128], why[256];
        snprintf(what, sizeof what, "%s %dx%d %s n=%zu", CREW_SORT_VARIANT_NAMES[var], L.blocks,
                 L.threads, PATTERN_NAMES[pattern], n);
        if (!crew_sort_cuda_supported(g, L.blocks, L.threads, var, why, sizeof why))
            continue;   /* SHARED with too many keys per block */
        memset(out, 0, n * sizeof *out);
        crew_sort_cuda_sort(g, in, out, L.blocks, L.threads, var, NULL, NULL);
        size_t diff = check_first_diff(out, want, n);
        CHECK(diff == n, "%s: first difference at %zu", what, diff);

        if (small) {
            CrewSortTrace t;
            memset(out, 0, n * sizeof *out);
            crew_sort_cuda_sort(g, in, out, L.blocks, L.threads, var, NULL, &t);
            CHECK(check_first_diff(out, want, n) == n, "%s: traced run", what);
            check_sort_trace(&t, in, n, L.blocks * L.threads, L.threads, want, what);
            crew_sort_trace_free(&t);
        }
    }

    /* in and out may be the same buffer. */
    if (n > 0) {
        memcpy(out, in, n * sizeof *out);
        crew_sort_cuda_sort(g, out, out, 3, 11, CREW_SORT_V0, NULL, NULL);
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
    CHECK(crew_sort_cuda_block_rounds(CREW_SORT_V0, 4096, 128) == 0
              && crew_sort_cuda_block_rounds(CREW_SORT_NET, 4096, 128) == 0
              && crew_sort_cuda_block_rounds(CREW_SORT_BLOCK, 4096, 128) == 7
              && crew_sort_cuda_block_rounds(CREW_SORT_SHARED, 4096, 128) == 7
              && crew_sort_cuda_block_rounds(CREW_SORT_SHARED, 33, 11) == 0
              && crew_sort_cuda_block_rounds(CREW_SORT_SHARED, 12, 12) == 2
              && crew_sort_cuda_block_rounds(CREW_SORT_SHARED, 16, 16) == 4
              && crew_sort_cuda_block_rounds(CREW_SORT_SHARED_NET, 5, 5) == 0,
          "in-block rounds");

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
