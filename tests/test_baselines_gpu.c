/* The library GPU sorts (baselines_gpu.h). The keys are distinct, so the sorted
 * output is unique: every library must give seq_quicksort's, position by
 * position. Also: in and out the same buffer, n smaller than the create size,
 * and repeated calls on one GpuLibSort (Thrust's cached scratch block).
 *
 * Skipped, without failing, if there is no CUDA device. */
#include <string.h>

#include "baselines_gpu.h"
#include "check.h"
#include "gen.h"
#include "gpu.h"
#include "seq_sort.h"

/* Past the sizes in gen.h: radix sort's multi-tile paths. */
#define BIG_N ((size_t)(1 << 21) + 7)

static void try_sort(size_t n, Pattern pattern, uint64_t *seed)
{
    uint64_t *in = xmalloc(n * sizeof *in), *out = xmalloc(n * sizeof *out);
    uint64_t *want = xmalloc(n * sizeof *want);
    gen_keys(in, n, pattern, 0, seed);
    memcpy(want, in, n * sizeof *want);
    seq_quicksort(want, n);
    GpuLibSort *g = gpu_lib_sort_create(n + 5);   /* n is below the capacity */

    for (int rep = 0; rep < 2; rep++)
        for (int kind = 0; kind < GPU_LIB_N; kind++) {
            memset(out, 0, n * sizeof *out);
            gpu_lib_sort(g, in, out, n, (GpuLibSortKind)kind, NULL);
            size_t diff = check_first_diff(out, want, n);
            CHECK(diff == n, "%s %s n=%zu call %d: first difference at %zu",
                  GPU_LIB_NAMES[kind], PATTERN_NAMES[pattern], n, rep + 1, diff);
        }

    /* in and out may be the same buffer. */
    for (int kind = 0; kind < GPU_LIB_N; kind++) {
        memcpy(out, in, n * sizeof *out);
        GpuLibSortTimes t;
        gpu_lib_sort(g, out, out, n, (GpuLibSortKind)kind, &t);
        CHECK(check_first_diff(out, want, n) == n, "in place, %s %s n=%zu",
              GPU_LIB_NAMES[kind], PATTERN_NAMES[pattern], n);
        CHECK(t.h2d_ms >= 0 && t.sort_ms >= 0 && t.d2h_ms >= 0 && t.total_ms >= t.sort_ms,
              "times %s n=%zu", GPU_LIB_NAMES[kind], n);
    }

    gpu_lib_sort_destroy(g);
    free(in);
    free(out);
    free(want);
}

int main(void)
{
    if (!gpu_available()) {
        puts("test_baselines_gpu: skipped (no CUDA device)");
        return EXIT_SUCCESS;
    }
    uint64_t seed = 11;
    for (size_t i = 0; i < N_SIZES; i++)
        for (Pattern p = 0; p < N_PATTERNS; p++)
            try_sort(SIZES[i], p, &seed);
    for (Pattern p = 0; p < N_PATTERNS; p++)
        try_sort(BIG_N, p, &seed);

    if (failures) {
        fprintf(stderr, "test_baselines_gpu: %d failure(s)\n", failures);
        return EXIT_FAILURE;
    }
    puts("test_baselines_gpu: ok");
    return EXIT_SUCCESS;
}
