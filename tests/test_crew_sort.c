/* CREW SORT with OpenMP. The keys are distinct, so the sorted output is
 * unique: it must equal seq_quicksort's position by position (which also
 * makes it sorted and a permutation of the input), and be in the buffer the
 * spec of crew_sort_omp says (a after an even number of rounds, tmp after an
 * odd one).
 *
 * For small inputs, every p = 1..33 (p > n for the small sizes, an odd
 * sequence left over in some round for every p that is not a power of two)
 * also has its trace checked (check_sort_trace.h). Both SEQUENTIAL MERGE
 * variants run every case. */
#include <omp.h>
#include <string.h>

#include "check.h"
#include "check_sort_trace.h"
#include "crew_sort_omp.h"
#include "gen.h"
#include "seq_merge.h"
#include "seq_sort.h"

#define MAX_P 33
/* Sizes up to this get every p in 1..MAX_P; larger ones get BIG_PS. */
#define SMALL_SIZE 1024

static const int BIG_PS[] = { 1, 2, 3, 7, 8, 24, 33 };

static SeqMergeFn *const VARIANTS[] = { seq_merge, seq_merge_branchy };
static const char *const VARIANT_NAMES[] = { "branchless", "branchy" };

static void try_p(const uint64_t *in, size_t n, int p, const uint64_t *want, Pattern pattern,
                  uint64_t *a, uint64_t *tmp)
{
    for (int vi = 0; vi < 2; vi++) {
        char what[128];
        snprintf(what, sizeof what, "p=%d %s %s n=%zu", p, VARIANT_NAMES[vi],
                 PATTERN_NAMES[pattern], n);
        const int rounds = crew_sort_rounds(p);

        memcpy(a, in, n * sizeof *a);
        memset(tmp, 0, n * sizeof *tmp);
        CrewSortOmpTimes times;
        const uint64_t *out = crew_sort_omp(a, tmp, n, p, VARIANTS[vi], &times, NULL);
        CHECK(out == (rounds % 2 ? tmp : a), "%s: result buffer", what);
        size_t diff = check_first_diff(out, want, n);
        CHECK(diff == n, "%s: first difference at %zu", what, diff);
        CHECK(times.rounds == rounds && times.local_ms >= 0 && times.total_ms >= times.local_ms,
              "%s: times", what);

        if (n <= SMALL_SIZE) {
            CrewSortTrace t;
            memcpy(a, in, n * sizeof *a);
            out = crew_sort_omp(a, tmp, n, p, VARIANTS[vi], NULL, &t);
            CHECK(check_first_diff(out, want, n) == n, "%s: traced run", what);
            check_sort_trace(&t, in, n, p, 0, want, what);
            crew_sort_trace_free(&t);
        }
    }
}

static void try_sort(size_t n, Pattern pattern, uint64_t *seed)
{
    uint64_t *in = xmalloc(n * sizeof *in), *want = xmalloc(n * sizeof *want);
    uint64_t *a = xmalloc(n * sizeof *a), *tmp = xmalloc(n * sizeof *tmp);
    gen_keys(in, n, pattern, 0, seed);
    memcpy(want, in, n * sizeof *want);
    seq_quicksort(want, n);

    if (n <= SMALL_SIZE) {
        for (int p = 1; p <= MAX_P; p++)
            try_p(in, n, p, want, pattern, a, tmp);
    } else {
        for (size_t k = 0; k < sizeof BIG_PS / sizeof *BIG_PS; k++)
            try_p(in, n, BIG_PS[k], want, pattern, a, tmp);
    }

    /* A team smaller than p: inside an active parallel region with nesting
     * off, the sort's region gets one thread, which runs every processor. */
    omp_set_max_active_levels(1);
#pragma omp parallel num_threads(2)
    {
#pragma omp single
        {
            memcpy(a, in, n * sizeof *a);
            const uint64_t *out = crew_sort_omp(a, tmp, n, 13, seq_merge, NULL, NULL);
            CHECK(check_first_diff(out, want, n) == n, "one thread for p=13, %s n=%zu",
                  PATTERN_NAMES[pattern], n);
        }
    }

    free(in);
    free(want);
    free(a);
    free(tmp);
}

int main(void)
{
    CHECK(crew_sort_rounds(1) == 0 && crew_sort_rounds(2) == 1 && crew_sort_rounds(3) == 2
              && crew_sort_rounds(4) == 2 && crew_sort_rounds(5) == 3
              && crew_sort_rounds(CREW_SORT_OMP_MAX_P) == CREW_SORT_OMP_MAX_ROUNDS,
          "ceil(log2 p)");

    uint64_t seed = 11;
    for (size_t i = 0; i < N_SIZES; i++)
        for (Pattern p = 0; p < N_PATTERNS; p++)
            try_sort(SIZES[i], p, &seed);

    if (failures) {
        fprintf(stderr, "test_crew_sort: %d failure(s)\n", failures);
        return EXIT_FAILURE;
    }
    puts("test_crew_sort: ok");
    return EXIT_SUCCESS;
}
