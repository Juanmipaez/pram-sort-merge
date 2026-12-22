#include <string.h>

#include "check.h"
#include "gen.h"
#include "seq_sort.h"

typedef enum { QUICKSORT, MERGESORT, QSORT, N_SORTS } Sort;

static const char *const SORT_NAMES[] = { "quicksort", "mergesort", "qsort" };

/* Sorts a copy of in[0..n) and compares it with the expected output. */
static void try_sort(Sort sort, const uint64_t *in, size_t n, const uint64_t *want,
                     const char *what)
{
    /* One guard key on each side catches writes out of bounds. */
    const uint64_t guard = 0x0123456789ABCDEFu;
    uint64_t *buf = xmalloc((n + 2) * sizeof *buf);
    uint64_t *tmp = xmalloc(n * sizeof *tmp);
    uint64_t *a = buf + 1;
    buf[0] = buf[n + 1] = guard;
    memcpy(a, in, n * sizeof *a);

    if (sort == QUICKSORT)
        seq_quicksort(a, n);
    else if (sort == MERGESORT)
        seq_mergesort(a, tmp, n);
    else
        seq_qsort(a, n);

    CHECK(check_sorted(a, n), "%s %s n=%zu", SORT_NAMES[sort], what, n);
    CHECK(check_hash(a, n) == check_hash(in, n), "%s %s n=%zu", SORT_NAMES[sort], what, n);
    CHECK(check_first_diff(a, want, n) == n, "%s %s n=%zu", SORT_NAMES[sort], what, n);
    CHECK(buf[0] == guard && buf[n + 1] == guard, "%s %s n=%zu", SORT_NAMES[sort], what, n);
    free(buf);
    free(tmp);
}

static void try_all(const uint64_t *in, size_t n, const char *what)
{
    uint64_t *want = xmalloc(n * sizeof *want);
    memcpy(want, in, n * sizeof *want);
    seq_qsort(want, n);
    for (Sort s = 0; s < N_SORTS; s++)
        try_sort(s, in, n, want, what);
    free(want);
}

/* The checkers must reject wrong outputs, or the tests above prove nothing. */
static void test_checkers(void)
{
    const uint64_t good[] = { 1, 2, 3, 4 };
    const uint64_t unsorted[] = { 1, 3, 2, 4 };
    const uint64_t changed[] = { 1, 1, 4, 4 };   /* sorted, same plain sum */

    CHECK(check_sorted(good, 4), "good");
    CHECK(!check_sorted(unsorted, 4), "unsorted");
    CHECK(check_hash(good, 4) == check_hash(unsorted, 4), "permutation");
    CHECK(check_hash(good, 4) != check_hash(changed, 4), "changed keys");
    CHECK(check_first_diff(good, good, 4) == 4, "equal");
    CHECK(check_first_diff(good, unsorted, 4) == 1, "different");
}

int main(void)
{
    test_checkers();

    uint64_t seed = 1;
    for (size_t k = 0; k < N_SIZES; k++) {
        size_t n = SIZES[k];
        uint64_t *in = xmalloc(n * sizeof *in);
        for (Pattern p = 0; p < N_PATTERNS; p++) {
            gen_keys(in, n, p, 0, &seed);
            try_all(in, n, PATTERN_NAMES[p]);
        }
        /* Repeated keys never come from real data, but +inf padding repeats. */
        for (size_t i = 0; i < n; i++)
            in[i] = rng(&seed) % 2 ? KEY_INF : 0;
        try_all(in, n, "two-keys");
        for (size_t i = 0; i < n; i++)
            in[i] = i < n / 2 ? i : n - i;
        try_all(in, n, "organ-pipe");
        free(in);
    }

    if (failures) {
        fprintf(stderr, "test_sort: %d failure(s)\n", failures);
        return EXIT_FAILURE;
    }
    puts("test_sort: ok");
    return EXIT_SUCCESS;
}
