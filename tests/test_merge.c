#include <string.h>

#include "check.h"
#include "gen.h"
#include "seq_merge.h"
#include "seq_sort.h"

/* How the values of A and B relate to each other. */
typedef enum { MIXED, A_FIRST, B_FIRST, N_LAYOUTS } Layout;

static void try_merge(size_t r, size_t s, Pattern pattern, Layout layout, uint64_t *seed)
{
    const uint64_t guard = 0x0123456789ABCDEFu;
    uint64_t *a = xmalloc(r * sizeof *a), *b = xmalloc(s * sizeof *b);
    uint64_t *want = xmalloc((r + s) * sizeof *want);
    uint64_t *buf = xmalloc((r + s + 2) * sizeof *buf);
    uint64_t *c = buf + 1;
    buf[0] = buf[r + s + 1] = guard;

    /* B's indices continue after A's, so all keys are distinct. */
    gen_keys(a, r, pattern, 0, seed);
    gen_keys(b, s, pattern, (uint32_t)r, seed);
    if (layout != MIXED) {
        /* Halve the values and lift one list above the other. */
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

    /* The reference is a sort of the concatenation. */
    memcpy(want, a, r * sizeof *a);
    memcpy(want + r, b, s * sizeof *b);
    seq_qsort(want, r + s);

    for (int branchy = 0; branchy < 2; branchy++) {
        memset(c, 0, (r + s) * sizeof *c);
        (branchy ? seq_merge_branchy : seq_merge)(a, r, b, s, c);
        CHECK(check_first_diff(c, want, r + s) == r + s, "branchy=%d %s layout=%d r=%zu s=%zu",
              branchy, PATTERN_NAMES[pattern], layout, r, s);
        CHECK(buf[0] == guard && buf[r + s + 1] == guard, "branchy=%d r=%zu s=%zu", branchy, r, s);
    }

    free(a);
    free(b);
    free(want);
    free(buf);
}

int main(void)
{
    uint64_t seed = 2;
    for (size_t i = 0; i < N_SIZES; i++)
        for (size_t j = 0; j < N_SIZES; j++)
            for (Pattern p = 0; p < N_PATTERNS; p++)
                for (Layout l = 0; l < N_LAYOUTS; l++)
                    try_merge(SIZES[i], SIZES[j], p, l, &seed);

    if (failures) {
        fprintf(stderr, "test_merge: %d failure(s)\n", failures);
        return EXIT_FAILURE;
    }
    puts("test_merge: ok");
    return EXIT_SUCCESS;
}
