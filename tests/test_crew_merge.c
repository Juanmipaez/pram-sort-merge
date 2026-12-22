#include <string.h>

#include "check.h"
#include "crew_merge_omp.h"
#include "gen.h"
#include "seq_merge.h"
#include "seq_sort.h"

#define MAX_P 33
/* Sizes up to this get every p in 1..MAX_P; larger ones get BIG_PS. */
#define SMALL_SIZE 1024

static const int BIG_PS[] = { 1, 2, 3, 7, 8, 24, 33 };

/* How the values of A and B relate to each other (as in test_merge.c). */
typedef enum { MIXED, A_FIRST, B_FIRST, N_LAYOUTS } Layout;

static void make_lists(uint64_t *a, size_t r, uint64_t *b, size_t s, Pattern pattern,
                       Layout layout, uint64_t *seed)
{
    /* B's indices continue after A's, so all keys are distinct. */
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

/* Checks the trace's own invariants: Q is monotone, starts at (1, 1), ends at
 * (r+1, s+1), and V is sorted. */
static void check_trace(const CrewTrace *t, const char *what)
{
    if (t->copy)
        return;
    int p = t->p;
    CHECK(t->qx[1] == 1 && t->qy[1] == 1, "%s", what);
    CHECK(t->qx[p + 1] == t->r + 1 && t->qy[p + 1] == t->s + 1, "%s", what);
    for (int i = 1; i <= p; i++)
        CHECK(t->qx[i] <= t->qx[i + 1] && t->qy[i] <= t->qy[i + 1], "%s i=%d", what, i);
    for (int k = 1; k < 2 * p - 2; k++)
        CHECK(t->v[k].value <= t->v[k + 1].value, "%s k=%d", what, k);
}

static void try_merge(size_t r, size_t s, Pattern pattern, Layout layout, uint64_t *seed)
{
    const uint64_t guard = 0x0123456789ABCDEFu;
    uint64_t *a = xmalloc(r * sizeof *a), *b = xmalloc(s * sizeof *b);
    uint64_t *want = xmalloc((r + s) * sizeof *want);
    uint64_t *buf = xmalloc((r + s + 2) * sizeof *buf);
    uint64_t *c = buf + 1;

    make_lists(a, r, b, s, pattern, layout, seed);
    seq_merge(a, r, b, s, want);

    int n_ps = r <= SMALL_SIZE && s <= SMALL_SIZE ? MAX_P : (int)(sizeof BIG_PS / sizeof *BIG_PS);
    for (int pi = 0; pi < n_ps; pi++) {
        int p = n_ps == MAX_P ? pi + 1 : BIG_PS[pi];
        /* Odd p use the branchless merge for each segment, even p the branchy
         * one: every case still meets both, at half the cost (each call is a
         * parallel region with four barriers, ~0.1 ms with p near 33). */
        {
            int branchy = p % 2 == 0;
            char what[160];
            snprintf(what, sizeof what, "p=%d branchy=%d %s layout=%d r=%zu s=%zu", p, branchy,
                     PATTERN_NAMES[pattern], layout, r, s);
            buf[0] = buf[r + s + 1] = guard;
            memset(c, 0, (r + s) * sizeof *c);
            CrewTrace t;
            crew_merge_omp(a, r, b, s, c, p, branchy ? seq_merge_branchy : seq_merge, &t);
            CHECK(check_first_diff(c, want, r + s) == r + s, "%s", what);
            CHECK(buf[0] == guard && buf[r + s + 1] == guard, "%s", what);
            check_trace(&t, what);
            crew_trace_free(&t);
        }
    }

    free(a);
    free(b);
    free(want);
    free(buf);
}

/* The course's 10 + 10 example (Colombia's Top 200 on 2019-12-31 and
 * 2020-12-31, first 10 rows each, streams in rank order), with the pivots and
 * Q(i) printed by the course program. Indices: A rows 0..9, B rows 10..19. */
static void course_example(void)
{
    static const uint32_t A_STREAMS[10] = { 111718, 73072, 66362, 65343, 60024,
                                            59224, 58871, 56938, 55082, 54123 };
    static const uint32_t B_STREAMS[10] = { 163456, 135121, 106234, 99083, 84698,
                                            83035, 77444, 74394, 73060, 71921 };
    static const struct {
        int p;
        size_t pa[4], pb[4];        /* [1..p-1] */
        char origin[8];             /* V[1..2p-2] */
        size_t qx[5], qy[5];        /* [1..p] */
    } WANT[] = {
        { 3, { 0, 4, 8 }, { 0, 4, 8 }, " AABB", { 0, 1, 8, 10 }, { 0, 1, 1, 8 } },
        { 4, { 0, 3, 6, 9 }, { 0, 3, 6, 9 }, " AAABBB", { 0, 1, 6, 10, 11 }, { 0, 1, 1, 3, 9 } },
    };
    uint64_t a[10], b[10], c[20], want[20];
    for (uint32_t i = 0; i < 10; i++) {
        a[i] = key_pack(A_STREAMS[i], i);
        b[i] = key_pack(B_STREAMS[i], 10 + i);
    }
    seq_qsort(a, 10);
    seq_qsort(b, 10);
    seq_merge(a, 10, b, 10, want);

    for (size_t e = 0; e < sizeof WANT / sizeof *WANT; e++) {
        int p = WANT[e].p;
        CrewTrace t;
        crew_merge_omp(a, 10, b, 10, c, p, seq_merge, &t);
        CHECK(check_first_diff(c, want, 20) == 20, "course example p=%d", p);
        CHECK(t.ca == 10 / (size_t)p + (10 % p != 0), "course example p=%d", p);
        for (int i = 1; i <= p - 1; i++)
            CHECK(t.pa[i] == WANT[e].pa[i] && t.pb[i] == WANT[e].pb[i], "p=%d i=%d", p, i);
        for (int k = 1; k <= 2 * p - 2; k++)
            CHECK(t.v[k].origin == WANT[e].origin[k], "p=%d V[%d] from %c", p, k, t.v[k].origin);
        for (int i = 1; i <= p; i++)
            CHECK(t.qx[i] == WANT[e].qx[i] && t.qy[i] == WANT[e].qy[i],
                  "p=%d Q(%d) = (%zu, %zu)", p, i, t.qx[i], t.qy[i]);
        crew_trace_free(&t);
    }
}

int main(void)
{
    course_example();

    uint64_t seed = 3;
    for (size_t i = 0; i < N_SIZES; i++)
        for (size_t j = 0; j < N_SIZES; j++)
            for (Pattern p = 0; p < N_PATTERNS; p++)
                for (Layout l = 0; l < N_LAYOUTS; l++)
                    try_merge(SIZES[i], SIZES[j], p, l, &seed);

    if (failures) {
        fprintf(stderr, "test_crew_merge: %d failure(s)\n", failures);
        return EXIT_FAILURE;
    }
    puts("test_crew_merge: ok");
    return EXIT_SUCCESS;
}
