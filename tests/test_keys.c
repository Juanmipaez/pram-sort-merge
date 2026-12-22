#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "keys.h"

static int failures;

#define CHECK(cond)                                                      \
    do {                                                                 \
        if (!(cond)) {                                                   \
            fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond);   \
            failures++;                                                  \
        }                                                                \
    } while (0)

static uint32_t bits(float x)
{
    uint32_t u;
    memcpy(&u, &x, sizeof u);
    return u;
}

static uint64_t rng(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15u);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
    return z ^ (z >> 31);
}

int main(void)
{
    /* Strictly increasing, extremes included. */
    const float ordered[] = {
        -INFINITY, -FLT_MAX, -1e9f, -1234.5f, -2.0f, -1.0f, -FLT_MIN, -FLT_TRUE_MIN,
        -0.0f, 0.0f, FLT_TRUE_MIN, FLT_MIN, 0.5f, 1.0f, 2.0f, 1234.5f, 1e9f, FLT_MAX, INFINITY,
    };
    const size_t n = sizeof ordered / sizeof *ordered;

    for (size_t i = 0; i < n; i++) {
        CHECK(bits(key_to_float(key_from_float(ordered[i]))) == bits(ordered[i]));
        if (i > 0)
            CHECK(key_from_float(ordered[i - 1]) < key_from_float(ordered[i]));
    }

    /* Random bit patterns: the key order must match the float order. */
    uint64_t seed = 1;
    for (int i = 0; i < 1000000; i++) {
        uint64_t r = rng(&seed);
        uint32_t ua = (uint32_t)r, ub = (uint32_t)(r >> 32);
        float a, b;
        memcpy(&a, &ua, sizeof a);
        memcpy(&b, &ub, sizeof b);
        if (isnan(a) || isnan(b))
            continue;
        uint32_t ka = key_from_float(a), kb = key_from_float(b);
        CHECK(bits(key_to_float(ka)) == ua);
        if (a < b)
            CHECK(ka < kb);
        if (a > b)
            CHECK(ka > kb);
        if (failures)
            break;
    }

    /* Pack / unpack. */
    const uint32_t edges[] = { 0, 1, 0x7FFFFFFFu, 0x80000000u, UINT32_MAX - 1u, UINT32_MAX };
    const size_t m = sizeof edges / sizeof *edges;
    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < m; j++) {
            uint64_t k = key_pack(edges[i], edges[j]);
            CHECK(key_value(k) == edges[i]);
            CHECK(key_index(k) == edges[j]);
        }
    }

    /* The value decides first; equal values fall back to the index. */
    CHECK(key_pack(1, UINT32_MAX) < key_pack(2, 0));
    CHECK(key_pack(7, 3) < key_pack(7, 4));
    CHECK(key_pack(UINT32_MAX, KEY_MAX_INDEX) < KEY_INF);

    if (failures) {
        fprintf(stderr, "test_keys: %d failure(s)\n", failures);
        return EXIT_FAILURE;
    }
    puts("test_keys: ok");
    return EXIT_SUCCESS;
}
