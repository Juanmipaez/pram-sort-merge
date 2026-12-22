/* Synthetic inputs and a CHECK macro shared by the tests. */
#ifndef TEST_GEN_H
#define TEST_GEN_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "keys.h"

static int failures;

#define CHECK(cond, ...)                                          \
    do {                                                          \
        if (!(cond)) {                                            \
            fprintf(stderr, "%s:%d: %s [", __FILE__, __LINE__, #cond); \
            fprintf(stderr, __VA_ARGS__);                         \
            fprintf(stderr, "]\n");                               \
            failures++;                                           \
        }                                                         \
    } while (0)

static inline uint64_t rng(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15u);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9u;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBu;
    return z ^ (z >> 31);
}

static inline void *xmalloc(size_t size)
{
    void *p = malloc(size ? size : 1);
    if (!p) {
        perror("malloc");
        exit(EXIT_FAILURE);
    }
    return p;
}

/* Sizes every algorithm is tested with: 0, 1, 2, primes, powers of two, and
 * their neighbours around the insertion sort cutoff. */
static const size_t SIZES[] = {
    0, 1, 2, 3, 5, 7, 8, 13, 15, 16, 17, 31, 32, 33, 64, 97,
    127, 128, 129, 1009, 1024, 4096, 10007, 65536, 100003,
};
#define N_SIZES (sizeof SIZES / sizeof *SIZES)

typedef enum { RANDOM, SORTED, REVERSED, FEW_UNIQUE, N_PATTERNS } Pattern;

static const char *const PATTERN_NAMES[] = { "random", "sorted", "reversed", "few-unique" };

/* n distinct keys with original indices first, first+1, ... */
static inline void gen_keys(uint64_t *a, size_t n, Pattern pattern, uint32_t first, uint64_t *seed)
{
    for (size_t i = 0; i < n; i++) {
        uint32_t v = pattern == SORTED     ? (uint32_t)(i / 2)
                   : pattern == REVERSED   ? (uint32_t)(n - i)
                   : pattern == FEW_UNIQUE ? (uint32_t)(rng(seed) % 4)
                                           : (uint32_t)rng(seed);
        a[i] = key_pack(v, first + (uint32_t)i);
    }
}

#endif
