#include "seq_merge.h"

#include <string.h>

void seq_merge(const uint64_t *restrict a, size_t r,
               const uint64_t *restrict b, size_t s,
               uint64_t *restrict c)
{
    size_t i = 0, j = 0, k = 0;
    /* Written so the compiler emits conditional moves instead of a branch.
     * Taking A on ties keeps MERGESORT stable. */
    while (i < r && j < s) {
        uint64_t x = a[i], y = b[j];
        int take_b = y < x;
        c[k++] = take_b ? y : x;
        j += take_b;
        i += !take_b;
    }
    /* One list is exhausted: copy the rest of the other. No +inf sentinels, so
     * the inputs stay read-only and unpadded. */
    memcpy(c + k, a + i, (r - i) * sizeof *c);
    memcpy(c + k, b + j, (s - j) * sizeof *c);
}

void seq_merge_branchy(const uint64_t *restrict a, size_t r,
                       const uint64_t *restrict b, size_t s,
                       uint64_t *restrict c)
{
    size_t i = 0, j = 0, k = 0;
    while (i < r && j < s)
        c[k++] = b[j] < a[i] ? b[j++] : a[i++];
    memcpy(c + k, a + i, (r - i) * sizeof *c);
    memcpy(c + k, b + j, (s - j) * sizeof *c);
}
