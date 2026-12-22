/* Sequential sorts of 64-bit keys, ascending. */
#ifndef SEQ_SORT_H
#define SEQ_SORT_H

#include <stddef.h>
#include <stdint.h>

/* QUICKSORT: median-of-three pivot, explicit stack, insertion sort for small
 * ranges. In place. */
void seq_quicksort(uint64_t *a, size_t n);

/* Bottom-up MERGESORT, starting from insertion-sorted runs. tmp[0..n) is
 * scratch space; the result ends up in a. */
void seq_mergesort(uint64_t *a, uint64_t *tmp, size_t n);

/* The C library's qsort, as an extra reference line. */
void seq_qsort(uint64_t *a, size_t n);

#endif
