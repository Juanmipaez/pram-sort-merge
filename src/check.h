/* Correctness checks. A sort is correct when its output is sorted and has the
 * same count and hash as its input; a merge is correct when it equals the
 * reference merge position by position. */
#ifndef CHECK_H
#define CHECK_H

#include <stddef.h>
#include <stdint.h>

/* 1 if a[0..n) is non-decreasing. */
int check_sorted(const uint64_t *a, size_t n);

/* Order-independent hash: the sum (mod 2^64) of a 64-bit mix of each key. */
uint64_t check_hash(const uint64_t *a, size_t n);

/* First position where a and b differ, or n if they are equal. */
size_t check_first_diff(const uint64_t *a, const uint64_t *b, size_t n);

#endif
