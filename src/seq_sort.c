#include "seq_sort.h"

#include <stdlib.h>
#include <string.h>

#include "seq_merge.h"

/* Ranges of at most this many keys are left to insertion sort. */
#define SMALL 16

static void insertion_sort(uint64_t *a, size_t n)
{
    for (size_t i = 1; i < n; i++) {
        uint64_t key = a[i];
        size_t j = i;
        for (; j > 0 && a[j - 1] > key; j--)
            a[j] = a[j - 1];
        a[j] = key;
    }
}

static inline void swap(uint64_t *x, uint64_t *y)
{
    uint64_t t = *x;
    *x = *y;
    *y = t;
}

/* Hoare partition of a[0..n), n > SMALL, around the median of the first, middle
 * and last keys. Returns m, 0 < m < n, with every key of a[0..m) <= every key
 * of a[m..n). */
static size_t partition(uint64_t *a, size_t n)
{
    size_t mid = n / 2;
    if (a[mid] < a[0])
        swap(&a[mid], &a[0]);
    if (a[n - 1] < a[0])
        swap(&a[n - 1], &a[0]);
    if (a[n - 1] < a[mid])
        swap(&a[n - 1], &a[mid]);
    uint64_t pivot = a[mid];

    /* a[0] <= pivot <= a[n-1] stop both scans, so they need no bounds test. */
    size_t i = 0, j = n - 1;
    for (;;) {
        do i++; while (a[i] < pivot);
        do j--; while (a[j] > pivot);
        if (i >= j)
            return j + 1;
        swap(&a[i], &a[j]);
    }
}

void seq_quicksort(uint64_t *a, size_t n)
{
    /* The larger side is pushed and the smaller one is sorted first. The range
     * being sorted is then at most half of the one it came from, so the stack
     * never holds more than log2(n) entries: 64 is enough for any size_t n. */
    struct {
        uint64_t *a;
        size_t n;
    } stack[64];
    int top = 0;

    for (;;) {
        while (n > SMALL) {
            size_t m = partition(a, n);
            if (m < n - m) {
                stack[top].a = a + m;
                stack[top].n = n - m;
                n = m;
            } else {
                stack[top].a = a;
                stack[top].n = m;
                a += m;
                n -= m;
            }
            top++;
        }
        insertion_sort(a, n);
        if (top == 0)
            return;
        top--;
        a = stack[top].a;
        n = stack[top].n;
    }
}

void seq_mergesort(uint64_t *a, uint64_t *tmp, size_t n)
{
    for (size_t lo = 0; lo < n; lo += SMALL)
        insertion_sort(a + lo, n - lo < SMALL ? n - lo : SMALL);

    /* Each pass merges pairs of runs from src into dst, then they swap. */
    uint64_t *src = a, *dst = tmp;
    for (size_t width = SMALL; width < n; width *= 2) {
        for (size_t lo = 0; lo < n; lo += 2 * width) {
            size_t r = n - lo < width ? n - lo : width;
            size_t s = n - lo - r < width ? n - lo - r : width;
            seq_merge(src + lo, r, src + lo + r, s, dst + lo);
        }
        uint64_t *t = src;
        src = dst;
        dst = t;
    }
    if (src != a)
        memcpy(a, src, n * sizeof *a);
}

static int compare(const void *x, const void *y)
{
    uint64_t a = *(const uint64_t *)x, b = *(const uint64_t *)y;
    return (a > b) - (a < b);
}

void seq_qsort(uint64_t *a, size_t n)
{
    if (n > 1)
        qsort(a, n, sizeof *a, compare);
}
