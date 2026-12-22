#include "cli.h"

#include <stdio.h>
#include <stdlib.h>

#include "io.h"

void *cli_xmalloc(size_t size)
{
    void *p = malloc(size ? size : 1);
    if (!p) {
        perror("malloc");
        exit(EXIT_FAILURE);
    }
    return p;
}

size_t cli_parse_count(const char *s)
{
    char *end;
    unsigned long long v = strtoull(s, &end, 10);
    if (end != s && *s != '-') {
        if (*end == 'k' || *end == 'K')
            v *= 1000, end++;
        else if (*end == 'M')
            v *= 1000000, end++;
        if (!*end)
            return (size_t)v;
    }
    fprintf(stderr, "not a count: %s\n", s);
    exit(2);
}

int cli_parse_list(const char *s, int *out, int max)
{
    int n = 0;
    const char *p = s;
    while (*p) {
        char *end;
        long lo = strtol(p, &end, 10), hi = lo;
        if (end == p || lo < 1)
            break;
        if (*end == '-') {
            const char *q = end + 1;
            hi = strtol(q, &end, 10);
            if (end == q || hi < lo)
                break;
        }
        for (long v = lo; v <= hi; v++) {
            if (n == max) {
                fprintf(stderr, "list too long: %s\n", s);
                exit(2);
            }
            out[n++] = (int)v;
        }
        if (*end == '\0')
            return n;
        if (*end != ',')
            break;
        p = end + 1;
    }
    fprintf(stderr, "not a list of positive integers (like 1-8,16): %s\n", s);
    exit(2);
}

uint64_t *cli_load(const char *path, size_t want, size_t *n)
{
    uint64_t *a = io_read_u64(path, n);
    if (want != SIZE_MAX) {
        if (want > *n) {
            fprintf(stderr, "%s: asked for %zu keys, it has %zu\n", path, want, *n);
            exit(EXIT_FAILURE);
        }
        *n = want;
    }
    return a;
}

void cli_report(BenchResult *r, const double *ms, const char *csv)
{
    bench_stats(ms, r->reps, &r->median_ms, &r->min_ms, &r->max_ms);
    printf("%s %s  %s  n=%zu  threads=%d\n  times (ms):", r->implementation, r->variant,
           r->dataset, r->n, r->threads);
    for (int i = 0; i < r->reps; i++)
        printf(" %.3f", ms[i]);
    printf("\n  median %.3f ms (min %.3f, max %.3f)", r->median_ms, r->min_ms, r->max_ms);
    if (r->gbps >= 0)
        printf("  %.2f GB/s", r->gbps);
    printf("  check: %s\n", r->check_ok ? "ok" : "FAILED");
    if (csv)
        bench_append_csv(csv, r);
}
