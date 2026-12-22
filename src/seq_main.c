/* Sequential baselines on .u64 key files: times them and checks the output.
 *
 *   build/seq sort quicksort|mergesort|qsort FILE [options]
 *   build/seq merge branchless|branchy A B [options]
 *                                        A and B are sorted first (not timed)
 *
 *   --n N        use only the first N keys; for a merge, the first ceil(N/2)
 *                of A and floor(N/2) of B. Accepts the suffixes k and M.
 *   --reps R     timed runs (default 5); the median is reported
 *   --csv PATH   append a result row to PATH (default results/cpu.csv)
 *   --no-csv     don't append
 *
 * Loading and copying the input are never timed. Before the timed runs, the
 * same work is repeated for at least WARMUP_S seconds: right after idle the
 * core takes a few hundred milliseconds to reach its full clock, and a single
 * short warm-up run is not enough.
 *
 * Every run, the warm-up included, is checked: a sort must give a
 * non-decreasing permutation of its input (count + order-independent hash), a
 * merge a non-decreasing permutation of A and B. The exit status is non-zero
 * if any check fails.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bench.h"
#include "check.h"
#include "io.h"
#include "seq_merge.h"
#include "seq_sort.h"

#define MAX_REPS 1000
#define WARMUP_S 1.0

typedef struct {
    size_t n;          /* SIZE_MAX: all keys */
    int reps;
    const char *csv;   /* NULL: no row */
} Options;

static void usage(void)
{
    fprintf(stderr,
            "usage: seq sort quicksort|mergesort|qsort FILE [options]\n"
            "       seq merge branchless|branchy A B [options]\n"
            "options: --n N  --reps R  --csv PATH  --no-csv\n");
    exit(2);
}

static void *xmalloc(size_t size)
{
    void *p = malloc(size ? size : 1);
    if (!p) {
        perror("malloc");
        exit(EXIT_FAILURE);
    }
    return p;
}

static size_t parse_count(const char *s)
{
    char *end;
    unsigned long long v = strtoull(s, &end, 10);
    if (end == s || *s == '-')
        usage();
    if (*end == 'k' || *end == 'K')
        v *= 1000, end++;
    else if (*end == 'M')
        v *= 1000000, end++;
    if (*end)
        usage();
    return (size_t)v;
}

static int parse_options(int argc, char **argv, Options *o)
{
    *o = (Options){ .n = SIZE_MAX, .reps = 5, .csv = "results/cpu.csv" };
    int i = 0;
    for (; i < argc && strncmp(argv[i], "--", 2) == 0; i++) {
        if (strcmp(argv[i], "--no-csv") == 0)
            o->csv = NULL;
        else if (i + 1 >= argc)
            usage();
        else if (strcmp(argv[i], "--n") == 0)
            o->n = parse_count(argv[++i]);
        else if (strcmp(argv[i], "--reps") == 0)
            o->reps = (int)parse_count(argv[++i]);
        else if (strcmp(argv[i], "--csv") == 0)
            o->csv = argv[++i];
        else
            usage();
    }
    if (i != argc || o->reps < 1 || o->reps > MAX_REPS)
        usage();
    return 0;
}

/* Loads path and keeps its first `want` keys (all if want is SIZE_MAX). */
static uint64_t *load(const char *path, size_t want, size_t *n)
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

static void report(BenchResult *r, const double *ms, const Options *o)
{
    bench_stats(ms, r->reps, &r->median_ms, &r->min_ms, &r->max_ms);
    printf("%s %s  %s  n=%zu\n  times (ms):", r->implementation, r->variant, r->dataset, r->n);
    for (int i = 0; i < r->reps; i++)
        printf(" %.3f", ms[i]);
    printf("\n  median %.3f ms (min %.3f, max %.3f)", r->median_ms, r->min_ms, r->max_ms);
    if (r->gbps >= 0)
        printf("  %.2f GB/s", r->gbps);
    printf("  check: %s\n", r->check_ok ? "ok" : "FAILED");
    if (o->csv)
        bench_append_csv(o->csv, r);
}

static int run_sort(const char *variant, const char *path, const Options *o)
{
    enum { QUICKSORT, MERGESORT, QSORT } which;
    if (strcmp(variant, "quicksort") == 0)
        which = QUICKSORT;
    else if (strcmp(variant, "mergesort") == 0)
        which = MERGESORT;
    else if (strcmp(variant, "qsort") == 0)
        which = QSORT;
    else
        usage();

    size_t n;
    uint64_t *in = load(path, o->n, &n);
    uint64_t *a = xmalloc(n * sizeof *a);
    uint64_t *tmp = which == MERGESORT ? xmalloc(n * sizeof *tmp) : NULL;
    uint64_t want = check_hash(in, n);
    double ms[MAX_REPS];
    int ok = 1;

    double warm_start = bench_now();
    for (int rep = -1; rep < o->reps; rep++) {   /* rep -1 is the warm-up */
        memcpy(a, in, n * sizeof *a);
        double t0 = bench_now();
        if (which == QUICKSORT)
            seq_quicksort(a, n);
        else if (which == MERGESORT)
            seq_mergesort(a, tmp, n);
        else
            seq_qsort(a, n);
        double t = bench_now() - t0;
        ok &= check_sorted(a, n) && check_hash(a, n) == want;
        if (rep >= 0)
            ms[rep] = t * 1e3;
        else if (bench_now() - warm_start < WARMUP_S)
            rep--;                               /* warm up again */
    }

    BenchResult r = { .implementation = "seq", .variant = variant, .dataset = path,
                      .n = n, .threads = 1, .reps = o->reps, .gbps = -1, .check_ok = ok };
    report(&r, ms, o);
    free(in);
    free(a);
    free(tmp);
    return ok;
}

static int run_merge(const char *variant, const char *path_a, const char *path_b,
                     const Options *o)
{
    void (*merge)(const uint64_t *restrict, size_t, const uint64_t *restrict, size_t,
                  uint64_t *restrict);
    if (strcmp(variant, "branchless") == 0)
        merge = seq_merge;
    else if (strcmp(variant, "branchy") == 0)
        merge = seq_merge_branchy;
    else
        usage();

    size_t r, s;
    uint64_t *a = load(path_a, o->n == SIZE_MAX ? SIZE_MAX : o->n - o->n / 2, &r);
    uint64_t *b = load(path_b, o->n == SIZE_MAX ? SIZE_MAX : o->n / 2, &s);
    seq_quicksort(a, r);
    seq_quicksort(b, s);
    uint64_t *c = xmalloc((r + s) * sizeof *c);
    uint64_t want = check_hash(a, r) + check_hash(b, s);
    double ms[MAX_REPS];
    int ok = 1;

    double warm_start = bench_now();
    for (int rep = -1; rep < o->reps; rep++) {   /* rep -1 is the warm-up */
        double t0 = bench_now();
        merge(a, r, b, s, c);
        double t = bench_now() - t0;
        ok &= check_sorted(c, r + s) && check_hash(c, r + s) == want;
        if (rep >= 0)
            ms[rep] = t * 1e3;
        else if (bench_now() - warm_start < WARMUP_S)
            rep--;                               /* warm up again */
    }

    char dataset[2048], name[64];
    snprintf(dataset, sizeof dataset, "%s+%s", path_a, path_b);
    snprintf(name, sizeof name, "merge-%s", variant);
    BenchResult res = { .implementation = "seq", .variant = name, .dataset = dataset,
                        .n = r + s, .threads = 1, .reps = o->reps, .check_ok = ok };
    bench_stats(ms, o->reps, &res.median_ms, &res.min_ms, &res.max_ms);
    /* Every key is read once and written once. */
    res.gbps = res.median_ms > 0 ? 2.0 * (double)(r + s) * sizeof *c / (res.median_ms * 1e-3) / 1e9
                                 : -1;
    report(&res, ms, o);
    free(a);
    free(b);
    free(c);
    return ok;
}

int main(int argc, char **argv)
{
    Options o;
    if (argc >= 4 && strcmp(argv[1], "sort") == 0) {
        parse_options(argc - 4, argv + 4, &o);
        return run_sort(argv[2], argv[3], &o) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc >= 5 && strcmp(argv[1], "merge") == 0) {
        parse_options(argc - 5, argv + 5, &o);
        return run_merge(argv[2], argv[3], argv[4], &o) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    usage();
}
