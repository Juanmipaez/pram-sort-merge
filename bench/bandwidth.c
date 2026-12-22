/* Memory-bandwidth probe: the ceiling for the merges' effective GB/s.
 *
 *   build/bandwidth [--threads LIST] [--n N] [--reps R] [--csv PATH | --no-csv]
 *
 *   --threads LIST  OpenMP threads, e.g. 1-24,32,48 (default: omp_get_max_threads)
 *   --n N           uint64 elements per array (default 2^27: 1 GiB, ~28x the L3)
 *   --reps R        timed runs per kernel and thread count (default 10); median reported
 *   --csv PATH      append one row per kernel and thread count (default
 *                   results/bandwidth.csv), same columns as results/cpu.csv
 *
 * Kernels, each split into contiguous chunks (schedule(static)), like CREW
 * MERGE's segments:
 *
 *   read    sum += a[i]                          counted bytes  8N
 *   write   c[i] = i                             counted bytes  8N
 *   copy    c[i] = a[i]                          counted bytes 16N
 *   memcpy  each thread memcpy()s its chunk      counted bytes 16N
 *
 * GB/s counts the bytes the program asks to read and write, the same way the
 * merges' figure counts each key read once and written once (the STREAM
 * convention). A plain store first reads its cache line (write-allocate), so
 * `write` and `copy` move 8N more bytes over the memory bus than they count.
 * The merge loop uses plain stores too, so `copy` is the ceiling to compare it
 * with. glibc's memcpy uses non-temporal stores for large copies, which skip
 * that read: `memcpy` shows how much it costs.
 *
 * This file is compiled with -fno-tree-loop-distribute-patterns so that gcc
 * keeps the write and copy loops as loops instead of calling memset/memcpy.
 *
 * Each (kernel, thread count) is warmed up for at least WARMUP_S seconds, after
 * WARMUP_FIRST_S seconds for the whole program. The output array is zeroed
 * before the first warm-up run, which is checked; the read sum is checked on
 * every run.
 */
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bench.h"
#include "cli.h"

#define MAX_REPS 1000
#define MAX_P_LIST 256
#define WARMUP_FIRST_S 1.0
#define WARMUP_S 0.25

enum { READ, WRITE, COPY, MEMCPY, N_KERNELS };
static const char *const NAMES[N_KERNELS] = { "read", "write", "copy", "memcpy" };
static const double BYTES_PER_ELEMENT[N_KERNELS] = { 8, 8, 16, 16 };

static void usage(void)
{
    fprintf(stderr,
            "usage: bandwidth [--threads LIST] [--n N] [--reps R] [--csv PATH | --no-csv]\n");
    exit(2);
}

/* Runs kernel k with p threads; returns the read sum (0 for the others). */
static uint64_t run(int k, int p, const uint64_t *restrict a, uint64_t *restrict c, size_t n)
{
    uint64_t sum = 0;
    switch (k) {
    case READ:
#pragma omp parallel for num_threads(p) schedule(static) reduction(+ : sum)
        for (size_t i = 0; i < n; i++)
            sum += a[i];
        break;
    case WRITE:
#pragma omp parallel for num_threads(p) schedule(static)
        for (size_t i = 0; i < n; i++)
            c[i] = i;
        break;
    case COPY:
#pragma omp parallel for num_threads(p) schedule(static)
        for (size_t i = 0; i < n; i++)
            c[i] = a[i];
        break;
    case MEMCPY:
#pragma omp parallel num_threads(p)
        {
            size_t t = (size_t)omp_get_thread_num(), nt = (size_t)omp_get_num_threads();
            size_t lo = n * t / nt, hi = n * (t + 1) / nt;
            memcpy(c + lo, a + lo, (hi - lo) * sizeof *c);
        }
        break;
    }
    return sum;
}

/* a[i] = i: the read sum is n(n-1)/2, and write leaves c equal to a. */
static int check(int k, uint64_t sum, const uint64_t *a, const uint64_t *c, size_t n)
{
    if (k == READ)
        return sum == (n ? (uint64_t)n * (n - 1) / 2 : 0);
    return memcmp(a, c, n * sizeof *c) == 0;
}

int main(int argc, char **argv)
{
    int threads[MAX_P_LIST] = { omp_get_max_threads() }, n_threads = 1;
    size_t n = (size_t)1 << 27;
    int reps = 10;
    const char *csv = "results/bandwidth.csv";

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--no-csv") == 0)
            csv = NULL;
        else if (i + 1 >= argc)
            usage();
        else if (strcmp(argv[i], "--threads") == 0)
            n_threads = cli_parse_list(argv[++i], threads, MAX_P_LIST);
        else if (strcmp(argv[i], "--n") == 0)
            n = cli_parse_count(argv[++i]);
        else if (strcmp(argv[i], "--reps") == 0)
            reps = (int)cli_parse_count(argv[++i]);
        else if (strcmp(argv[i], "--csv") == 0)
            csv = argv[++i];
        else
            usage();
    }
    if (reps < 1 || reps > MAX_REPS || n == 0)
        usage();

    uint64_t *a = cli_xmalloc(n * sizeof *a);
    uint64_t *c = cli_xmalloc(n * sizeof *c);
    /* First touch in parallel, with the same split as the kernels. */
    int max_p = 1;
    for (int t = 0; t < n_threads; t++)
        max_p = threads[t] > max_p ? threads[t] : max_p;
#pragma omp parallel for num_threads(max_p) schedule(static)
    for (size_t i = 0; i < n; i++) {
        a[i] = i;
        c[i] = 0;
    }
    for (double t0 = bench_now(); bench_now() - t0 < WARMUP_FIRST_S;)
        run(COPY, max_p, a, c, n);

    char dataset[64];
    snprintf(dataset, sizeof dataset, "synthetic:%zuMiB", n * sizeof *a >> 20);
    int all_ok = 1;
    for (int t = 0; t < n_threads; t++) {
        const int p = threads[t];
        for (int k = 0; k < N_KERNELS; k++) {
            double ms[MAX_REPS];
            int ok = 1;
            memset(c, 0, n * sizeof *c);
            double warm_start = bench_now();
            for (int rep = -1, first = 1; rep < reps; rep++, first = 0) {   /* rep -1: warm-up */
                double t0 = bench_now();
                uint64_t sum = run(k, p, a, c, n);
                double sec = bench_now() - t0;
                if (first || k == READ)
                    ok &= check(k, sum, a, c, n);
                if (rep >= 0)
                    ms[rep] = sec * 1e3;
                else if (bench_now() - warm_start < WARMUP_S)
                    rep--;
            }
            BenchResult r = { .implementation = "bandwidth", .variant = NAMES[k],
                              .dataset = dataset, .n = n, .threads = p, .reps = reps,
                              .check_ok = ok };
            bench_stats(ms, reps, &r.median_ms, &r.min_ms, &r.max_ms);
            r.gbps = BYTES_PER_ELEMENT[k] * (double)n / (r.median_ms * 1e-3) / 1e9;
            cli_report(&r, ms, csv);
            all_ok &= ok;
        }
    }
    free(a);
    free(c);
    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
