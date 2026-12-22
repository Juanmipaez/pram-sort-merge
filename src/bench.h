/* Timing and result rows for the CPU programs (see "Benchmark methodology" in
 * CLAUDE.md). */
#ifndef BENCH_H
#define BENCH_H

#include <stddef.h>

/* Wall-clock seconds (omp_get_wtime). */
double bench_now(void);

/* Median, minimum and maximum of x[0..n), n >= 1. */
void bench_stats(const double *x, int n, double *median, double *min, double *max);

typedef struct {
    const char *implementation; /* "seq", "omp", ... */
    const char *variant;        /* "quicksort", "merge", ... */
    const char *dataset;        /* input file(s) */
    size_t n;                   /* keys sorted, or r + s for a merge */
    int threads;
    int reps;                   /* timed runs, after one warm-up */
    double median_ms, min_ms, max_ms;
    double gbps;                /* merges: (bytes read + written) / median; < 0 if n/a */
    int check_ok;
} BenchResult;

/* Appends r as one CSV row to path (writing the header first if the file is
 * new), with the date, CPU model, the CPUs a team of r->threads OpenMP threads
 * may run on (and whether they are P- or E-cores), OMP_PLACES, OMP_PROC_BIND,
 * OMP_WAIT_POLICY and compiler. Exits if the file has a different header. */
void bench_append_csv(const char *path, const BenchResult *r);

#endif
