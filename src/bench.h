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

/* One CPU CREW SORT (crew_sort_omp). Medians of each phase over the timed
 * runs (so the phases need not add up to median_ms). */
typedef struct {
    const char *implementation; /* "omp" */
    const char *variant;        /* "crew-sort-branchless", ... */
    const char *dataset;
    size_t n;
    int threads;                /* p */
    size_t chunk;               /* keys per processor, ceil(n/p) */
    int rounds;                 /* merge rounds, ceil(log2 p) */
    int reps;
    double median_ms, min_ms, max_ms;   /* the whole sort */
    double local_ms;            /* each processor's QUICKSORT (+ waking the team) */
    double v_ms, merge_ms;      /* all rounds' pivot steps and merge steps */
    const double *round_ms;     /* [rounds]: both steps of each round */
    int check_ok;
} OmpSortResult;

/* Appends r as one CSV row to path, with the same machine and OpenMP columns
 * as bench_append_csv. The round_ms column holds the rounds' times separated
 * by ';'. Exits if the file has a different header. */
void bench_append_omp_sort_csv(const char *path, const OmpSortResult *r);

/* One GPU run: a CUDA merge or sort, or a bandwidth probe. Medians of each
 * phase over the timed runs (so the phases need not add up to total_ms);
 * a time < 0 is written as an empty field (e.g. no transfers in a probe). */
typedef struct {
    const char *implementation; /* "cuda" */
    const char *variant;        /* "crew-merge", "bw-copy", ... */
    const char *dataset;
    size_t n;
    int blocks, threads_per_block;
    int reps;
    double h2d_ms, v_ms, merge_ms, d2h_ms;
    double kernel_ms, kernel_min_ms, kernel_max_ms;     /* all kernels of one run */
    double total_ms, total_min_ms, total_max_ms;        /* first copy to last copy */
    double gbps;                /* merges: (bytes read + written) / kernel_ms */
    int check_ok;
    const char *gpu, *cuda;     /* from gpu_describe */
} GpuBenchResult;

/* Appends r as one CSV row to path (header first if the file is new), with
 * the date, CPU model and compiler. Exits if the file has a different header. */
void bench_append_gpu_csv(const char *path, const GpuBenchResult *r);

/* One GPU sort (CREW SORT). Medians of each phase over the timed runs. */
typedef struct {
    const char *implementation; /* "cuda" */
    const char *variant;        /* "crew-sort" (v0), "crew-sort-shared", ... */
    const char *dataset;
    size_t n;
    int blocks, threads_per_block;
    size_t chunk;               /* keys per processor, ceil(n/p) */
    int rounds;                 /* merge rounds, ceil(log2 p) */
    int reps;
    double h2d_ms, local_ms;    /* local_ms: each processor's local sort
                                   (v1 BLOCK/SHARED: and the in-block rounds) */
    double v_ms, merge_ms;      /* all rounds' kernel 1 (pivots, V) and kernel 2 */
    double d2h_ms;
    double kernel_ms, kernel_min_ms, kernel_max_ms;     /* local sort + all rounds */
    double total_ms, total_min_ms, total_max_ms;        /* first copy to last copy */
    const double *round_ms;     /* [rounds]: kernels 1 + 2 of each round */
    int check_ok;
    const char *gpu, *cuda;     /* from gpu_describe */
} GpuSortResult;

/* Appends r as one CSV row to path, as bench_append_gpu_csv. The round_ms
 * column holds the rounds' times separated by ';', with an empty entry for a
 * time < 0 (a round run inside the local sort kernel by a v1 variant). */
void bench_append_gpu_sort_csv(const char *path, const GpuSortResult *r);

#endif
