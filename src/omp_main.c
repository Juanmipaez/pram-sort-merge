/* OpenMP programs on .u64 key files: times them and checks the output.
 *
 *   build/omp merge branchless|branchy A B [options]
 *        CREW MERGE; each processor merges its segment with that variant of
 *        SEQUENTIAL MERGE. A and B are sorted first (not timed).
 *
 *   --threads P  PRAM processors = OpenMP threads (default: omp_get_max_threads).
 *                A list such as 1-24,32,48 runs each p in turn on the same
 *                input (loaded and sorted once) and reports one row per p.
 *   --n N        use only the first ceil(N/2) keys of A and floor(N/2) of B.
 *                Accepts the suffixes k and M.
 *   --reps R     timed runs (default 5); the median is reported
 *   --csv PATH   append a result row to PATH (default results/cpu.csv)
 *   --no-csv     don't append
 *   --trace      for small inputs (at most TRACE_MAX keys): run once, untimed,
 *                and print the pivots, V, each Q(i) and the segment of C each
 *                processor writes, in the 1-based notation of the course notes
 *
 * Loading, sorting and the reference merge are never timed. For each p, the
 * timed runs follow at least WARMUP_S seconds of warm-up runs (see seq_main.c).
 *
 * Every run, the warm-up included, must equal SEQUENTIAL MERGE position by
 * position. The exit status is non-zero if any run differs.
 */
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bench.h"
#include "check.h"
#include "cli.h"
#include "crew_merge_omp.h"
#include "seq_merge.h"
#include "seq_sort.h"

#define MAX_REPS 1000
#define WARMUP_S 1.0
#define TRACE_MAX 1000
#define MAX_P_LIST 256

typedef struct {
    int threads[MAX_P_LIST];
    int n_threads;
    size_t n;          /* SIZE_MAX: all keys */
    int reps;
    const char *csv;   /* NULL: no row */
    int trace;
} Options;

static void usage(void)
{
    fprintf(stderr,
            "usage: omp merge branchless|branchy A B [options]\n"
            "options: --threads P  --n N  --reps R  --csv PATH  --no-csv  --trace\n");
    exit(2);
}

static void parse_options(int argc, char **argv, Options *o)
{
    *o = (Options){ .threads = { omp_get_max_threads() }, .n_threads = 1, .n = SIZE_MAX,
                    .reps = 5, .csv = "results/cpu.csv" };
    int i = 0;
    for (; i < argc && strncmp(argv[i], "--", 2) == 0; i++) {
        if (strcmp(argv[i], "--no-csv") == 0)
            o->csv = NULL;
        else if (strcmp(argv[i], "--trace") == 0)
            o->trace = 1;
        else if (i + 1 >= argc)
            usage();
        else if (strcmp(argv[i], "--threads") == 0)
            o->n_threads = cli_parse_list(argv[++i], o->threads, MAX_P_LIST);
        else if (strcmp(argv[i], "--n") == 0)
            o->n = cli_parse_count(argv[++i]);
        else if (strcmp(argv[i], "--reps") == 0)
            o->reps = (int)cli_parse_count(argv[++i]);
        else if (strcmp(argv[i], "--csv") == 0)
            o->csv = argv[++i];
        else
            usage();
    }
    if (i != argc || o->reps < 1 || o->reps > MAX_REPS)
        usage();
    for (int k = 0; k < o->n_threads; k++)
        if (o->threads[k] > 4096)
            usage();
    if (o->trace && o->n_threads != 1) {
        fprintf(stderr, "--trace takes a single --threads P\n");
        exit(2);
    }
}

static int run_merge(const char *variant, const char *path_a, const char *path_b,
                     const Options *o)
{
    SeqMergeFn *merge;
    if (strcmp(variant, "branchless") == 0)
        merge = seq_merge;
    else if (strcmp(variant, "branchy") == 0)
        merge = seq_merge_branchy;
    else
        usage();

    size_t r, s;
    uint64_t *a = cli_load(path_a, o->n == SIZE_MAX ? SIZE_MAX : o->n - o->n / 2, &r);
    uint64_t *b = cli_load(path_b, o->n == SIZE_MAX ? SIZE_MAX : o->n / 2, &s);
    seq_quicksort(a, r);
    seq_quicksort(b, s);
    uint64_t *want = cli_xmalloc((r + s) * sizeof *want);
    uint64_t *c = cli_xmalloc((r + s) * sizeof *c);
    seq_merge(a, r, b, s, want);

    if (o->trace) {
        if (r + s > TRACE_MAX) {
            fprintf(stderr, "--trace is for small inputs (at most %d keys; use --n)\n",
                    TRACE_MAX);
            exit(2);
        }
        CrewTrace t;
        crew_merge_omp(a, r, b, s, c, o->threads[0], merge, &t);
        crew_trace_print(&t, a, b, c);
        crew_trace_free(&t);
        size_t diff = check_first_diff(c, want, r + s);
        if (diff == r + s)
            printf("\ncheck: C equals SEQUENTIAL MERGE position by position (%zu keys)\n", r + s);
        else
            printf("\ncheck: FAILED, C differs from SEQUENTIAL MERGE at c%zu\n", diff + 1);
        free(a);
        free(b);
        free(want);
        free(c);
        return diff == r + s;
    }

    char dataset[2048], name[64];
    snprintf(dataset, sizeof dataset, "%s+%s", path_a, path_b);
    snprintf(name, sizeof name, "crew-merge-%s", variant);
    int all_ok = 1;
    for (int k = 0; k < o->n_threads; k++) {
        const int p = o->threads[k];
        double ms[MAX_REPS];
        int ok = 1;
        double warm_start = bench_now();
        for (int rep = -1; rep < o->reps; rep++) {   /* rep -1 is the warm-up */
            memset(c, 0, (r + s) * sizeof *c);
            double t0 = bench_now();
            crew_merge_omp(a, r, b, s, c, p, merge, NULL);
            double t = bench_now() - t0;
            ok &= check_first_diff(c, want, r + s) == r + s;
            if (rep >= 0)
                ms[rep] = t * 1e3;
            else if (bench_now() - warm_start < WARMUP_S)
                rep--;                               /* warm up again */
        }

        BenchResult res = { .implementation = "omp", .variant = name, .dataset = dataset,
                            .n = r + s, .threads = p, .reps = o->reps, .check_ok = ok };
        bench_stats(ms, o->reps, &res.median_ms, &res.min_ms, &res.max_ms);
        /* Every key is read once and written once (the binary searches are
         * O(p log n) reads and not counted). */
        res.gbps = res.median_ms > 0
                 ? 2.0 * (double)(r + s) * sizeof *c / (res.median_ms * 1e-3) / 1e9 : -1;
        cli_report(&res, ms, o->csv);
        all_ok &= ok;
    }
    free(a);
    free(b);
    free(want);
    free(c);
    return all_ok;
}

int main(int argc, char **argv)
{
    Options o;
    if (argc >= 5 && strcmp(argv[1], "merge") == 0) {
        parse_options(argc - 5, argv + 5, &o);
        return run_merge(argv[2], argv[3], argv[4], &o) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    usage();
}
