/* OpenMP programs on .u64 key files: times them and checks the output.
 *
 *   build/omp merge branchless|branchy A B [options]
 *        CREW MERGE; each processor merges its segment with that variant of
 *        SEQUENTIAL MERGE. A and B are sorted first (not timed).
 *
 *   build/omp sort branchless|branchy FILE [options]
 *        CREW SORT: each processor sorts its chunk with QUICKSORT, then
 *        ceil(log2 p) rounds of CREW MERGE, whose processors merge their
 *        segments with that variant of SEQUENTIAL MERGE. Prints and records
 *        the median time of the local sort and of each round.
 *
 *   --threads P  PRAM processors = OpenMP threads (default: omp_get_max_threads).
 *                A list such as 1-24,32,48 runs each p in turn on the same
 *                input (loaded and sorted once) and reports one row per p.
 *   --n N        merge: use only the first ceil(N/2) keys of A and floor(N/2)
 *                of B; sort: the first N keys of FILE. Accepts k and M.
 *   --reps R     timed runs (default 5); the median is reported
 *   --csv PATH   append a result row to PATH (default results/cpu.csv for
 *                merge, results/cpu_sort.csv for sort, which has more columns)
 *   --no-csv     don't append
 *   --trace      for small inputs (at most TRACE_MAX keys): run once, untimed,
 *                and print the pivots, V, each Q(i) and the segment of C each
 *                processor writes, in the 1-based notation of the course notes
 *                (sort: for every merge of every round, after each chunk)
 *   --trace-json PATH  merge only: like --trace, but write the trace as JSON
 *                to PATH ("-" for stdout) for viz/index.html (format in
 *                crew_trace.h). Can be given with --trace unless PATH is "-".
 *
 * Loading, sorting the merge inputs, the reference merge and restoring the
 * sort's input are never timed. For each p, the timed runs follow at least
 * WARMUP_S seconds of warm-up runs (see seq_main.c).
 *
 * Every run, the warm-up included, is checked: a merge must equal SEQUENTIAL
 * MERGE position by position; a sort must be sorted, with the same count and
 * hash as its input. The exit status is non-zero if any run fails.
 */
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bench.h"
#include "check.h"
#include "cli.h"
#include "crew_merge_omp.h"
#include "crew_sort_omp.h"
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
    const char *trace_json;   /* NULL: none */
} Options;

static char *command_line;    /* recorded in --trace-json output */

_Noreturn static void usage(void)
{
    fprintf(stderr,
            "usage: omp merge branchless|branchy A B [options]\n"
            "       omp sort branchless|branchy FILE [options]\n"
            "options: --threads P  --n N  --reps R  --csv PATH  --no-csv  --trace\n"
            "         --trace-json PATH (merge)\n");
    exit(2);
}

static void parse_options(int argc, char **argv, Options *o, const char *csv)
{
    *o = (Options){ .threads = { omp_get_max_threads() }, .n_threads = 1, .n = SIZE_MAX,
                    .reps = 5, .csv = csv };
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
        else if (strcmp(argv[i], "--trace-json") == 0)
            o->trace_json = argv[++i];
        else
            usage();
    }
    if (i != argc || o->reps < 1 || o->reps > MAX_REPS)
        usage();
    for (int k = 0; k < o->n_threads; k++)
        if (o->threads[k] > 4096)
            usage();
    if ((o->trace || o->trace_json) && o->n_threads != 1) {
        fprintf(stderr, "--trace and --trace-json take a single --threads P\n");
        exit(2);
    }
    if (o->trace && o->trace_json && strcmp(o->trace_json, "-") == 0) {
        fprintf(stderr, "--trace prints to stdout: give --trace-json a file\n");
        exit(2);
    }
}

static SeqMergeFn *merge_variant(const char *variant)
{
    if (strcmp(variant, "branchless") == 0)
        return seq_merge;
    if (strcmp(variant, "branchy") == 0)
        return seq_merge_branchy;
    usage();
}

static int run_merge(const char *variant, const char *path_a, const char *path_b,
                     const Options *o)
{
    SeqMergeFn *merge = merge_variant(variant);

    size_t r, s;
    uint64_t *a = cli_load(path_a, o->n == SIZE_MAX ? SIZE_MAX : o->n - o->n / 2, &r);
    uint64_t *b = cli_load(path_b, o->n == SIZE_MAX ? SIZE_MAX : o->n / 2, &s);
    seq_quicksort(a, r);
    seq_quicksort(b, s);
    uint64_t *want = cli_xmalloc((r + s) * sizeof *want);
    uint64_t *c = cli_xmalloc((r + s) * sizeof *c);
    seq_merge(a, r, b, s, want);

    if (o->trace || o->trace_json) {
        if (r + s > TRACE_MAX) {
            fprintf(stderr, "--trace is for small inputs (at most %d keys; use --n)\n",
                    TRACE_MAX);
            exit(2);
        }
        CrewTrace t;
        crew_merge_omp(a, r, b, s, c, o->threads[0], merge, &t);
        size_t diff = check_first_diff(c, want, r + s);
        if (o->trace_json) {
            FILE *f = cli_open_out(o->trace_json);
            crew_trace_json(f, &t, a, b, c, cli_float_values(path_a), diff == r + s,
                            command_line);
            cli_close_out(f, o->trace_json);
        }
        /* With JSON on stdout, the check goes to stderr. */
        FILE *msg = o->trace || !o->trace_json || strcmp(o->trace_json, "-") ? stdout : stderr;
        if (o->trace)
            crew_trace_print(&t, a, b, c);
        crew_trace_free(&t);
        if (diff == r + s)
            fprintf(msg, "%scheck: C equals SEQUENTIAL MERGE position by position (%zu keys)\n",
                    o->trace ? "\n" : "", r + s);
        else
            fprintf(msg, "%scheck: FAILED, C differs from SEQUENTIAL MERGE at c%zu\n",
                    o->trace ? "\n" : "", diff + 1);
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

static void print_times(const char *label, const double *ms, int reps)
{
    printf("  %-8s", label);
    for (int i = 0; i < reps; i++)
        printf(" %.3f", ms[i]);
    printf(" ms\n");
}

static int run_sort(const char *variant, const char *path, const Options *o)
{
    SeqMergeFn *merge = merge_variant(variant);
    size_t n;
    uint64_t *keys = cli_load(path, o->n, &n);
    const uint64_t want = check_hash(keys, n);
    uint64_t *a = cli_xmalloc(n * sizeof *a), *tmp = cli_xmalloc(n * sizeof *tmp);
    for (int k = 0; k < o->n_threads; k++) {
        if (o->threads[k] > CREW_SORT_OMP_MAX_P) {
            fprintf(stderr, "--threads: p is at most %d\n", CREW_SORT_OMP_MAX_P);
            exit(2);
        }
    }

    if (o->trace) {
        if (n > TRACE_MAX) {
            fprintf(stderr, "--trace is for small inputs (at most %d keys; use --n)\n",
                    TRACE_MAX);
            exit(2);
        }
        CrewSortTrace t;
        memcpy(a, keys, n * sizeof *a);
        const uint64_t *out = crew_sort_omp(a, tmp, n, o->threads[0], merge, NULL, &t);
        crew_sort_trace_print(&t, cli_float_values(path));
        crew_sort_trace_free(&t);
        int ok = check_sorted(out, n) && check_hash(out, n) == want;
        printf("\ncheck: %s\n", ok ? "sorted, same count and hash as the input"
                                    : "FAILED, not sorted or not a permutation of the input");
        free(keys);
        free(a);
        free(tmp);
        return ok;
    }

    char name[64];
    snprintf(name, sizeof name, "crew-sort-%s", variant);
    int all_ok = 1;
    static double total[MAX_REPS], local[MAX_REPS], vs[MAX_REPS], ms[MAX_REPS],
                  round[CREW_SORT_OMP_MAX_ROUNDS][MAX_REPS];
    for (int k = 0; k < o->n_threads; k++) {
        const int p = o->threads[k], rounds = crew_sort_rounds(p);
        int ok = 1;
        double warm_start = bench_now();
        for (int rep = -1; rep < o->reps; rep++) {   /* rep -1 is the warm-up */
            memcpy(a, keys, n * sizeof *a);
            CrewSortOmpTimes t;
            const uint64_t *out = crew_sort_omp(a, tmp, n, p, merge, &t, NULL);
            ok &= check_sorted(out, n) && check_hash(out, n) == want;
            if (rep >= 0) {
                total[rep] = t.total_ms;
                local[rep] = t.local_ms;
                vs[rep] = ms[rep] = 0;
                for (int u = 0; u < rounds; u++) {
                    vs[rep] += t.v_ms[u];
                    ms[rep] += t.merge_ms[u];
                    round[u][rep] = t.v_ms[u] + t.merge_ms[u];
                }
            } else if (bench_now() - warm_start < WARMUP_S) {
                rep--;                               /* warm up again */
            }
        }

        double round_ms[CREW_SORT_OMP_MAX_ROUNDS], unused;
        OmpSortResult res = { .implementation = "omp", .variant = name, .dataset = path,
                              .n = n, .threads = p, .chunk = crew_chunk(n, p),
                              .rounds = rounds, .reps = o->reps, .round_ms = round_ms,
                              .check_ok = ok };
        bench_stats(total, o->reps, &res.median_ms, &res.min_ms, &res.max_ms);
        bench_stats(local, o->reps, &res.local_ms, &unused, &unused);
        bench_stats(vs, o->reps, &res.v_ms, &unused, &unused);
        bench_stats(ms, o->reps, &res.merge_ms, &unused, &unused);
        for (int u = 0; u < rounds; u++)
            bench_stats(round[u], o->reps, &round_ms[u], &unused, &unused);

        printf("omp %s  %s  n=%zu  threads=%d (%zu keys each, %d rounds)\n", name, path, n, p,
               res.chunk, rounds);
        print_times("times:", total, o->reps);
        printf("  median %.3f ms (min %.3f, max %.3f): local sort %.3f + pivots %.3f"
               " + merges %.3f  check: %s\n", res.median_ms, res.min_ms, res.max_ms,
               res.local_ms, res.v_ms, res.merge_ms, ok ? "ok" : "FAILED");
        if (rounds > 0) {
            printf("  rounds:");
            for (int u = 0; u < rounds; u++)
                printf(" %.3f", round_ms[u]);
            printf(" ms\n");
        }
        if (o->csv)
            bench_append_omp_sort_csv(o->csv, &res);
        all_ok &= ok;
    }
    free(keys);
    free(a);
    free(tmp);
    return all_ok;
}

int main(int argc, char **argv)
{
    Options o;
    command_line = cli_command_line(argc, argv);
    if (argc >= 5 && strcmp(argv[1], "merge") == 0) {
        parse_options(argc - 5, argv + 5, &o, "results/cpu.csv");
        return run_merge(argv[2], argv[3], argv[4], &o) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc >= 4 && strcmp(argv[1], "sort") == 0) {
        parse_options(argc - 4, argv + 4, &o, "results/cpu_sort.csv");
        if (o.trace_json) {
            fprintf(stderr, "--trace-json is for merge (sort traces print with --trace)\n");
            exit(2);
        }
        return run_sort(argv[2], argv[3], &o) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    usage();
}
