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
#include "keys.h"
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

static void put_key(uint64_t key)
{
    printf("%u#%u", key_value(key), key_index(key));
}

/* "a3..a7" or "a3" into buf. */
static void range(char *buf, size_t len, char list, size_t from, size_t to)
{
    if (to == from + 1)
        snprintf(buf, len, "%c%zu", list, from);
    else
        snprintf(buf, len, "%c%zu..%c%zu", list, from, list, to - 1);
}

/* "from a3..a7 and b1..b2", "from a3..a7 (none from B)", or "nothing". */
static void put_segment(size_t x0, size_t x1, size_t y0, size_t y1)
{
    char ra[64], rb[64];
    range(ra, sizeof ra, 'a', x0, x1);
    range(rb, sizeof rb, 'b', y0, y1);
    if (x1 > x0 && y1 > y0)
        printf("from %s and %s", ra, rb);
    else if (x1 > x0)
        printf("from %s (none from B)", ra);
    else
        printf("from %s (none from A)", rb);
}

static void print_trace(const CrewTrace *t, const uint64_t *a, const uint64_t *b,
                        const uint64_t *c)
{
    const int p = t->p;
    printf("CREW MERGE trace: r = %zu, s = %zu, p = %d\n", t->r, t->s, p);
    printf("Keys are printed as value#index (index: the record's row in its input, from 0).\n");

    printf("\nA, sorted:\n");
    for (size_t i = 0; i < t->r; i++) {
        printf("  a%-3zu = ", i + 1);
        put_key(a[i]);
        putchar('\n');
    }
    printf("B, sorted:\n");
    for (size_t i = 0; i < t->s; i++) {
        printf("  b%-3zu = ", i + 1);
        put_key(b[i]);
        putchar('\n');
    }

    /* Which processor wrote each position of C, and from where. */
    int *proc = cli_xmalloc((t->r + t->s + 1) * sizeof *proc);
    char *from = cli_xmalloc(t->r + t->s + 1);
    size_t *pos = cli_xmalloc((t->r + t->s + 1) * sizeof *pos);

    if (t->copy) {
        size_t n = t->r + t->s, chunk = (n + (size_t)p - 1) / (size_t)p;
        printf("\n%s is empty: C is a copy of %s, split into %d chunks of up to %zu keys.\n",
               t->r ? "B" : "A", t->r ? "A" : "B", p, chunk);
        for (size_t k = 1; k <= n; k++) {
            proc[k] = (int)((k - 1) / chunk) + 1;
            from[k] = t->r ? 'a' : 'b';
            pos[k] = k;
        }
    } else {
        printf("\nStep 1: pivots, ceil(r/p) = %zu, ceil(s/p) = %zu\n", t->ca, t->cb);
        if (p == 1)
            printf("  (none with p = 1)\n");
        for (int i = 1; i <= p - 1; i++) {
            printf("  P%-2d a'%d = a%zu = ", i, i, t->pa[i]);
            put_key(a[t->pa[i] - 1]);
            printf("    b'%d = b%zu = ", i, t->pb[i]);
            put_key(b[t->pb[i] - 1]);
            putchar('\n');
        }

        printf("\nStep 2: V, the pivots A' and B' merged\n");
        if (p == 1)
            printf("  (empty with p = 1)\n");
        for (int k = 1; k <= 2 * p - 2; k++) {
            printf("  V[%d] = (", k);
            put_key(t->v[k].value);
            printf(", %d, %c)", t->v[k].k, t->v[k].origin);
            if (k % 2 == 0)
                printf("   <- end of P%d, start of P%d", k / 2, k / 2 + 1);
            putchar('\n');
        }

        printf("\nStep 3: Q(i) and the segment of C each processor writes\n");
        for (int i = 1; i <= p; i++) {
            size_t x0 = t->qx[i], y0 = t->qy[i], x1 = t->qx[i + 1], y1 = t->qy[i + 1];
            size_t k0 = x0 + y0 - 1, k1 = x1 + y1 - 1;
            printf("  P%d (thread %d): Q(%d) = (%zu, %zu), ", i, t->thread[i], i, x0, y0);
            if (i < p) {
                printf("merges while the next key is < V[%d] = ", 2 * i);
                put_key(t->v[2 * i].value);
                putchar('\n');
            } else {
                printf("merges until A and B run out\n");
            }
            if (k1 > k0) {
                printf("      writes C[%zu..%zu] ", k0, k1 - 1);
                put_segment(x0, x1, y0, y1);
                putchar('\n');
            } else {
                printf("      writes nothing\n");
            }

            /* Replay the segment's merge to label every key it wrote. */
            size_t x = x0, y = y0;
            for (size_t k = k0; k < k1; k++) {
                int take_b = x >= x1 || (y < y1 && b[y - 1] < a[x - 1]);
                proc[k] = i;
                from[k] = take_b ? 'b' : 'a';
                pos[k] = take_b ? y++ : x++;
            }
        }
    }

    printf("\nC:\n");
    for (size_t k = 1; k <= t->r + t->s; k++) {
        char key[32];
        snprintf(key, sizeof key, "%u#%u", key_value(c[k - 1]), key_index(c[k - 1]));
        printf("  c%-3zu = %-16s (%c%zu, P%d)\n", k, key, from[k], pos[k], proc[k]);
    }
    free(proc);
    free(from);
    free(pos);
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
        print_trace(&t, a, b, c);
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
