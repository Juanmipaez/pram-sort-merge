/* GPU programs on .u64 key files: times them and checks the output.
 *
 *   build/cuda merge A B [options]
 *        CREW MERGE on the GPU, one PRAM processor per CUDA thread.
 *        A and B are sorted first (not timed).
 *
 *   --launch L   launch configurations, blocks x threads per block, such as
 *                32x128 (the default) or a list like 8x32,32x128,256x256.
 *                Each one runs in turn on the same input (loaded and sorted
 *                once) and reports one row.
 *   --n N        use only the first ceil(N/2) keys of A and floor(N/2) of B.
 *                Accepts the suffixes k and M.
 *   --reps R     timed runs (default 5); the medians are reported
 *   --csv PATH   append a result row to PATH (default results/gpu.csv)
 *   --no-csv     don't append
 *   --trace      for small inputs (at most TRACE_MAX keys): run once, untimed,
 *                and print the pivots, V, each Q(i) and the segment of C each
 *                processor writes, as build/omp merge --trace does
 *   --trace-json PATH  like --trace, but write the trace as JSON to PATH ("-"
 *                for stdout) for viz/index.html, as build/omp merge does
 *
 *   build/cuda sort FILE [--launch BxT[,BxT...]] [--variant V[,V...]] [--n N]
 *                        [--reps R] [--csv PATH | --no-csv] [--trace]
 *        CREW SORT on the GPU, one PRAM processor per CUDA thread, on the
 *        first N keys of FILE (all by default). --launch, --n and --reps as
 *        for merge; rows go to results/gpu_sort.csv by default, with the
 *        local sort and each merge round timed separately. --trace (at most
 *        TRACE_MAX keys, one launch): run once, untimed, and print each
 *        processor's chunk and every merge of every round (pivots, V, Q(i)
 *        and segments). Values print as floats if the meta.json next to FILE
 *        says float32 (the flights).
 *        --variant: how the sort runs on the GPU (crew_sort_cuda.h): v0 (the
 *        default), net, block, shared, shared-net, or a list; every launch
 *        runs with every variant, one row each (variant column "crew-sort"
 *        for v0, "crew-sort-<name>" for the others). A launch a variant can't
 *        run (its keys don't fit in shared memory) is skipped with a message.
 *        For block and shared, local_sort_ms includes the in-block rounds,
 *        whose round_ms entries are empty.
 *
 *   build/cuda libsort FILE [--lib L[,L...]] [--n N] [--reps R]
 *                           [--csv PATH | --no-csv]
 *        Library GPU sorts on the same keys (baselines_gpu.h): thrust,
 *        thrust-merge, cub-radix, cub-merge, or a list (default: all four).
 *        One row each in results/gpu_sort.csv, variant = the library name,
 *        blocks, threads, chunk and rounds 0, the library call in kernel_ms
 *        (local_sort_ms, v_ms and merge_ms empty). Same warm-up, check and
 *        medians as sort.
 *
 *   build/cuda bandwidth [--n N] [--reps R] [--csv PATH | --no-csv]
 *        Device-memory bandwidth (read, write and copy kernels, device to
 *        device cudaMemcpy) and PCIe bandwidth (host to device and back, from
 *        page-locked memory) on arrays of N keys (default 2^27 = 1 GiB).
 *        One row per probe; its time is in the kernel_ms columns.
 *
 * Each timed merge copies A and B to the GPU, runs the two kernels and copies
 * C back; cudaEvents time each phase. A, B and C live in page-locked host
 * memory. Loading, sorting and the reference merge are never timed. For each
 * launch, the timed runs follow at least WARMUP_S seconds of warm-up runs.
 *
 * Every run, the warm-up included, is checked: a merge must equal SEQUENTIAL
 * MERGE position by position; a sort must give non-decreasing keys with the
 * input's count and hash. The exit status is non-zero if any run fails.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bandwidth_gpu.h"
#include "baselines_gpu.h"
#include "bench.h"
#include "check.h"
#include "cli.h"
#include "crew_merge_cuda.h"
#include "crew_sort_cuda.h"
#include "gpu.h"
#include "seq_merge.h"
#include "seq_sort.h"

#define MAX_REPS 1000
#define WARMUP_S 1.0
#define TRACE_MAX 1000
#define MAX_LAUNCHES 512
#define BW_DEFAULT_N ((size_t)1 << 27)

typedef struct {
    int blocks[MAX_LAUNCHES], threads[MAX_LAUNCHES];
    int n_launches;
    CrewSortVariant variants[CREW_SORT_N_VARIANTS];
    int n_variants;
    GpuLibSortKind libs[GPU_LIB_N];
    int n_libs;
    size_t n;          /* SIZE_MAX: all keys (merge, sort) or BW_DEFAULT_N (bandwidth) */
    int reps;
    const char *csv;   /* NULL: no row */
    int trace;
    const char *trace_json;   /* merge: NULL for none */
} Options;

static char *command_line;    /* recorded in --trace-json output */

static void usage(void)
{
    fprintf(stderr,
            "usage: cuda merge A B [--launch BxT[,BxT...]] [--n N] [--reps R]\n"
            "                      [--csv PATH | --no-csv] [--trace] [--trace-json PATH]\n"
            "       cuda sort FILE [--launch BxT[,BxT...]] [--variant V[,V...]] [--n N]\n"
            "                      [--reps R] [--csv PATH | --no-csv] [--trace]\n"
            "                      (V: v0 net block shared shared-net)\n"
            "       cuda libsort FILE [--lib L[,L...]] [--n N] [--reps R]\n"
            "                      [--csv PATH | --no-csv]\n"
            "                      (L: thrust thrust-merge cub-radix cub-merge)\n"
            "       cuda bandwidth [--n N] [--reps R] [--csv PATH | --no-csv]\n");
    exit(2);
}

/* "32x128,8x32" into o->blocks, o->threads. */
static void parse_launches(const char *s, Options *o)
{
    const char *p = s;
    o->n_launches = 0;
    for (;;) {
        char *end;
        long b = strtol(p, &end, 10), t = 0;
        if (end == p || *end != 'x')
            break;
        const char *q = end + 1;
        t = strtol(q, &end, 10);
        if (end == q || b < 1 || t < 1 || t > 1024 || b * t > CREW_CUDA_MAX_P
            || o->n_launches == MAX_LAUNCHES)
            break;
        o->blocks[o->n_launches] = (int)b;
        o->threads[o->n_launches++] = (int)t;
        if (*end == '\0')
            return;
        if (*end != ',')
            break;
        p = end + 1;
    }
    fprintf(stderr, "not a list of launches BLOCKSxTHREADS (threads <= 1024, p <= %d): %s\n",
            CREW_CUDA_MAX_P, s);
    exit(2);
}

/* "v0,shared" into o->variants. */
static void parse_variants(const char *s, Options *o)
{
    o->n_variants = 0;
    const char *p = s;
    while (*p) {
        size_t len = strcspn(p, ",");
        int found = -1;
        for (int v = 0; v < CREW_SORT_N_VARIANTS; v++)
            if (strlen(CREW_SORT_VARIANT_NAMES[v]) == len
                && strncmp(p, CREW_SORT_VARIANT_NAMES[v], len) == 0)
                found = v;
        if (found < 0 || o->n_variants == CREW_SORT_N_VARIANTS) {
            fprintf(stderr, "not a list of variants (v0 net block shared shared-net): %s\n", s);
            exit(2);
        }
        o->variants[o->n_variants++] = (CrewSortVariant)found;
        p += len;
        if (*p == ',')
            p++;
    }
    if (o->n_variants == 0) {
        fprintf(stderr, "--variant needs at least one variant\n");
        exit(2);
    }
}

/* "thrust,cub-radix" into o->libs. */
static void parse_libs(const char *s, Options *o)
{
    o->n_libs = 0;
    const char *p = s;
    while (*p) {
        size_t len = strcspn(p, ",");
        int found = -1;
        for (int v = 0; v < GPU_LIB_N; v++)
            if (strlen(GPU_LIB_NAMES[v]) == len && strncmp(p, GPU_LIB_NAMES[v], len) == 0)
                found = v;
        if (found < 0 || o->n_libs == GPU_LIB_N) {
            fprintf(stderr, "not a list of libraries (thrust thrust-merge cub-radix cub-merge): %s\n",
                    s);
            exit(2);
        }
        o->libs[o->n_libs++] = (GpuLibSortKind)found;
        p += len;
        if (*p == ',')
            p++;
    }
    if (o->n_libs == 0) {
        fprintf(stderr, "--lib needs at least one library\n");
        exit(2);
    }
}

typedef enum { CMD_MERGE, CMD_SORT, CMD_LIBSORT, CMD_BANDWIDTH } Command;

static void parse_options(int argc, char **argv, Options *o, Command cmd)
{
    const int launches = cmd == CMD_MERGE || cmd == CMD_SORT;
    memset(o, 0, sizeof *o);
    o->blocks[0] = 32;
    o->threads[0] = 128;
    o->n_launches = 1;
    o->variants[0] = CREW_SORT_V0;
    o->n_variants = 1;
    for (int v = 0; v < GPU_LIB_N; v++)
        o->libs[v] = (GpuLibSortKind)v;
    o->n_libs = GPU_LIB_N;
    o->n = SIZE_MAX;
    o->reps = 5;
    o->csv = cmd == CMD_SORT || cmd == CMD_LIBSORT ? "results/gpu_sort.csv" : "results/gpu.csv";
    int i = 0;
    for (; i < argc && strncmp(argv[i], "--", 2) == 0; i++) {
        if (strcmp(argv[i], "--no-csv") == 0)
            o->csv = NULL;
        else if (launches && strcmp(argv[i], "--trace") == 0)
            o->trace = 1;
        else if (i + 1 >= argc)
            usage();
        else if (launches && strcmp(argv[i], "--launch") == 0)
            parse_launches(argv[++i], o);
        else if (cmd == CMD_SORT && strcmp(argv[i], "--variant") == 0)
            parse_variants(argv[++i], o);
        else if (cmd == CMD_LIBSORT && strcmp(argv[i], "--lib") == 0)
            parse_libs(argv[++i], o);
        else if (strcmp(argv[i], "--n") == 0)
            o->n = cli_parse_count(argv[++i]);
        else if (strcmp(argv[i], "--reps") == 0)
            o->reps = (int)cli_parse_count(argv[++i]);
        else if (strcmp(argv[i], "--csv") == 0)
            o->csv = argv[++i];
        else if (cmd == CMD_MERGE && strcmp(argv[i], "--trace-json") == 0)
            o->trace_json = argv[++i];
        else
            usage();
    }
    if (i != argc || o->reps < 1 || o->reps > MAX_REPS)
        usage();
    if ((o->trace || o->trace_json) && (o->n_launches != 1 || o->n_variants != 1)) {
        fprintf(stderr, "--trace takes a single --launch BxT and a single --variant\n");
        exit(2);
    }
    if (o->trace && o->trace_json && strcmp(o->trace_json, "-") == 0) {
        fprintf(stderr, "--trace prints to stdout: give --trace-json a file\n");
        exit(2);
    }
}

/* Median, min and max of x[0..n) into the three outputs. */
static void stats3(const double *x, int n, double *med, double *min, double *max)
{
    double unused;
    bench_stats(x, n, med, min ? min : &unused, max ? max : &unused);
}

static void print_times(const char *label, const double *ms, int reps)
{
    printf("  %-8s", label);
    for (int i = 0; i < reps; i++)
        printf(" %.3f", ms[i]);
    putchar('\n');
}

static int run_merge(const char *path_a, const char *path_b, const Options *o)
{
    if (!gpu_available()) {
        fprintf(stderr, "no CUDA device\n");
        exit(EXIT_FAILURE);
    }
    size_t r, s;
    uint64_t *a = cli_load(path_a, o->n == SIZE_MAX ? SIZE_MAX : o->n - o->n / 2, &r);
    uint64_t *b = cli_load(path_b, o->n == SIZE_MAX ? SIZE_MAX : o->n / 2, &s);
    const size_t n = r + s;
    seq_quicksort(a, r);
    seq_quicksort(b, s);
    uint64_t *want = cli_xmalloc(n * sizeof *want);
    seq_merge(a, r, b, s, want);

    /* Page-locked copies of the inputs and the output. */
    uint64_t *ha = gpu_host_alloc(r * sizeof *ha), *hb = gpu_host_alloc(s * sizeof *hb);
    uint64_t *hc = gpu_host_alloc(n * sizeof *hc);
    memcpy(ha, a, r * sizeof *ha);
    memcpy(hb, b, s * sizeof *hb);
    free(a);
    free(b);
    CrewCuda *g = crew_cuda_create(r, s);

    char gpu[256], cuda[256];
    gpu_describe(gpu, sizeof gpu, cuda, sizeof cuda);

    if (o->trace || o->trace_json) {
        if (n > TRACE_MAX) {
            fprintf(stderr, "--trace is for small inputs (at most %d keys; use --n)\n",
                    TRACE_MAX);
            exit(2);
        }
        CrewTrace t;
        crew_cuda_merge(g, ha, hb, hc, o->blocks[0], o->threads[0], NULL, &t);
        size_t diff = check_first_diff(hc, want, n);
        if (o->trace_json) {
            FILE *f = cli_open_out(o->trace_json);
            crew_trace_json(f, &t, ha, hb, hc, cli_float_values(path_a), diff == n,
                            command_line);
            cli_close_out(f, o->trace_json);
        }
        /* With JSON on stdout, the check goes to stderr. */
        FILE *msg = o->trace || strcmp(o->trace_json, "-") ? stdout : stderr;
        if (o->trace) {
            printf("%s (%s)\n", gpu, cuda);
            crew_trace_print(&t, ha, hb, hc);
        }
        crew_trace_free(&t);
        if (diff == n)
            fprintf(msg, "%scheck: C equals SEQUENTIAL MERGE position by position (%zu keys)\n",
                    o->trace ? "\n" : "", n);
        else
            fprintf(msg, "%scheck: FAILED, C differs from SEQUENTIAL MERGE at c%zu\n",
                    o->trace ? "\n" : "", diff + 1);
        crew_cuda_destroy(g);
        gpu_host_free(ha);
        gpu_host_free(hb);
        gpu_host_free(hc);
        free(want);
        return diff == n;
    }

    char dataset[2048];
    snprintf(dataset, sizeof dataset, "%s+%s", path_a, path_b);
    int all_ok = 1;
    static double h2d[MAX_REPS], vk[MAX_REPS], mk[MAX_REPS], d2h[MAX_REPS], kern[MAX_REPS],
                  total[MAX_REPS];
    for (int k = 0; k < o->n_launches; k++) {
        const int blocks = o->blocks[k], threads = o->threads[k];
        int ok = 1;
        double warm_start = bench_now();
        for (int rep = -1; rep < o->reps; rep++) {   /* rep -1 is the warm-up */
            memset(hc, 0, n * sizeof *hc);
            CrewCudaTimes t;
            crew_cuda_merge(g, ha, hb, hc, blocks, threads, &t, NULL);
            ok &= check_first_diff(hc, want, n) == n;
            if (rep >= 0) {
                h2d[rep] = t.h2d_ms;
                vk[rep] = t.v_ms;
                mk[rep] = t.merge_ms;
                d2h[rep] = t.d2h_ms;
                kern[rep] = (double)t.v_ms + t.merge_ms;
                total[rep] = t.total_ms;
            } else if (bench_now() - warm_start < WARMUP_S) {
                rep--;                               /* warm up again */
            }
        }

        GpuBenchResult res = { .implementation = "cuda", .variant = "crew-merge",
                               .dataset = dataset, .n = n, .blocks = blocks,
                               .threads_per_block = threads, .reps = o->reps,
                               .check_ok = ok, .gpu = gpu, .cuda = cuda };
        stats3(h2d, o->reps, &res.h2d_ms, NULL, NULL);
        stats3(vk, o->reps, &res.v_ms, NULL, NULL);
        stats3(mk, o->reps, &res.merge_ms, NULL, NULL);
        stats3(d2h, o->reps, &res.d2h_ms, NULL, NULL);
        stats3(kern, o->reps, &res.kernel_ms, &res.kernel_min_ms, &res.kernel_max_ms);
        stats3(total, o->reps, &res.total_ms, &res.total_min_ms, &res.total_max_ms);
        /* Every key is read once and written once, as for build/omp. */
        res.gbps = res.kernel_ms > 0 ? 2.0 * (double)n * sizeof *hc / (res.kernel_ms * 1e-3) / 1e9
                                     : -1;

        printf("cuda crew-merge  %s  n=%zu  %dx%d (p=%lld)\n", dataset, n, blocks, threads,
               (long long)blocks * threads);
        print_times("kernels:", kern, o->reps);
        print_times("total:", total, o->reps);
        printf("  median: kernels %.3f ms (V %.3f + merge %.3f), %.2f GB/s;"
               " h2d %.3f, d2h %.3f, total %.3f ms  check: %s\n",
               res.kernel_ms, res.v_ms, res.merge_ms, res.gbps, res.h2d_ms, res.d2h_ms,
               res.total_ms, ok ? "ok" : "FAILED");
        if (o->csv)
            bench_append_gpu_csv(o->csv, &res);
        all_ok &= ok;
    }
    crew_cuda_destroy(g);
    gpu_host_free(ha);
    gpu_host_free(hb);
    gpu_host_free(hc);
    free(want);
    return all_ok;
}

static int run_sort(const char *path, const Options *o)
{
    if (!gpu_available()) {
        fprintf(stderr, "no CUDA device\n");
        exit(EXIT_FAILURE);
    }
    size_t n;
    uint64_t *keys = cli_load(path, o->n, &n);
    const uint64_t want = check_hash(keys, n);
    uint64_t *in = gpu_host_alloc(n * sizeof *in), *out = gpu_host_alloc(n * sizeof *out);
    memcpy(in, keys, n * sizeof *in);
    free(keys);
    CrewSortCuda *g = crew_sort_cuda_create(n);

    char gpu[256], cuda[256];
    gpu_describe(gpu, sizeof gpu, cuda, sizeof cuda);

    if (o->trace) {
        if (n > TRACE_MAX) {
            fprintf(stderr, "--trace is for small inputs (at most %d keys; use --n)\n",
                    TRACE_MAX);
            exit(2);
        }
        char why[256];
        if (!crew_sort_cuda_supported(g, o->blocks[0], o->threads[0], o->variants[0], why,
                                      sizeof why)) {
            fprintf(stderr, "%s\n", why);
            exit(2);
        }
        CrewSortTrace t;
        crew_sort_cuda_sort(g, in, out, o->blocks[0], o->threads[0], o->variants[0], NULL, &t);
        printf("%s (%s)\n", gpu, cuda);
        crew_sort_trace_print(&t, cli_float_values(path));
        crew_sort_trace_free(&t);
        int ok = check_sorted(out, n) && check_hash(out, n) == want;
        printf("\ncheck: %s\n", ok ? "sorted, same count and hash as the input"
                                    : "FAILED, not sorted or not a permutation of the input");
        crew_sort_cuda_destroy(g);
        gpu_host_free(in);
        gpu_host_free(out);
        return ok;
    }

    int all_ok = 1;
    static double h2d[MAX_REPS], local[MAX_REPS], vk[MAX_REPS], mk[MAX_REPS], d2h[MAX_REPS],
                  kern[MAX_REPS], total[MAX_REPS], round[CREW_SORT_MAX_ROUNDS][MAX_REPS];
    for (int k = 0; k < o->n_launches * o->n_variants; k++) {
        const int blocks = o->blocks[k / o->n_variants], threads = o->threads[k / o->n_variants];
        const int p = blocks * threads, rounds = crew_sort_rounds(p);
        const CrewSortVariant variant = o->variants[k % o->n_variants];
        const char *vname = CREW_SORT_VARIANT_NAMES[variant];
        char why[256], variant_col[64];
        if (!crew_sort_cuda_supported(g, blocks, threads, variant, why, sizeof why)) {
            fprintf(stderr, "skipping %dx%d: %s\n", blocks, threads, why);
            continue;
        }
        snprintf(variant_col, sizeof variant_col, variant == CREW_SORT_V0 ? "crew-sort"
                                                                         : "crew-sort-%s",
                 vname);
        const int block_rounds = crew_sort_cuda_block_rounds(variant, p, threads);
        int ok = 1;
        double warm_start = bench_now();
        for (int rep = -1; rep < o->reps; rep++) {   /* rep -1 is the warm-up */
            memset(out, 0, n * sizeof *out);
            CrewSortCudaTimes t;
            crew_sort_cuda_sort(g, in, out, blocks, threads, variant, &t, NULL);
            ok &= check_sorted(out, n) && check_hash(out, n) == want;
            if (rep >= 0) {
                h2d[rep] = t.h2d_ms;
                local[rep] = t.local_ms;
                vk[rep] = mk[rep] = 0;
                for (int u = 0; u < block_rounds; u++)
                    round[u][rep] = -1;     /* inside local_ms */
                for (int u = block_rounds; u < rounds; u++) {
                    vk[rep] += t.v_ms[u];
                    mk[rep] += t.merge_ms[u];
                    round[u][rep] = (double)t.v_ms[u] + t.merge_ms[u];
                }
                d2h[rep] = t.d2h_ms;
                kern[rep] = t.kernel_ms;
                total[rep] = t.total_ms;
            } else if (bench_now() - warm_start < WARMUP_S) {
                rep--;                               /* warm up again */
            }
        }

        double round_ms[CREW_SORT_MAX_ROUNDS];
        GpuSortResult res = { .implementation = "cuda", .variant = variant_col,
                              .dataset = path, .n = n, .blocks = blocks,
                              .threads_per_block = threads, .chunk = (n + p - 1) / p,
                              .rounds = rounds, .reps = o->reps, .round_ms = round_ms,
                              .check_ok = ok, .gpu = gpu, .cuda = cuda };
        stats3(h2d, o->reps, &res.h2d_ms, NULL, NULL);
        stats3(local, o->reps, &res.local_ms, NULL, NULL);
        stats3(vk, o->reps, &res.v_ms, NULL, NULL);
        stats3(mk, o->reps, &res.merge_ms, NULL, NULL);
        stats3(d2h, o->reps, &res.d2h_ms, NULL, NULL);
        stats3(kern, o->reps, &res.kernel_ms, &res.kernel_min_ms, &res.kernel_max_ms);
        stats3(total, o->reps, &res.total_ms, &res.total_min_ms, &res.total_max_ms);
        for (int u = 0; u < rounds; u++)
            stats3(round[u], o->reps, &round_ms[u], NULL, NULL);

        printf("cuda crew-sort %s  %s  n=%zu  %dx%d (p=%d, %zu keys each, %d rounds, %d in-block)\n",
               vname, path, n, blocks, threads, p, res.chunk, rounds, block_rounds);
        print_times("kernels:", kern, o->reps);
        print_times("total:", total, o->reps);
        printf("  median: kernels %.3f ms (local sort%s %.3f + V %.3f + merges %.3f);"
               " h2d %.3f, d2h %.3f, total %.3f ms  check: %s\n",
               res.kernel_ms, block_rounds ? " + in-block rounds" : "", res.local_ms, res.v_ms,
               res.merge_ms, res.h2d_ms, res.d2h_ms, res.total_ms, ok ? "ok" : "FAILED");
        if (rounds > 0) {
            printf("  rounds:");
            for (int u = 0; u < rounds; u++)
                if (round_ms[u] < 0)
                    printf(" -");
                else
                    printf(" %.3f", round_ms[u]);
            printf(" ms\n");
        }
        if (o->csv)
            bench_append_gpu_sort_csv(o->csv, &res);
        all_ok &= ok;
    }
    crew_sort_cuda_destroy(g);
    gpu_host_free(in);
    gpu_host_free(out);
    return all_ok;
}

static int run_libsort(const char *path, const Options *o)
{
    if (!gpu_available()) {
        fprintf(stderr, "no CUDA device\n");
        exit(EXIT_FAILURE);
    }
    size_t n;
    uint64_t *keys = cli_load(path, o->n, &n);
    const uint64_t want = check_hash(keys, n);
    uint64_t *in = gpu_host_alloc(n * sizeof *in), *out = gpu_host_alloc(n * sizeof *out);
    memcpy(in, keys, n * sizeof *in);
    free(keys);
    GpuLibSort *g = gpu_lib_sort_create(n);

    char gpu[256], cuda[256];
    gpu_describe(gpu, sizeof gpu, cuda, sizeof cuda);

    int all_ok = 1;
    static double h2d[MAX_REPS], sort[MAX_REPS], d2h[MAX_REPS], total[MAX_REPS];
    for (int k = 0; k < o->n_libs; k++) {
        const GpuLibSortKind kind = o->libs[k];
        int ok = 1;
        double warm_start = bench_now();
        for (int rep = -1; rep < o->reps; rep++) {   /* rep -1 is the warm-up */
            memset(out, 0, n * sizeof *out);
            GpuLibSortTimes t;
            gpu_lib_sort(g, in, out, n, kind, &t);
            ok &= check_sorted(out, n) && check_hash(out, n) == want;
            if (rep >= 0) {
                h2d[rep] = t.h2d_ms;
                sort[rep] = t.sort_ms;
                d2h[rep] = t.d2h_ms;
                total[rep] = t.total_ms;
            } else if (bench_now() - warm_start < WARMUP_S) {
                rep--;                               /* warm up again */
            }
        }

        GpuSortResult res = { .implementation = "cuda", .variant = GPU_LIB_NAMES[kind],
                              .dataset = path, .n = n, .reps = o->reps, .local_ms = -1,
                              .v_ms = -1, .merge_ms = -1, .check_ok = ok, .gpu = gpu,
                              .cuda = cuda };
        stats3(h2d, o->reps, &res.h2d_ms, NULL, NULL);
        stats3(d2h, o->reps, &res.d2h_ms, NULL, NULL);
        stats3(sort, o->reps, &res.kernel_ms, &res.kernel_min_ms, &res.kernel_max_ms);
        stats3(total, o->reps, &res.total_ms, &res.total_min_ms, &res.total_max_ms);

        printf("cuda %s  %s  n=%zu\n", GPU_LIB_NAMES[kind], path, n);
        print_times("sort:", sort, o->reps);
        print_times("total:", total, o->reps);
        printf("  median: sort %.3f ms; h2d %.3f, d2h %.3f, total %.3f ms  check: %s\n",
               res.kernel_ms, res.h2d_ms, res.d2h_ms, res.total_ms, ok ? "ok" : "FAILED");
        if (o->csv)
            bench_append_gpu_sort_csv(o->csv, &res);
        all_ok &= ok;
    }
    gpu_lib_sort_destroy(g);
    gpu_host_free(in);
    gpu_host_free(out);
    return all_ok;
}

static void run_bandwidth(const Options *o)
{
    if (!gpu_available()) {
        fprintf(stderr, "no CUDA device\n");
        exit(EXIT_FAILURE);
    }
    const size_t n = o->n == SIZE_MAX ? BW_DEFAULT_N : o->n;
    char gpu[256], cuda[256], dataset[64];
    gpu_describe(gpu, sizeof gpu, cuda, sizeof cuda);
    snprintf(dataset, sizeof dataset, "%zu MiB arrays", n * sizeof(uint64_t) >> 20);
    GpuBw *g = gpu_bw_create(n);
    static double ms[MAX_REPS];

    printf("%s (%s), arrays of %zu keys\n", gpu, cuda, n);
    for (int kind = 0; kind < GPU_BW_KINDS; kind++) {
        double warm_start = bench_now();
        do
            gpu_bw_run(g, (GpuBwKind)kind);
        while (bench_now() - warm_start < WARMUP_S);
        for (int rep = 0; rep < o->reps; rep++)
            ms[rep] = gpu_bw_run(g, (GpuBwKind)kind);

        char variant[32];
        snprintf(variant, sizeof variant, "bw-%s", GPU_BW_NAMES[kind]);
        int is_kernel = kind <= GPU_BW_COPY;
        GpuBenchResult res = { .implementation = "cuda", .variant = variant, .dataset = dataset,
                               .n = n, .blocks = is_kernel ? gpu_bw_blocks(g) : 0,
                               .threads_per_block = is_kernel ? 256 : 0,
                               .reps = o->reps, .h2d_ms = -1, .v_ms = -1, .merge_ms = -1,
                               .d2h_ms = -1, .total_ms = -1, .total_min_ms = -1,
                               .total_max_ms = -1, .check_ok = 1, .gpu = gpu, .cuda = cuda };
        stats3(ms, o->reps, &res.kernel_ms, &res.kernel_min_ms, &res.kernel_max_ms);
        res.gbps = gpu_bw_bytes((GpuBwKind)kind, n) / (res.kernel_ms * 1e-3) / 1e9;
        printf("  %-7s median %8.3f ms  %7.1f GB/s\n", GPU_BW_NAMES[kind], res.kernel_ms,
               res.gbps);
        if (o->csv)
            bench_append_gpu_csv(o->csv, &res);
    }
    gpu_bw_destroy(g);
}

int main(int argc, char **argv)
{
    Options o;
    command_line = cli_command_line(argc, argv);
    if (argc >= 4 && strcmp(argv[1], "merge") == 0) {
        parse_options(argc - 4, argv + 4, &o, CMD_MERGE);
        return run_merge(argv[2], argv[3], &o) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc >= 3 && strcmp(argv[1], "sort") == 0) {
        parse_options(argc - 3, argv + 3, &o, CMD_SORT);
        return run_sort(argv[2], &o) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc >= 3 && strcmp(argv[1], "libsort") == 0) {
        parse_options(argc - 3, argv + 3, &o, CMD_LIBSORT);
        return run_libsort(argv[2], &o) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
    if (argc >= 2 && strcmp(argv[1], "bandwidth") == 0) {
        parse_options(argc - 2, argv + 2, &o, CMD_BANDWIDTH);
        run_bandwidth(&o);
        return EXIT_SUCCESS;
    }
    usage();
}
