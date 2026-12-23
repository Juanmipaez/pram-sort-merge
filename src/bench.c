#define _GNU_SOURCE /* sched_getaffinity, CPU_SET */

#include "bench.h"

#include <omp.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define HEADER "date,implementation,variant,dataset,n,threads,reps,median_ms,min_ms,max_ms," \
               "gbps,check,cpu,affinity,core_type,omp_places,omp_proc_bind,omp_wait_policy,compiler"
#define GPU_HEADER "date,implementation,variant,dataset,n,blocks,threads_per_block,p,reps," \
                   "h2d_ms,v_ms,merge_ms,d2h_ms,kernel_ms,kernel_min_ms,kernel_max_ms," \
                   "total_ms,total_min_ms,total_max_ms,gbps,check,gpu,cuda,cpu,compiler"
#define GPU_SORT_HEADER "date,implementation,variant,dataset,n,blocks,threads_per_block,p," \
                        "chunk,rounds,reps,h2d_ms,local_sort_ms,v_ms,merge_ms,d2h_ms," \
                        "kernel_ms,kernel_min_ms,kernel_max_ms,total_ms,total_min_ms," \
                        "total_max_ms,round_ms,check,gpu,cuda,cpu,compiler"

#define OMP_SORT_HEADER "date,implementation,variant,dataset,n,threads,chunk,rounds,reps," \
                        "median_ms,min_ms,max_ms,local_sort_ms,v_ms,merge_ms,round_ms,check," \
                        "cpu,affinity,core_type,omp_places,omp_proc_bind,omp_wait_policy," \
                        "compiler"

/* Room for the round_ms column: up to 24 rounds of "12345.678;". */
#define CSV_ROUNDS_LEN 512

#if defined(__clang__)
#define COMPILER "clang " __clang_version__
#elif defined(__GNUC__)
#define COMPILER "gcc " __VERSION__
#else
#define COMPILER "unknown"
#endif

double bench_now(void)
{
    return omp_get_wtime();
}

static int compare_double(const void *x, const void *y)
{
    double a = *(const double *)x, b = *(const double *)y;
    return (a > b) - (a < b);
}

void bench_stats(const double *x, int n, double *median, double *min, double *max)
{
    double *s = malloc((size_t)n * sizeof *s);
    if (!s) {
        perror("malloc");
        exit(EXIT_FAILURE);
    }
    memcpy(s, x, (size_t)n * sizeof *s);
    qsort(s, (size_t)n, sizeof *s, compare_double);
    *median = n % 2 ? s[n / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
    *min = s[0];
    *max = s[n - 1];
    free(s);
}

static void cpu_model(char *buf, size_t len)
{
    FILE *f = fopen("/proc/cpuinfo", "r");
    char line[512];
    snprintf(buf, len, "unknown");
    while (f && fgets(line, sizeof line, f)) {
        char *colon = strchr(line, ':');
        if (strncmp(line, "model name", 10) == 0 && colon) {
            snprintf(buf, len, "%s", colon + 2);
            buf[strcspn(buf, "\n")] = '\0';
            break;
        }
    }
    if (f)
        fclose(f);
}

/* Parses a Linux CPU list ("0-7,16") into set. Returns 0 if the file is missing. */
static int read_cpulist(const char *path, cpu_set_t *set)
{
    FILE *f = fopen(path, "r");
    char buf[256];
    CPU_ZERO(set);
    if (!f)
        return 0;
    int ok = fgets(buf, sizeof buf, f) != NULL;
    fclose(f);
    for (char *p = buf; ok && *p && *p != '\n';) {
        char *end;
        long lo = strtol(p, &end, 10), hi = lo;
        if (*end == '-')
            hi = strtol(end + 1, &end, 10);
        for (long c = lo; c <= hi && c < CPU_SETSIZE; c++)
            CPU_SET(c, set);
        p = *end == ',' ? end + 1 : end;
    }
    return ok;
}

/* The CPUs a team of `threads` OpenMP threads may run on, as a CPU list, and
 * "P", "E" or "P+E" (hybrid Intel CPUs list their core types in sysfs; "?"
 * elsewhere). It is the union of each thread's own affinity mask: with
 * OMP_PROC_BIND each thread is bound to its place, otherwise every thread has
 * the process's mask (e.g. from taskset). The master thread's mask alone is
 * not enough: once bound, it is just the first place. */
static void affinity(int threads, char *buf, size_t len, const char **core_type)
{
    cpu_set_t mask, p_cores, e_cores;
    size_t used = 0;
    int any_p = 0, any_e = 0, failed = 0;
    int known = read_cpulist("/sys/devices/cpu_core/cpus", &p_cores)
              & read_cpulist("/sys/devices/cpu_atom/cpus", &e_cores);

    buf[0] = '\0';
    CPU_ZERO(&mask);
#pragma omp parallel num_threads(threads > 0 ? threads : 1)
    {
        cpu_set_t mine;
        int bad = sched_getaffinity(0, sizeof mine, &mine) != 0;   /* this thread's */
#pragma omp critical
        {
            failed |= bad;
            if (!bad)
                CPU_OR(&mask, &mask, &mine);
        }
    }
    if (failed) {
        snprintf(buf, len, "?");
        *core_type = "?";
        return;
    }
    for (int c = 0; c < CPU_SETSIZE; c++) {
        if (!CPU_ISSET(c, &mask))
            continue;
        int last = c;
        while (last + 1 < CPU_SETSIZE && CPU_ISSET(last + 1, &mask))
            last++;
        used += (size_t)snprintf(buf + used, used < len ? len - used : 0,
                                 last > c ? "%s%d-%d" : "%s%d", used ? "," : "", c, last);
        for (int i = c; i <= last; i++) {
            any_p |= CPU_ISSET(i, &p_cores);
            any_e |= CPU_ISSET(i, &e_cores);
        }
        c = last;
    }
    *core_type = !known ? "?" : any_p && any_e ? "P+E" : any_p ? "P" : any_e ? "E" : "?";
}

/* Writes s as a CSV field, quoted if needed. */
static void put_field(FILE *f, const char *s, int last)
{
    if (strpbrk(s, ",\"\n")) {
        fputc('"', f);
        for (; *s; s++) {
            if (*s == '"')
                fputc('"', f);
            fputc(*s, f);
        }
        fputc('"', f);
    } else {
        fputs(s, f);
    }
    fputc(last ? '\n' : ',', f);
}

/* Opens path for appending, writing header first if the file is new. Exits if
 * the file already has a different header. */
static FILE *open_csv(const char *path, const char *header)
{
    char first[1024] = "";
    FILE *f = fopen(path, "r");
    if (f) {
        if (fgets(first, sizeof first, f))
            first[strcspn(first, "\n")] = '\0';
        fclose(f);
        if (first[0] && strcmp(first, header) != 0) {
            fprintf(stderr, "%s: different columns, not appending\n", path);
            exit(EXIT_FAILURE);
        }
    }
    f = fopen(path, "a");
    if (!f) {
        perror(path);
        exit(EXIT_FAILURE);
    }
    if (!first[0])
        fprintf(f, "%s\n", header);
    return f;
}

static void put_date(FILE *f)
{
    char date[64];
    time_t now = time(NULL);
    strftime(date, sizeof date, "%Y-%m-%dT%H:%M:%S%z", localtime(&now));
    put_field(f, date, 0);
}

/* x with 3 decimals, or an empty field if x < 0. */
static void put_ms(FILE *f, double x, int last)
{
    char num[64] = "";
    if (x >= 0)
        snprintf(num, sizeof num, "%.3f", x);
    put_field(f, num, last);
}

/* The last columns of a CPU row: cpu, affinity, core_type, omp_places,
 * omp_proc_bind, omp_wait_policy, compiler (ends the line). */
static void put_cpu_fields(FILE *f, int threads)
{
    char cpu[256], aff[256];
    const char *core_type, *places = getenv("OMP_PLACES"), *bind = getenv("OMP_PROC_BIND"),
               *wait = getenv("OMP_WAIT_POLICY");
    cpu_model(cpu, sizeof cpu);
    affinity(threads, aff, sizeof aff, &core_type);
    put_field(f, cpu, 0);
    put_field(f, aff, 0);
    put_field(f, core_type, 0);
    put_field(f, places ? places : "", 0);
    put_field(f, bind ? bind : "", 0);
    put_field(f, wait ? wait : "", 0);
    put_field(f, COMPILER, 1);
}

/* times[0..n) separated by ';', as one field. */
static void put_rounds(FILE *f, const double *times, int n)
{
    char buf[CSV_ROUNDS_LEN] = "";
    size_t len = 0;
    for (int u = 0; u < n && len < sizeof buf; u++)
        len += times[u] < 0 ? (size_t)snprintf(buf + len, sizeof buf - len, "%s", u ? ";" : "")
                            : (size_t)snprintf(buf + len, sizeof buf - len, "%s%.3f",
                                               u ? ";" : "", times[u]);
    put_field(f, buf, 0);
}

void bench_append_csv(const char *path, const BenchResult *r)
{
    FILE *f = open_csv(path, HEADER);
    put_date(f);
    put_field(f, r->implementation, 0);
    put_field(f, r->variant, 0);
    put_field(f, r->dataset, 0);
    fprintf(f, "%zu,%d,%d,%.3f,%.3f,%.3f,", r->n, r->threads, r->reps,
            r->median_ms, r->min_ms, r->max_ms);
    put_ms(f, r->gbps, 0);
    put_field(f, r->check_ok ? "ok" : "FAIL", 0);
    put_cpu_fields(f, r->threads);
    fclose(f);
}

void bench_append_omp_sort_csv(const char *path, const OmpSortResult *r)
{
    FILE *f = open_csv(path, OMP_SORT_HEADER);
    put_date(f);
    put_field(f, r->implementation, 0);
    put_field(f, r->variant, 0);
    put_field(f, r->dataset, 0);
    fprintf(f, "%zu,%d,%zu,%d,%d,%.3f,%.3f,%.3f,", r->n, r->threads, r->chunk, r->rounds,
            r->reps, r->median_ms, r->min_ms, r->max_ms);
    put_ms(f, r->local_ms, 0);
    put_ms(f, r->v_ms, 0);
    put_ms(f, r->merge_ms, 0);
    put_rounds(f, r->round_ms, r->rounds);
    put_field(f, r->check_ok ? "ok" : "FAIL", 0);
    put_cpu_fields(f, r->threads);
    fclose(f);
}

void bench_append_gpu_csv(const char *path, const GpuBenchResult *r)
{
    FILE *f = open_csv(path, GPU_HEADER);
    char cpu[256];
    cpu_model(cpu, sizeof cpu);

    put_date(f);
    put_field(f, r->implementation, 0);
    put_field(f, r->variant, 0);
    put_field(f, r->dataset, 0);
    fprintf(f, "%zu,%d,%d,%lld,%d,", r->n, r->blocks, r->threads_per_block,
            (long long)r->blocks * r->threads_per_block, r->reps);
    put_ms(f, r->h2d_ms, 0);
    put_ms(f, r->v_ms, 0);
    put_ms(f, r->merge_ms, 0);
    put_ms(f, r->d2h_ms, 0);
    put_ms(f, r->kernel_ms, 0);
    put_ms(f, r->kernel_min_ms, 0);
    put_ms(f, r->kernel_max_ms, 0);
    put_ms(f, r->total_ms, 0);
    put_ms(f, r->total_min_ms, 0);
    put_ms(f, r->total_max_ms, 0);
    put_ms(f, r->gbps, 0);
    put_field(f, r->check_ok ? "ok" : "FAIL", 0);
    put_field(f, r->gpu, 0);
    put_field(f, r->cuda, 0);
    put_field(f, cpu, 0);
    put_field(f, COMPILER, 1);
    fclose(f);
}

void bench_append_gpu_sort_csv(const char *path, const GpuSortResult *r)
{
    FILE *f = open_csv(path, GPU_SORT_HEADER);
    char cpu[256];
    cpu_model(cpu, sizeof cpu);

    put_date(f);
    put_field(f, r->implementation, 0);
    put_field(f, r->variant, 0);
    put_field(f, r->dataset, 0);
    fprintf(f, "%zu,%d,%d,%lld,%zu,%d,%d,", r->n, r->blocks, r->threads_per_block,
            (long long)r->blocks * r->threads_per_block, r->chunk, r->rounds, r->reps);
    put_ms(f, r->h2d_ms, 0);
    put_ms(f, r->local_ms, 0);
    put_ms(f, r->v_ms, 0);
    put_ms(f, r->merge_ms, 0);
    put_ms(f, r->d2h_ms, 0);
    put_ms(f, r->kernel_ms, 0);
    put_ms(f, r->kernel_min_ms, 0);
    put_ms(f, r->kernel_max_ms, 0);
    put_ms(f, r->total_ms, 0);
    put_ms(f, r->total_min_ms, 0);
    put_ms(f, r->total_max_ms, 0);
    put_rounds(f, r->round_ms, r->rounds);
    put_field(f, r->check_ok ? "ok" : "FAIL", 0);
    put_field(f, r->gpu, 0);
    put_field(f, r->cuda, 0);
    put_field(f, cpu, 0);
    put_field(f, COMPILER, 1);
    fclose(f);
}
