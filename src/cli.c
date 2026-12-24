#include "cli.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

int cli_float_values(const char *path)
{
    char meta[4096];
    const char *slash = strrchr(path, '/');
    int dir_len = slash ? (int)(slash - path + 1) : 0;
    if (snprintf(meta, sizeof meta, "%.*smeta.json", dir_len, path) >= (int)sizeof meta)
        return 0;
    FILE *f = fopen(meta, "r");
    if (!f)
        return 0;
    char text[8192];
    size_t len = fread(text, 1, sizeof text - 1, f);
    fclose(f);
    text[len] = '\0';
    return strstr(text, "\"value_type\": \"float32\"") != NULL;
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

char *cli_command_line(int argc, char **argv)
{
    size_t len = 1;
    for (int i = 0; i < argc; i++)
        len += 4 * strlen(argv[i]) + 3;
    char *out = cli_xmalloc(len), *o = out;
    for (int i = 0; i < argc; i++) {
        const char *a = argv[i];
        int quote = !*a || strpbrk(a, " \t\n'\"\\$") != NULL;
        if (i)
            *o++ = ' ';
        if (quote)
            *o++ = '\'';
        for (; *a; a++) {
            if (quote && *a == '\'') {           /* ' -> '\'' */
                memcpy(o, "'\\''", 4);
                o += 4;
            } else {
                *o++ = *a;
            }
        }
        if (quote)
            *o++ = '\'';
    }
    *o = '\0';
    return out;
}

FILE *cli_open_out(const char *path)
{
    if (strcmp(path, "-") == 0)
        return stdout;
    FILE *f = fopen(path, "w");
    if (!f) {
        perror(path);
        exit(EXIT_FAILURE);
    }
    return f;
}

void cli_close_out(FILE *f, const char *path)
{
    int bad = ferror(f);
    if (f == stdout)
        bad |= fflush(f) != 0;
    else
        bad |= fclose(f) != 0;
    if (bad) {
        fprintf(stderr, "%s: write failed\n", path);
        exit(EXIT_FAILURE);
    }
}
