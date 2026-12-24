#include "crew_trace.h"

#include <stdio.h>
#include <stdlib.h>

#include "keys.h"

static void *xmalloc(size_t size)
{
    void *p = malloc(size ? size : 1);
    if (!p) {
        perror("malloc");
        exit(EXIT_FAILURE);
    }
    return p;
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

/* "thread 3" (OpenMP) or "block 1, thread 3" (CUDA). */
static void put_thread(const CrewTrace *t, int i)
{
    if (t->block_dim > 0)
        printf("block %d, thread %d", t->thread[i] / t->block_dim, t->thread[i] % t->block_dim);
    else
        printf("thread %d", t->thread[i]);
}

/* For every 1-based position k of C: the processor that wrote it, and the
 * list ('a' or 'b') and 1-based position it came from. */
typedef struct {
    int *proc;
    char *from;
    size_t *pos;
} CrewLabels;

/* The segment processor i wrote: C[k0..k1), 1-based, half-open. */
static void segment_of(const CrewTrace *t, int i, size_t *k0, size_t *k1)
{
    if (t->copy) {
        size_t n = t->r + t->s, chunk = (n + (size_t)t->p - 1) / (size_t)t->p;
        size_t lo = (size_t)(i - 1) * chunk, hi = lo + chunk;
        *k0 = (lo < n ? lo : n) + 1;
        *k1 = (hi < n ? hi : n) + 1;
    } else {
        *k0 = t->qx[i] + t->qy[i] - 1;
        *k1 = t->qx[i + 1] + t->qy[i + 1] - 1;
    }
}

/* Replays each processor's segment to label every key of C. */
static CrewLabels label_c(const CrewTrace *t, const uint64_t *a, const uint64_t *b)
{
    const size_t n = t->r + t->s;
    CrewLabels l = { xmalloc((n + 1) * sizeof *l.proc), xmalloc(n + 1),
                     xmalloc((n + 1) * sizeof *l.pos) };
    for (int i = 1; i <= t->p; i++) {
        size_t k0, k1;
        segment_of(t, i, &k0, &k1);
        if (t->copy) {
            for (size_t k = k0; k < k1; k++) {
                l.proc[k] = i;
                l.from[k] = t->r ? 'a' : 'b';
                l.pos[k] = k;
            }
            continue;
        }
        size_t x = t->qx[i], y = t->qy[i], x1 = t->qx[i + 1], y1 = t->qy[i + 1];
        for (size_t k = k0; k < k1; k++) {
            int take_b = x >= x1 || (y < y1 && b[y - 1] < a[x - 1]);
            l.proc[k] = i;
            l.from[k] = take_b ? 'b' : 'a';
            l.pos[k] = take_b ? y++ : x++;
        }
    }
    return l;
}

static void free_labels(CrewLabels *l)
{
    free(l->proc);
    free(l->from);
    free(l->pos);
}

void crew_trace_print(const CrewTrace *t, const uint64_t *a, const uint64_t *b,
                      const uint64_t *c)
{
    const int p = t->p;
    printf("CREW MERGE trace: r = %zu, s = %zu, p = %d", t->r, t->s, p);
    if (t->block_dim > 0)
        printf(" (%d blocks x %d threads)", p / t->block_dim, t->block_dim);
    printf("\nKeys are printed as value#index (index: the record's row in its input, from 0).\n");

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

    if (t->copy) {
        size_t n = t->r + t->s, chunk = (n + (size_t)p - 1) / (size_t)p;
        printf("\n%s is empty: C is a copy of %s, split into %d chunks of up to %zu keys.\n",
               t->r ? "B" : "A", t->r ? "A" : "B", p, chunk);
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
            printf("  P%d (", i);
            put_thread(t, i);
            printf("): Q(%d) = (%zu, %zu), ", i, x0, y0);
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
        }
    }

    CrewLabels l = label_c(t, a, b);
    printf("\nC:\n");
    for (size_t k = 1; k <= t->r + t->s; k++) {
        char key[32];
        snprintf(key, sizeof key, "%u#%u", key_value(c[k - 1]), key_index(c[k - 1]));
        printf("  c%-3zu = %-16s (%c%zu, P%d)\n", k, key, l.from[k], l.pos[k], l.proc[k]);
    }
    free_labels(&l);
}

void crew_trace_free(CrewTrace *t)
{
    free(t->pa);
    free(t->pb);
    free(t->v);
    free(t->qx);
    free(t->qy);
    free(t->thread);
    *t = (CrewTrace){ 0 };
}

/* A JSON string: escapes quotes, backslashes and control characters. */
static void json_string(FILE *f, const char *s)
{
    fputc('"', f);
    for (; *s; s++) {
        unsigned char ch = (unsigned char)*s;
        if (ch == '"' || ch == '\\')
            fprintf(f, "\\%c", ch);
        else if (ch < 0x20)
            fprintf(f, "\\u%04x", ch);
        else
            fputc(ch, f);
    }
    fputc('"', f);
}

/* A key as [value, index]; the value decoded to the float32 it encodes if
 * float_values (see docs/keys.md). */
static void json_key(FILE *f, uint64_t key, int float_values)
{
    if (float_values)
        fprintf(f, "[%.9g, %u]", (double)key_to_float(key_value(key)), key_index(key));
    else
        fprintf(f, "[%u, %u]", key_value(key), key_index(key));
}

static void json_keys(FILE *f, const char *name, const uint64_t *x, size_t n, int float_values)
{
    fprintf(f, "  \"%s\": [", name);
    for (size_t i = 0; i < n; i++) {
        fputs(i % 8 ? ", " : (i ? ",\n    " : "\n    "), f);
        json_key(f, x[i], float_values);
    }
    fputs(n ? "\n  ],\n" : "],\n", f);
}

void crew_trace_json(FILE *f, const CrewTrace *t, const uint64_t *a, const uint64_t *b,
                     const uint64_t *c, int float_values, int check_ok, const char *command)
{
    const int p = t->p;
    fprintf(f, "{\n  \"format\": \"crew-merge-trace\",\n  \"version\": 1,\n  \"command\": ");
    json_string(f, command);
    fprintf(f, ",\n  \"value_type\": \"%s\",\n", float_values ? "float32" : "uint32");
    fprintf(f, "  \"r\": %zu,\n  \"s\": %zu,\n  \"p\": %d,\n", t->r, t->s, p);
    fprintf(f, "  \"block_dim\": %d,\n  \"copy\": %s,\n", t->block_dim, t->copy ? "true" : "false");
    fprintf(f, "  \"ca\": %zu,\n  \"cb\": %zu,\n", t->ca, t->cb);
    json_keys(f, "a", a, t->r, float_values);
    json_keys(f, "b", b, t->s, float_values);

    fputs("  \"pivots\": [", f);
    for (int i = 1; !t->copy && i <= p - 1; i++)
        fprintf(f, "%s{\"i\": %d, \"a\": %zu, \"b\": %zu}", i > 1 ? ",\n    " : "\n    ", i,
                t->pa[i], t->pb[i]);
    fputs(!t->copy && p > 1 ? "\n  ],\n" : "],\n", f);

    fputs("  \"v\": [", f);
    for (int k = 1; !t->copy && k <= 2 * p - 2; k++) {
        fputs(k > 1 ? ",\n    " : "\n    ", f);
        fputs("{\"key\": ", f);
        json_key(f, t->v[k].value, float_values);
        fprintf(f, ", \"k\": %d, \"list\": \"%c\"}", t->v[k].k, t->v[k].origin);
    }
    fputs(!t->copy && p > 1 ? "\n  ],\n" : "],\n", f);

    fputs("  \"q\": [", f);
    for (int i = 1; !t->copy && i <= p + 1; i++)
        fprintf(f, "%s[%zu, %zu]", i > 1 ? ", " : "", t->qx[i], t->qy[i]);
    fputs("],\n", f);

    fputs("  \"processors\": [", f);
    for (int i = 1; i <= p; i++) {
        size_t k0, k1;
        segment_of(t, i, &k0, &k1);
        fprintf(f, "%s{\"i\": %d, \"thread\": %d, \"c\": [%zu, %zu]}", i > 1 ? ",\n    " : "\n    ",
                i, t->thread[i], k0, k1);
    }
    fputs("\n  ],\n", f);

    CrewLabels l = label_c(t, a, b);
    fputs("  \"c\": [", f);
    for (size_t k = 1; k <= t->r + t->s; k++) {
        fputs(k > 1 ? ",\n    " : "\n    ", f);
        fputs("{\"key\": ", f);
        json_key(f, c[k - 1], float_values);
        fprintf(f, ", \"from\": \"%c\", \"pos\": %zu, \"proc\": %d}", l.from[k], l.pos[k], l.proc[k]);
    }
    fputs(t->r + t->s ? "\n  ],\n" : "],\n", f);
    free_labels(&l);

    fprintf(f, "  \"check\": %s\n}\n", check_ok ? "true" : "false");
}
