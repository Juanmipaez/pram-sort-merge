#include "crew_sort_trace.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "crew_common.h"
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

/* ---- Building a trace ---- */

void crew_sort_trace_start(CrewSortTrace *t, const uint64_t *in, size_t n, size_t m, int p,
                           int block_dim, int rounds)
{
    memset(t, 0, sizeof *t);
    t->p = p;
    t->block_dim = block_dim;
    t->n = n;
    t->m = m;
    t->rounds = rounds;
    t->thread = xmalloc((size_t)p * sizeof *t->thread);
    for (int k = 0; k < p; k++)
        t->thread[k] = k;
    t->input = xmalloc(n * sizeof *t->input);
    memcpy(t->input, in, n * sizeof *t->input);
    t->local = xmalloc(n * sizeof *t->local);
    t->round = xmalloc((size_t)(rounds ? rounds : 1) * sizeof *t->round);
}

/* The CREW MERGE trace of one merge, from the round's shared V and Q. */
static void trace_merge(CrewTrace *mt, const CrewGroup *gr, const CrewTriple *v,
                        const size_t *qx, const size_t *qy, const CrewSortTrace *t)
{
    const int np = gr->np;
    const size_t r = gr->r, s = gr->s;
    memset(mt, 0, sizeof *mt);
    mt->p = np;
    mt->r = r;
    mt->s = s;
    mt->copy = r == 0 || s == 0;
    mt->block_dim = t->block_dim;
    mt->thread = xmalloc((size_t)(np + 1) * sizeof *mt->thread);
    for (int i = 1; i <= np; i++)
        mt->thread[i] = t->thread[gr->first + i - 1];
    if (mt->copy)
        return;
    mt->ca = crew_chunk(r, np);
    mt->cb = crew_chunk(s, np);
    mt->pa = xmalloc((size_t)np * sizeof *mt->pa);
    mt->pb = xmalloc((size_t)np * sizeof *mt->pb);
    for (int i = 1; i <= np - 1; i++) {
        mt->pa[i] = crew_pivot_pos(i, mt->ca, r);
        mt->pb[i] = crew_pivot_pos(i, mt->cb, s);
    }
    mt->v = xmalloc((size_t)(2 * np - 1) * sizeof *mt->v);
    memcpy(mt->v + 1, v + 2 * (size_t)gr->first + 1, (size_t)(2 * np - 2) * sizeof *mt->v);
    mt->qx = xmalloc((size_t)(np + 2) * sizeof *mt->qx);
    mt->qy = xmalloc((size_t)(np + 2) * sizeof *mt->qy);
    memcpy(mt->qx + 1, qx + gr->first + 1, (size_t)np * sizeof *mt->qx);
    memcpy(mt->qy + 1, qy + gr->first + 1, (size_t)np * sizeof *mt->qy);
    mt->qx[np + 1] = r + 1;
    mt->qy[np + 1] = s + 1;
}

void crew_sort_trace_round(CrewSortTrace *t, int u, const uint64_t *out, const CrewTriple *v,
                           const size_t *qx, const size_t *qy)
{
    const int p = t->p, w = 1 << u;
    const size_t n = t->n, m = t->m;
    CrewSortRound *rd = &t->round[u];
    rd->w = w;
    rd->out = xmalloc(n * sizeof *rd->out);
    memcpy(rd->out, out, n * sizeof *rd->out);
    rd->n_groups = (int)(((long long)p + 2 * w - 1) / (2 * w));
    rd->group = xmalloc((size_t)rd->n_groups * sizeof *rd->group);
    const uint64_t *src = u ? t->round[u - 1].out : t->local;
    for (int k = 0; k < rd->n_groups; k++) {
        CrewGroup gr = crew_group_of(k * 2 * w, w, p, src, m, n);
        CrewSortGroup *cg = &rd->group[k];
        memset(cg, 0, sizeof *cg);
        cg->first = gr.first;
        cg->mid = gr.mid;
        cg->end = gr.end;
        cg->lo = gr.out;
        cg->split = gr.out + gr.r;
        cg->hi = gr.out + gr.r + gr.s;
        cg->leftover = gr.mid >= p;
        if (!cg->leftover)
            trace_merge(&cg->merge, &gr, v, qx, qy, t);
    }
}

/* ---- Printing ---- */

/* Lines wrap before this column. */
#define LINE_WIDTH 100

static int float_keys;
static int key_width;   /* the widest key of the input, printed */

/* "value#index" into buf. */
static void key_text(char *buf, size_t len, uint64_t key)
{
    if (float_keys)
        snprintf(buf, len, "%g#%u", (double)key_to_float(key_value(key)), key_index(key));
    else
        snprintf(buf, len, "%u#%u", key_value(key), key_index(key));
}

static int key_len(uint64_t key)
{
    char buf[48];
    key_text(buf, sizeof buf, key);
    return (int)strlen(buf);
}

static void put_key(uint64_t key)
{
    char buf[48];
    key_text(buf, sizeof buf, key);
    fputs(buf, stdout);
}

/* Prints items on one logical line that wraps before LINE_WIDTH, continuation
 * lines indented by `indent`. */
typedef struct {
    int indent, col;
    int first;          /* no item printed yet */
    int pad;            /* blanks owed by the previous item */
} Line;

static Line line_start(const char *label)
{
    Line l = { 0, 0, 1, 0 };
    l.indent = l.col = printf("%s", label);
    return l;
}

/* Prints s after sep (unless it is the line's first item), padded with blanks
 * to `width` if another item follows on the same line (no trailing blanks). */
static void line_put(Line *l, const char *sep, const char *s, int width)
{
    int len = (int)strlen(s), seplen = l->first ? 0 : (int)strlen(sep);
    if (!l->first && l->col + l->pad + seplen + len > LINE_WIDTH) {
        printf("\n%*s", l->indent, "");
        l->col = l->indent;
    } else if (!l->first) {
        l->col += printf("%*s%s", l->pad, "", sep);
    }
    l->col += printf("%s", s);
    l->pad = width > len ? width - len : 0;
    l->first = 0;
}

static void line_end(Line *l)
{
    if (l->first)
        printf("(none)");
    putchar('\n');
}

/* keys[0..n) after "label", in columns key_width wide. */
static void put_keys(const char *label, const uint64_t *keys, size_t n)
{
    Line l = line_start(label);
    for (size_t k = 0; k < n; k++) {
        char buf[48];
        key_text(buf, sizeof buf, keys[k]);
        line_put(&l, " ", buf, key_width);
    }
    line_end(&l);
}

/* "P3 (block 0, thread 2)" (CUDA) or "P3 (thread 2)" (OpenMP) for processor
 * proc, 0-based. */
static void put_proc(const CrewSortTrace *t, int proc)
{
    if (t->block_dim > 0)
        printf("P%d (block %d, thread %d)", proc + 1, proc / t->block_dim,
               proc % t->block_dim);
    else
        printf("P%d (thread %d)", proc + 1, t->thread[proc]);
}

/* "keys 6..10", "key 6" or "no keys" for the 0-based range [lo, hi). */
static void put_range(size_t lo, size_t hi)
{
    if (hi == lo)
        printf("no keys");
    else if (hi == lo + 1)
        printf("key %zu", lo + 1);
    else
        printf("keys %zu..%zu", lo + 1, hi);
}

/* "P1..P2" or "P1" for processors [first, end), 0-based. */
static void put_procs(int first, int end)
{
    if (end == first + 1)
        printf("P%d", first + 1);
    else
        printf("P%d..P%d", first + 1, end);
}

/* "c3..c7" or "c3" (1-based, [lo, hi), hi > lo). */
static void put_positions(char list, size_t lo, size_t hi)
{
    printf("%c%zu", list, lo);
    if (hi > lo + 1)
        printf("..%c%zu", list, hi - 1);
}

/* "a3..a7 and b1..b2", "a3..a7", "b1..b2" (1-based, [x0, x1) and [y0, y1)). */
static void put_segment(size_t x0, size_t x1, size_t y0, size_t y1)
{
    if (x1 > x0)
        put_positions('a', x0, x1);
    if (x1 > x0 && y1 > y0)
        printf(" and ");
    if (y1 > y0)
        put_positions('b', y0, y1);
}

static void print_merge(const CrewSortTrace *t, const CrewSortGroup *g, const uint64_t *src,
                        const uint64_t *dst)
{
    const CrewTrace *mt = &g->merge;
    const int np = mt->p;
    const uint64_t *a = src + g->lo, *b = src + g->split;

    printf("  ");
    put_procs(g->first, g->end);
    printf(" merge A = ");
    put_range(g->lo, g->split);
    printf(" (from ");
    put_procs(g->first, g->mid);
    printf(") with B = ");
    put_range(g->split, g->hi);
    printf(" (from ");
    put_procs(g->mid, g->end);
    printf(")\n      into ");
    put_range(g->lo, g->hi);
    printf(": r = %zu, s = %zu, %d processors\n", mt->r, mt->s, np);
    put_keys("      A: ", a, mt->r);
    put_keys("      B: ", b, mt->s);

    if (mt->copy) {
        size_t n = mt->r + mt->s, chunk = (n + (size_t)np - 1) / (size_t)np;
        printf("      %s is empty: C is a copy of %s, in chunks of up to %zu key%s\n",
               mt->r ? "B" : "A", mt->r ? "A" : "B", chunk, chunk == 1 ? "" : "s");
        for (int i = 1; i <= np; i++) {
            size_t lo = (size_t)(i - 1) * chunk, hi = lo + chunk;
            if (lo > n)
                lo = n;
            if (hi > n)
                hi = n;
            printf("      %d = ", i);
            put_proc(t, g->first + i - 1);
            printf(": ");
            if (hi > lo) {
                printf("copies ");
                put_positions('c', lo + 1, hi + 1);
                putchar('\n');
            } else {
                printf("copies nothing\n");
            }
        }
    } else {
        printf("      pivots, ceil(r/%d) = %zu and ceil(s/%d) = %zu apart:\n", np, mt->ca, np,
               mt->cb);
        /* "a'1 = a4 = -26#19", left column padded to its widest entry. */
        char (*left)[96] = xmalloc((size_t)np * sizeof *left);
        int left_width = 0;
        for (int i = 1; i <= np - 1; i++) {
            char key[48];
            key_text(key, sizeof key, a[mt->pa[i] - 1]);
            int len = snprintf(left[i], sizeof left[i], "a'%d = a%zu = %s", i, mt->pa[i], key);
            if (len > left_width)
                left_width = len;
        }
        for (int i = 1; i <= np - 1; i++) {
            printf("        %-*s   b'%d = b%zu = ", left_width, left[i], i, mt->pb[i]);
            put_key(b[mt->pb[i] - 1]);
            putchar('\n');
        }
        free(left);
        Line l = line_start("      V: ");
        for (int k = 1; k <= 2 * np - 2; k++) {
            char key[48], item[80];
            key_text(key, sizeof key, mt->v[k].value);
            snprintf(item, sizeof item, "(%s, %d, %c)", key, mt->v[k].k, mt->v[k].origin);
            line_put(&l, ", ", item, 0);
        }
        line_end(&l);
        for (int i = 1; i <= np; i++) {
            size_t x0 = mt->qx[i], y0 = mt->qy[i], x1 = mt->qx[i + 1], y1 = mt->qy[i + 1];
            size_t k0 = x0 + y0 - 1, k1 = x1 + y1 - 1;
            printf("      %d = ", i);
            put_proc(t, g->first + i - 1);
            printf(": Q(%d) = (%zu, %zu), ", i, x0, y0);
            if (k1 > k0) {
                printf("writes ");
                put_positions('c', k0, k1);
                printf(" from ");
                put_segment(x0, x1, y0, y1);
                putchar('\n');
            } else {
                printf("writes nothing\n");
            }
        }
    }
    put_keys("      C: ", dst + g->lo, g->hi - g->lo);
}

void crew_sort_trace_print(const CrewSortTrace *t, int float_values)
{
    float_keys = float_values;
    key_width = 0;
    for (size_t k = 0; k < t->n; k++)
        if (key_len(t->input[k]) > key_width)
            key_width = key_len(t->input[k]);
    const int p = t->p;
    printf("CREW SORT trace: n = %zu, p = %d", t->n, p);
    if (t->block_dim > 0)
        printf(" (%d blocks x %d threads)", p / t->block_dim, t->block_dim);
    printf(", %d merge round%s\n", t->rounds, t->rounds == 1 ? "" : "s");
    printf("Keys are printed as value#index (index: the record's row in the input, from 0)%s.\n"
           "Positions are 1-based. %s\n",
           float_values ? ";\nthe value is the float32 the key encodes (see docs/keys.md)" : "",
           t->block_dim > 0 ? "Processor Pt is CUDA thread t-1 (global index)."
                            : "Processor Pt is OpenMP thread t-1 when the team has p threads.");

    printf("\nStep 1: each processor sorts its chunk with QUICKSORT"
           " (chunks of m = ceil(%zu/%d) = %zu%s)\n", t->n, p, t->m,
           (size_t)p * t->m > t->n ? ", the last ones shorter or empty" : "");
    for (int proc = 0; proc < p; proc++) {
        size_t lo = (size_t)proc * t->m, hi = lo + t->m;
        if (lo > t->n)
            lo = t->n;
        if (hi > t->n)
            hi = t->n;
        printf("  ");
        put_proc(t, proc);
        printf(", ");
        put_range(lo, hi);
        putchar('\n');
        if (hi > lo) {
            put_keys("      before: ", t->input + lo, hi - lo);
            put_keys("      after:  ", t->local + lo, hi - lo);
        }
    }

    for (int u = 0; u < t->rounds; u++) {
        const CrewSortRound *rd = &t->round[u];
        const uint64_t *src = u ? t->round[u - 1].out : t->local;
        size_t most = (size_t)rd->w * t->m;
        printf("\nRound %d: the sequences of %d processor%s (up to %zu key%s) are merged in"
               " pairs\n", u + 1, rd->w, rd->w == 1 ? "" : "s", most, most == 1 ? "" : "s");
        for (int k = 0; k < rd->n_groups; k++) {
            const CrewSortGroup *g = &rd->group[k];
            if (g->leftover) {
                printf("  ");
                put_procs(g->first, g->end);
                printf(": no partner, ");
                put_range(g->lo, g->split);
                printf(" passed on unchanged (each processor copies its own chunk)\n");
            } else {
                print_merge(t, g, src, rd->out);
            }
        }
    }

    const uint64_t *sorted = t->rounds ? t->round[t->rounds - 1].out : t->local;
    printf("\nSorted:\n");
    put_keys("  ", sorted, t->n);
}

void crew_sort_trace_free(CrewSortTrace *t)
{
    for (int u = 0; u < t->rounds; u++) {
        CrewSortRound *rd = &t->round[u];
        for (int k = 0; k < rd->n_groups; k++)
            crew_trace_free(&rd->group[k].merge);
        free(rd->group);
        free(rd->out);
    }
    free(t->round);
    free(t->thread);
    free(t->input);
    free(t->local);
    *t = (CrewSortTrace){ 0 };
}
