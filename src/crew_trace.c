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

    /* Which processor wrote each position of C, and from where. */
    int *proc = xmalloc((t->r + t->s + 1) * sizeof *proc);
    char *from = xmalloc(t->r + t->s + 1);
    size_t *pos = xmalloc((t->r + t->s + 1) * sizeof *pos);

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
