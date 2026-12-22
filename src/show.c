/* Prints the original records behind a dataset's smallest / largest keys.
 *
 *   build/show flights [--check] [DIR]     DIR defaults to data/flights
 *   build/show spotify [--check] [DIR]     DIR defaults to data/spotify
 *
 * Run from the repository root. --check also re-derives every key from its CSV
 * line with keys.h and compares it with the one on disk.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "io.h"
#include "keys.h"

#define TOP 10
#define MAX_FIELDS 40
#define FIELD_LEN 1024

typedef struct {
    char f[MAX_FIELDS][FIELD_LEN];
    int n;
} Record;

typedef struct {
    const uint64_t *keys, *offsets;
    size_t n;
    uint32_t first_index;
} List;

/* Splits the CSV record at p (RFC 4180 quoting). Long fields are truncated. */
static void parse_record(const char *p, const char *end, Record *r)
{
    int quoted = 0;
    size_t len = 0;
    r->n = 0;
    for (;; p++) {
        int eof = p >= end;
        if (!eof && quoted) {
            if (*p == '"') {
                if (p + 1 < end && p[1] == '"')
                    p++;            /* "" is a literal quote */
                else {
                    quoted = 0;
                    continue;
                }
            }
        } else if (!eof && *p == '"') {
            quoted = 1;
            continue;
        } else if (eof || *p == ',' || *p == '\n') {
            r->f[r->n][len] = '\0';
            r->n++;
            len = 0;
            if (eof || *p == '\n' || r->n == MAX_FIELDS)
                return;
            continue;
        } else if (*p == '\r') {
            continue;
        }
        if (len + 1 < FIELD_LEN)
            r->f[r->n][len++] = *p;
    }
}

static int column(const Record *header, const char *name)
{
    for (int i = 0; i < header->n; i++)
        if (strcmp(header->f[i], name) == 0)
            return i;
    fprintf(stderr, "column %s not found\n", name);
    exit(EXIT_FAILURE);
}

static List load(const char *dir, const char *keys, const char *offsets, uint32_t first_index)
{
    char path[4096];
    size_t n_offsets;
    List l = { .first_index = first_index };
    snprintf(path, sizeof path, "%s/%s", dir, keys);
    l.keys = io_read_u64(path, &l.n);
    snprintf(path, sizeof path, "%s/%s", dir, offsets);
    l.offsets = io_read_u64(path, &n_offsets);
    if (n_offsets != l.n) {
        fprintf(stderr, "%s: %zu offsets for %zu keys\n", path, n_offsets, l.n);
        exit(EXIT_FAILURE);
    }
    return l;
}

/* Keeps the TOP smallest keys (or largest), best first. */
static void keep(uint64_t *best, int *count, uint64_t key, int largest)
{
    int i = *count;
    if (i == TOP) {
        if (largest ? key <= best[TOP - 1] : key >= best[TOP - 1])
            return;
        i--;
    } else {
        ++*count;
    }
    for (; i > 0 && (largest ? key > best[i - 1] : key < best[i - 1]); i--)
        best[i] = best[i - 1];
    best[i] = key;
}

/* The CSV line of `key`, found through the list that owns its index. */
static const char *line_of(uint64_t key, const List *lists, int n_lists, const char *csv)
{
    for (int l = 0; l < n_lists; l++) {
        uint32_t i = key_index(key) - lists[l].first_index;
        if (key_index(key) >= lists[l].first_index && i < lists[l].n)
            return csv + lists[l].offsets[i];
    }
    fprintf(stderr, "index %u belongs to no list\n", key_index(key));
    exit(EXIT_FAILURE);
}

static void check(const List *lists, int n_lists, const char *csv, const char *end,
                  int col, int is_float)
{
    static Record r;
    size_t total = 0, bad = 0;
    for (int l = 0; l < n_lists; l++) {
        for (size_t i = 0; i < lists[l].n; i++, total++) {
            parse_record(csv + lists[l].offsets[i], end, &r);
            uint32_t v = 0;
            if (col < r.n)
                v = is_float ? key_from_float(strtof(r.f[col], NULL))
                             : (uint32_t)strtoull(r.f[col], NULL, 10);
            uint64_t want = key_pack(v, lists[l].first_index + (uint32_t)i);
            bad += col >= r.n || lists[l].keys[i] != want;
        }
    }
    printf("check: %zu keys against their CSV lines, %zu mismatches\n", total, bad);
    if (bad)
        exit(EXIT_FAILURE);
}

int main(int argc, char **argv)
{
    int flights = argc > 1 && strcmp(argv[1], "flights") == 0;
    if (argc < 2 || (!flights && strcmp(argv[1], "spotify") != 0)) {
        fprintf(stderr, "usage: %s flights|spotify [--check] [DIR]\n", argv[0]);
        return EXIT_FAILURE;
    }
    int do_check = argc > 2 && strcmp(argv[2], "--check") == 0;
    const char *dir = argc > 2 + do_check ? argv[2 + do_check]
                    : flights ? "data/flights" : "data/spotify";

    List lists[2];
    int n_lists;
    char csv_path[4096];
    if (flights) {
        lists[0] = load(dir, "keys.u64", "offsets.u64", 0);
        n_lists = 1;
        snprintf(csv_path, sizeof csv_path, "%s/flights.csv", dir);
    } else {
        lists[0] = load(dir, "a.u64", "a.offsets.u64", 0);
        lists[1] = load(dir, "b.u64", "b.offsets.u64", (uint32_t)lists[0].n);
        n_lists = 2;
        snprintf(csv_path, sizeof csv_path, "data/raw/spotify/charts.csv");
    }

    size_t size;
    const char *csv = io_map(csv_path, &size);
    static Record header, r;
    parse_record(csv, csv + size, &header);
    int col = column(&header, flights ? "ARR_DELAY" : "streams");

    if (do_check)
        check(lists, n_lists, csv, csv + size, col, flights);

    uint64_t low[TOP], high[TOP];
    int n_low = 0, n_high = 0;
    for (int l = 0; l < n_lists; l++) {
        for (size_t i = 0; i < lists[l].n; i++) {
            keep(low, &n_low, lists[l].keys[i], 0);
            keep(high, &n_high, lists[l].keys[i], 1);
        }
    }

    if (flights) {
        const char *names[] = { "FL_DATE", "OP_CARRIER", "OP_CARRIER_FL_NUM", "ORIGIN", "DEST" };
        int c[5];
        for (int i = 0; i < 5; i++)
            c[i] = column(&header, names[i]);
        for (int largest = 0; largest < 2; largest++) {
            const uint64_t *best = largest ? high : low;
            printf("\n%d %s arrival delays (minutes)\n", largest ? n_high : n_low,
                   largest ? "largest" : "smallest");
            printf("%10s  %-10s  %-7s %-6s %-4s %-4s\n",
                   "ARR_DELAY", "date", "carrier", "flight", "from", "to");
            for (int i = 0; i < (largest ? n_high : n_low); i++) {
                parse_record(line_of(best[i], lists, n_lists, csv), csv + size, &r);
                printf("%10.1f  %-10s  %-7s %-6s %-4s %-4s\n",
                       key_to_float(key_value(best[i])),
                       r.f[c[0]], r.f[c[1]], r.f[c[2]], r.f[c[3]], r.f[c[4]]);
            }
        }
    } else {
        int title = column(&header, "title"), artist = column(&header, "artist");
        int date = column(&header, "date"), region = column(&header, "region");
        printf("\n%d most streamed Top-200 entries\n", n_high);
        for (int i = 0; i < n_high; i++) {
            parse_record(line_of(high[i], lists, n_lists, csv), csv + size, &r);
            printf("%12u  %s  %-10s  %s - %s\n", key_value(high[i]),
                   r.f[date], r.f[region], r.f[title], r.f[artist]);
        }
    }
    return EXIT_SUCCESS;
}
