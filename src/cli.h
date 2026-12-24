/* Helpers shared by the command-line programs (build/seq, build/omp). */
#ifndef CLI_H
#define CLI_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "bench.h"

/* malloc that exits on failure (and accepts size 0). */
void *cli_xmalloc(size_t size);

/* A non-negative count with an optional k (×1000) or M (×10⁶) suffix. Exits
 * with a message if s is not one. */
size_t cli_parse_count(const char *s);

/* A list of positive integers with ranges, like "1-24,32,48", into out[0..max).
 * Returns how many. Exits with a message if s is not one or is too long. */
int cli_parse_list(const char *s, int *out, int max);

/* Loads a .u64 file and keeps its first `want` keys (all if want is SIZE_MAX).
 * Exits if the file has fewer. */
uint64_t *cli_load(const char *path, size_t want, size_t *n);

/* 1 if the meta.json next to the .u64 file at path says its values are
 * float32 (the flights' ARR_DELAY), 0 if not or if there is no meta.json. */
int cli_float_values(const char *path);

/* argv[0..argc) joined by spaces (malloc'd), to record how a file was made.
 * Arguments with spaces or quotes are single-quoted. */
char *cli_command_line(int argc, char **argv);

/* Opens path for writing, or returns stdout if path is "-". Exits with a
 * message on failure. Close with cli_close_out, which exits if writing failed. */
FILE *cli_open_out(const char *path);
void cli_close_out(FILE *f, const char *path);

/* Fills r's median/min/max from ms[0..r->reps), prints the result and, if csv
 * is not NULL, appends it as a row. */
void cli_report(BenchResult *r, const double *ms, const char *csv);

#endif
