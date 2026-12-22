/* CREW MERGE (Akl) with OpenMP threads as the PRAM processors.
 * The spec is in CLAUDE.md ("Algorithm spec: CREW MERGE"). */
#ifndef CREW_MERGE_OMP_H
#define CREW_MERGE_OMP_H

#include <stddef.h>
#include <stdint.h>

#include "crew_trace.h"
#include "seq_merge.h"

/* Merges the sorted a[0..r) and b[0..s) into c[0..r+s) with p >= 1 PRAM
 * processors, run as an OpenMP team of p threads (if the runtime grants fewer,
 * the result is still correct). Each processor merges its segment with
 * `merge` (seq_merge or seq_merge_branchy).
 *
 * Requires all keys of A and B to be distinct (see docs/keys.md); the output
 * then equals SEQUENTIAL MERGE position by position. c must not overlap a or b.
 *
 * If trace is not NULL it is filled in (see crew_trace.h); release it with
 * crew_trace_free. */
void crew_merge_omp(const uint64_t *a, size_t r, const uint64_t *b, size_t s,
                    uint64_t *c, int p, SeqMergeFn *merge, CrewTrace *trace);

#endif
