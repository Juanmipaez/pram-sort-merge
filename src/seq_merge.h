/* SEQUENTIAL MERGE: the baseline every merge is compared against. */
#ifndef SEQ_MERGE_H
#define SEQ_MERGE_H

#include <stddef.h>
#include <stdint.h>

/* Both merge the sorted a[0..r) and b[0..s) into c[0..r+s), which must not
 * overlap them. Ties take A first (stable).
 *
 * seq_merge picks each key with conditional moves: no mispredictions, but each
 * step waits for the load chosen by the previous one. seq_merge_branchy uses a
 * branch: much slower when A and B interleave at random, faster when the merge
 * takes long runs from one side (Spotify A+B averages 24.5 keys per run, since
 * equal stream counts put all of A's keys before B's). */
void seq_merge(const uint64_t *restrict a, size_t r,
               const uint64_t *restrict b, size_t s,
               uint64_t *restrict c);

void seq_merge_branchy(const uint64_t *restrict a, size_t r,
                       const uint64_t *restrict b, size_t s,
                       uint64_t *restrict c);

/* Either of the two, e.g. for the per-processor merges of CREW MERGE. */
typedef void SeqMergeFn(const uint64_t *restrict a, size_t r,
                        const uint64_t *restrict b, size_t s,
                        uint64_t *restrict c);

#endif
