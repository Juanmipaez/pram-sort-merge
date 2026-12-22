/* Binary inputs: raw little-endian uint64 arrays, and the source CSVs. */
#ifndef IO_H
#define IO_H

#include <stddef.h>
#include <stdint.h>

/* Loads a whole .u64 file (free() the result). Exits with a message on error. */
uint64_t *io_read_u64(const char *path, size_t *n);

/* Maps a file read-only (never unmapped). Exits with a message on error. */
const char *io_map(const char *path, size_t *size);

#endif
