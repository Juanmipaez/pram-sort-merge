#define _POSIX_C_SOURCE 200809L

#include "io.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static void die(const char *path, const char *what)
{
    fprintf(stderr, "%s: ", path);
    perror(what);
    exit(EXIT_FAILURE);
}

static int open_sized(const char *path, size_t *size)
{
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0)
        die(path, "open");
    if (fstat(fd, &st) != 0)
        die(path, "fstat");
    *size = (size_t)st.st_size;
    return fd;
}

uint64_t *io_read_u64(const char *path, size_t *n)
{
    size_t size;
    int fd = open_sized(path, &size);
    if (size % sizeof(uint64_t) != 0) {
        fprintf(stderr, "%s: size is not a multiple of 8\n", path);
        exit(EXIT_FAILURE);
    }
    uint64_t *data = malloc(size ? size : 1);
    if (!data)
        die(path, "malloc");

    /* read() may return less than asked for large files. */
    for (size_t done = 0; done < size;) {
        ssize_t got = read(fd, (char *)data + done, size - done);
        if (got <= 0)
            die(path, "read");
        done += (size_t)got;
    }
    close(fd);
    *n = size / sizeof(uint64_t);
    return data;
}

const char *io_map(const char *path, size_t *size)
{
    int fd = open_sized(path, size);
    void *p = mmap(NULL, *size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED)
        die(path, "mmap");
    close(fd);
    return p;
}
