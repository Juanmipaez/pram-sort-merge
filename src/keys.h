/* 64-bit keys: (order-preserving 32-bit value) << 32 | (32-bit original index).
 * See docs/keys.md. scripts/keys.py mirrors this for data preparation. */
#ifndef KEYS_H
#define KEYS_H

#include <stdint.h>
#include <string.h>

/* Padding / sentinel key. Larger than every real key because indices stop at
 * KEY_MAX_INDEX. */
#define KEY_INF UINT64_MAX
#define KEY_MAX_INDEX (UINT32_MAX - 1u)

static inline uint32_t key_from_float(float x)
{
    uint32_t u;
    memcpy(&u, &x, sizeof u);
    /* Negative: flip every bit. Otherwise: flip only the sign bit. */
    return (u & 0x80000000u) ? ~u : u ^ 0x80000000u;
}

static inline float key_to_float(uint32_t v)
{
    uint32_t u = (v & 0x80000000u) ? v ^ 0x80000000u : ~v;
    float x;
    memcpy(&x, &u, sizeof x);
    return x;
}

static inline uint64_t key_pack(uint32_t value, uint32_t index)
{
    return (uint64_t)value << 32 | index;
}

static inline uint32_t key_value(uint64_t key)
{
    return (uint32_t)(key >> 32);
}

static inline uint32_t key_index(uint64_t key)
{
    return (uint32_t)key;
}

#endif
