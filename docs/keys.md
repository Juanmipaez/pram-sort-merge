# Keys

Every element that is sorted or merged is one unsigned 64-bit integer:

```
key = transform(value) << 32 | original_index
```

The algorithms only ever compare `uint64_t`. The code is in `src/keys.h`
(`scripts/keys.py` is its numpy mirror, used to prepare the data).

## The value transform

It maps a 32-bit value to a `uint32_t` whose unsigned order is the value's order.

**Unsigned integers** (Spotify `streams`, all below 2³²) are used as they are.

**float32** (flights `ARR_DELAY`): if the sign bit is set, flip all bits;
otherwise flip only the sign bit.

| value | IEEE-754 bits | transformed |
|---|---|---|
| −∞ | `FF800000` | `007FFFFF` |
| −2.0 | `C0000000` | `3FFFFFFF` |
| −1.0 | `BF800000` | `407FFFFF` |
| −0.0 | `80000000` | `7FFFFFFF` |
| +0.0 | `00000000` | `80000000` |
| 1.0 | `3F800000` | `BF800000` |
| +∞ | `7F800000` | `FF800000` |

### Why it preserves order

An IEEE-754 float is a sign bit followed by 31 bits (exponent, then mantissa)
that, read as an unsigned integer `m`, grow with the magnitude of the number.
NaNs are excluded.

- **Non-negative x:** order by value is order by `m`. Setting the top bit keeps
  that order and puts the result in `[2³¹, 2³²)`.
- **Negative x:** a larger `m` means a *smaller* number. Flipping all bits gives
  `2³¹ − 1 − m`, which reverses the order and lands in `[0, 2³¹)`.

So every negative value maps below every non-negative one, and each half is in
the right order. The transform is a bijection, so it can be undone.

### Special cases

- **−0.0 and +0.0** compare equal as floats but get different keys, with −0.0
  first. This is the IEEE `totalOrder` convention. For them, "sort by key" is not
  "sort by value, ties by index". `data/flights/meta.json` records how many
  `ARR_DELAY` fields are written as −0.0 (`negative_zeros`).
- **NaN** has no place in the order. Data preparation rejects it.

## The index

The low 32 bits hold the element's position in the original input.

- **All keys are distinct**, which CREW MERGE assumes. For a merge, B's indices
  start where A's end, so no key of A equals a key of B.
- **Ties are stable:** equal values compare by index, so sorting by key is
  sorting by value and keeping the original order among equals. In a merge,
  equal values come out with A's elements first.
- **The record can be recovered:** `offsets[index]` is the byte where its CSV
  line starts.

It also follows that the sorted output is unique, so different algorithms can be
compared position by position even though QUICKSORT is not stable.

## The sentinel

`KEY_INF = UINT64_MAX` pads chunks and marks exhausted lists. Indices stop at
2³² − 2, so no real key reaches it.

## Compared with the course projects

The course versions used a `double` `streams + row / 1e8` (merge) and a
`(delay, position)` struct (sort). The double trick depends on rounding: the
fraction must stay below 1, which limits it to under 10⁸ rows, and it must
survive next to a large integer part. The integer key is exact, and one machine
comparison replaces the struct's two-field comparison.

## Binary files

`data/**/*.u64` are raw little-endian `uint64` arrays with no header.

| file | contents |
|---|---|
| `data/flights/keys.u64` | one key per flight with a non-empty `ARR_DELAY`, 2009 → 2018 |
| `data/flights/offsets.u64` | byte offset of each flight's line in `flights.csv` |
| `data/spotify/a.u64`, `b.u64` | Top-200 entries of 2017–2019 and 2020–2021, in file order |
| `data/spotify/a.offsets.u64`, `b.offsets.u64` | byte offsets into `data/raw/spotify/charts.csv` |
| `data/synthetic/*.u64` | `scripts/gen_synthetic.py` output |

The files are in **input order, not sorted**.
