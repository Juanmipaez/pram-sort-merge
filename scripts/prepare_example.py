"""The course's 10 + 10 CREW MERGE example -> data/example/{a,b}.u64 + offsets + meta.json

A = the first 10 Top-200 rows for Colombia on 2019-12-31, B = the same on
2020-12-31, both in file order (that is, ranks 1..10). Keys are
(streams << 32 | row) with rows 0..9 for A and 10..19 for B, so the lists can be
read by `build/show spotify data/example` and the trace stays short.
Offsets point into data/raw/spotify/charts.csv, like data/spotify's.

Prints the 20 rows as a Markdown table (used in docs/crew_merge_example.md).
"""
import csv
import mmap
import os

import numpy as np

import keys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "raw", "spotify", "charts.csv")
OUT = os.path.join(ROOT, "data", "example")
REGION, CHART, N = "Colombia", "top200", 10
DATES = {"a": "2019-12-31", "b": "2020-12-31"}


def find_rows(m, header):
    """{side: [(offset, row)]}: the first N matching rows for each date.

    Searches for the region and chart fields with mmap.find, so only candidate
    lines are parsed. A candidate must start right after a newline and parse as
    one full record (no newline inside a quoted title)."""
    col = {name: header.index(name) for name in ("date", "region", "chart", "streams")}
    needle = f",{REGION},{CHART},".encode()
    found = {side: [] for side in DATES}
    side_of = {date: side for side, date in DATES.items()}
    pos = 0
    while any(len(rows) < N for rows in found.values()):
        hit = m.find(needle, pos)
        if hit < 0:
            raise SystemExit("reached the end of charts.csv before finding every row")
        start = m.rfind(b"\n", 0, hit) + 1
        end = m.find(b"\n", hit)
        pos = end + 1
        row = next(csv.reader([m[start:end].decode("utf-8")]))
        if len(row) != len(header) or row[col["region"]] != REGION or row[col["chart"]] != CHART:
            continue
        side = side_of.get(row[col["date"]])
        if side and len(found[side]) < N and row[col["streams"]]:
            found[side].append((start, row))
    return found, col


def main():
    with open(SRC, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
        header = next(csv.reader([m[:m.find(b"\n")].decode("utf-8")]))
        found, col = find_rows(m, header)

    os.makedirs(OUT, exist_ok=True)
    first = 0
    for side in DATES:
        rows = found[side]
        ranks = [int(row[header.index("rank")]) for _, row in rows]
        if ranks != list(range(1, N + 1)):
            raise SystemExit(f"{side}: expected ranks 1..{N}, got {ranks}")
        streams = np.array([int(row[col["streams"]]) for _, row in rows], dtype=np.uint64)
        keys.write_u64(os.path.join(OUT, f"{side}.u64"), keys.pack(streams, start=first))
        keys.write_u64(os.path.join(OUT, f"{side}.offsets.u64"),
                       np.array([off for off, _ in rows], dtype=np.uint64))
        first += N
    keys.write_meta(os.path.join(OUT, "meta.json"), {
        "column": "streams",
        "value_type": "uint32",
        "a": {"n": N, "region": REGION, "date": DATES["a"], "first_index": 0},
        "b": {"n": N, "region": REGION, "date": DATES["b"], "first_index": N},
    })

    title, artist = header.index("title"), header.index("artist")
    print("| list | row | rank | streams | title | artist |")
    print("|---|--:|--:|--:|---|---|")
    index = 0
    for side in DATES:
        for _, row in found[side]:
            print(f"| {side.upper()} ({DATES[side]}) | {index} | {row[header.index('rank')]} | "
                  f"{int(row[col['streams']]):,} | {row[title]} | {row[artist]} |")
            index += 1


if __name__ == "__main__":
    main()
