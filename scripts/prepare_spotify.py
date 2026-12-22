"""data/raw/spotify/charts.csv -> data/spotify/{a,b}.u64 + offsets + meta.json

Top-200 rows are those with a non-empty `streams`. A = 2017-2019, B = 2020-2021,
both in file order. Offsets point into the raw charts.csv, which must be kept.
B's indices continue after A's, so all keys of A and B are distinct.
"""
import csv
import os
from array import array

import numpy as np

import keys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "raw", "spotify", "charts.csv")
OUT = os.path.join(ROOT, "data", "spotify")
YEARS = {"a": ("2017", "2018", "2019"), "b": ("2020", "2021")}
EXPECTED = {"a": 11_336_051, "b": 8_985_853}  # course counts


def main():
    os.makedirs(OUT, exist_ok=True)
    streams = {s: array("Q") for s in YEARS}
    offsets = {s: array("Q") for s in YEARS}
    side_of = {year: side for side, years in YEARS.items() for year in years}
    pos = 0

    def lines(f):
        """Feed the CSV reader while counting the bytes it has consumed."""
        nonlocal pos
        for raw in f:
            pos += len(raw)
            yield raw.decode("utf-8")

    with open(SRC, "rb", buffering=1 << 24) as f:
        reader = csv.reader(lines(f))
        header = next(reader)
        i_date, i_streams = header.index("date"), header.index("streams")
        if i_streams != len(header) - 1:
            raise SystemExit("expected `streams` to be the last column")
        start = pos  # the reader takes whole lines, so records start here
        for row in reader:
            value = row[i_streams]
            if value:
                side = side_of.get(row[i_date][:4])
                if side:
                    n = int(value)
                    if not 0 <= n < 2**32:
                        raise SystemExit(f"streams out of uint32 range: {n}")
                    streams[side].append(n)
                    offsets[side].append(start)
            start = pos

    counts = {s: len(streams[s]) for s in YEARS}
    first = 0
    for side in YEARS:
        values = np.frombuffer(streams[side], dtype=np.uint64)
        keys.write_u64(os.path.join(OUT, f"{side}.u64"), keys.pack(values, start=first))
        keys.write_u64(os.path.join(OUT, f"{side}.offsets.u64"),
                       np.frombuffer(offsets[side], dtype=np.uint64))
        first += len(values)
    keys.write_meta(os.path.join(OUT, "meta.json"), {
        "column": "streams",
        "value_type": "uint32",
        "a": {"n": counts["a"], "years": YEARS["a"], "first_index": 0},
        "b": {"n": counts["b"], "years": YEARS["b"], "first_index": counts["a"]},
    })

    for side in YEARS:
        print(f"{side.upper()}: {counts[side]:,} rows (expected {EXPECTED[side]:,})")
    if counts != EXPECTED:
        raise SystemExit("row counts differ from the course counts")


if __name__ == "__main__":
    main()
