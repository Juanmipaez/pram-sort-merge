"""data/raw/flights/20??.csv -> data/flights/{flights.csv,keys.u64,offsets.u64,meta.json}

Keeps year order, drops rows with an empty ARR_DELAY, copies every kept line
byte for byte. offsets[i] is where the line of flight i starts in flights.csv.
"""
import glob
import os
from array import array

import numpy as np

import keys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "flights")
OUT = os.path.join(ROOT, "data", "flights")


def main():
    files = sorted(glob.glob(os.path.join(RAW, "20??.csv")))
    if len(files) != 10:
        raise SystemExit(f"expected 10 yearly CSVs in {RAW}, found {len(files)}")
    os.makedirs(OUT, exist_ok=True)

    csv_path = os.path.join(OUT, "flights.csv")
    delays, offsets = array("f"), array("Q")
    per_year, header, negative_zeros, pos = {}, None, 0, 0

    with open(csv_path + ".tmp", "wb", buffering=1 << 24) as out:
        for path in files:
            with open(path, "rb", buffering=1 << 24) as f:
                first = f.readline()
                if header is None:
                    header = first
                    col = first.rstrip(b"\r\n").split(b",").index(b"ARR_DELAY")
                    pos = out.write(header)
                elif first != header:
                    raise SystemExit(f"{path}: header differs from {files[0]}")
                before = len(delays)
                for line in f:
                    # Plain splitting is only valid without quoted fields.
                    if b'"' in line:
                        raise SystemExit(f"{path}: unexpected quoted field: {line!r}")
                    field = line.split(b",", col + 1)[col]
                    if not field.strip():
                        continue
                    value = float(field)
                    if value == 0.0 and field.lstrip().startswith(b"-"):
                        negative_zeros += 1
                    delays.append(value)
                    offsets.append(pos)
                    if not line.endswith(b"\n"):
                        line += b"\n"
                    pos += out.write(line)
            year = os.path.basename(path)[:4]
            per_year[year] = len(delays) - before
            print(f"{year}: {per_year[year]:,} flights", flush=True)
    os.replace(csv_path + ".tmp", csv_path)

    x = np.frombuffer(delays, dtype=np.float32)
    if not np.isfinite(x).all():
        raise SystemExit("non-finite ARR_DELAY found")
    keys.write_u64(os.path.join(OUT, "keys.u64"), keys.pack(keys.from_float32(x)))
    keys.write_u64(os.path.join(OUT, "offsets.u64"), np.frombuffer(offsets, dtype=np.uint64))
    keys.write_meta(os.path.join(OUT, "meta.json"), {
        "n": len(x),
        "column": "ARR_DELAY",
        "value_type": "float32",
        "per_year": per_year,
        "negative_zeros": negative_zeros,
        "min": float(x.min()),
        "max": float(x.max()),
    })
    print(f"total: {len(x):,} flights, {negative_zeros} written as -0.0")


if __name__ == "__main__":
    main()
