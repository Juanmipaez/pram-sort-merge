"""numpy mirror of src/keys.h. `build/show --check` verifies both agree."""
import json
import os

import numpy as np

MAX_INDEX = 0xFFFFFFFE


def from_float32(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    return np.where(u >> 31, ~u, u ^ np.uint32(0x80000000))


def pack(values, start=0):
    """Keys for `values` (uint32), with original indices start, start+1, ..."""
    n = len(values)
    assert start + n - 1 <= MAX_INDEX
    index = np.arange(start, start + n, dtype=np.uint64)
    return (np.asarray(values, dtype=np.uint64) << np.uint64(32)) | index


def write_u64(path, array):
    """Raw little-endian uint64, no header. Atomic: never leaves a partial file."""
    np.asarray(array, dtype="<u8").tofile(path + ".tmp")
    os.replace(path + ".tmp", path)


def write_meta(path, meta):
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
