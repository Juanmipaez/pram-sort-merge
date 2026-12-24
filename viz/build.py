"""Regenerates the traces embedded in viz/index.html.

    .venv/bin/python viz/build.py            # needs build/omp (and build/cuda)

Runs `build/omp merge --trace-json` (and `build/cuda merge --trace-json` for
the GPU example) on small inputs, adds a title, a description and, for the
Spotify example, each record's title and artist (read through the offsets
files from data/raw/spotify/charts.csv), and replaces the JSON between the
`traces:begin` / `traces:end` markers in viz/index.html. The page itself needs
no build step: open it in a browser, or load any other --trace-json file in it.

Inputs: data/example/ (scripts/prepare_example.py) and two few-unique lists
written to data/synthetic/viz/ by scripts/gen_synthetic.py. A trace whose
program is missing (build/cuda without a GPU build) is skipped with a message.
"""
import csv
import json
import os
import re
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGE = os.path.join(ROOT, "viz", "index.html")
EXAMPLE = "data/example"
SYNTH = "data/synthetic/viz"
CHARTS = os.path.join(ROOT, "data", "raw", "spotify", "charts.csv")

COLOMBIA = ("A = the first 10 Top-200 entries for Colombia on 2019-12-31, B = the same on "
            "2020-12-31, merged by daily streams (the course's example). Hover a key to see the song.")
TRACES = [
    {
        "id": "colombia-p3",
        "title": "Spotify Colombia, 10 + 10, p = 3",
        "about": COLOMBIA,
        "value_name": "daily streams",
        "cmd": ["build/omp", "merge", "branchless", f"{EXAMPLE}/a.u64", f"{EXAMPLE}/b.u64",
                "--threads", "3"],
        "records": "example",
    },
    {
        "id": "colombia-p4",
        "title": "Spotify Colombia, 10 + 10, p = 4",
        "about": COLOMBIA + " With p = 4, processor 4 starts at Q(4) = (11, 9): A is used up, "
                 "so it writes only keys of B.",
        "value_name": "daily streams",
        "cmd": ["build/omp", "merge", "branchless", f"{EXAMPLE}/a.u64", f"{EXAMPLE}/b.u64",
                "--threads", "4"],
        "records": "example",
    },
    {
        "id": "colombia-gpu",
        "title": "Same example on the GPU, 2 blocks × 2 threads",
        "about": "build/cuda runs one PRAM processor per CUDA thread. The pivots, V, Q(i) and "
                 "every segment are the same as with OpenMP and p = 4.",
        "value_name": "daily streams",
        "cmd": ["build/cuda", "merge", f"{EXAMPLE}/a.u64", f"{EXAMPLE}/b.u64",
                "--launch", "2x2"],
        "records": "example",
    },
    {
        "id": "ties-p5",
        "title": "Synthetic, 18 + 14 keys with many equal values, p = 5",
        "about": "Values from 0 to 15, so many are equal. Each key also carries its original "
                 "index (shown as #index), which breaks every tie, so all keys are distinct, "
                 "as CREW MERGE requires (see docs/keys.md).",
        "value_name": "value",
        "cmd": ["build/omp", "merge", "branchless", f"{SYNTH}/a.u64", f"{SYNTH}/b.u64",
                "--threads", "5"],
        "gen": [["few-unique", "18", "--seed", "5", "-o", f"{SYNTH}/a.u64"],
                ["few-unique", "14", "--seed", "6", "--start", "18", "-o", f"{SYNTH}/b.u64"]],
    },
]


def example_records():
    """{index: {label, detail}} for the 20 rows of data/example."""
    with open(os.path.join(ROOT, EXAMPLE, "meta.json")) as f:
        meta = json.load(f)
    out = {}
    with open(CHARTS, "rb") as csvf:
        header = next(csv.reader([csvf.readline().decode("utf-8")]))
        col = {name: header.index(name) for name in ("title", "artist", "date", "rank", "region")}
        for side in ("a", "b"):
            offsets = np.fromfile(os.path.join(ROOT, EXAMPLE, f"{side}.offsets.u64"), dtype="<u8")
            first = meta[side]["first_index"]
            for i, off in enumerate(offsets):
                csvf.seek(int(off))
                row = next(csv.reader([csvf.readline().decode("utf-8")]))
                out[str(first + i)] = {
                    "label": f"{row[col['title']]} · {row[col['artist']]}",
                    "detail": f"{row[col['region']]}, {row[col['date']]}, rank {row[col['rank']]}",
                }
    return out


def run_trace(spec):
    for args in spec.get("gen", []):
        os.makedirs(os.path.join(ROOT, SYNTH), exist_ok=True)
        subprocess.run([sys.executable, "scripts/gen_synthetic.py", *args], cwd=ROOT, check=True,
                       stdout=subprocess.DEVNULL)
    if not os.path.exists(os.path.join(ROOT, spec["cmd"][0])):
        print(f"skip {spec['id']}: {spec['cmd'][0]} is missing")
        return None
    out = subprocess.run([*spec["cmd"], "--trace-json", "-"], cwd=ROOT, capture_output=True,
                         text=True)
    if out.returncode != 0:
        print(f"skip {spec['id']}: {out.stderr.strip()}")
        return None
    trace = json.loads(out.stdout)
    if not trace["check"]:
        sys.exit(f"{spec['id']}: the trace's C differs from SEQUENTIAL MERGE")
    trace.update(id=spec["id"], title=spec["title"], about=spec["about"],
                 value_name=spec["value_name"])
    return trace


def main():
    records = None
    traces = []
    for spec in TRACES:
        trace = run_trace(spec)
        if trace is None:
            continue
        if spec.get("records") == "example":
            if records is None:
                records = example_records() if os.path.exists(CHARTS) else {}
            if records:
                trace["records"] = records
        traces.append(trace)
        print(f"{spec['id']}: r = {trace['r']}, s = {trace['s']}, p = {trace['p']}")

    with open(PAGE, encoding="utf-8") as f:
        page = f.read()
    # Inside <script>, "</" would end the element early.
    blob = json.dumps(traces, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    pattern = re.compile(r"(<!-- traces:begin -->\n).*?(\n<!-- traces:end -->)", re.S)
    if not pattern.search(page):
        sys.exit("viz/index.html has no traces:begin / traces:end markers")
    page = pattern.sub(lambda m: f'{m.group(1)}<script type="application/json" id="traces">'
                                 f"{blob}</script>{m.group(2)}", page)
    with open(PAGE, "w", encoding="utf-8") as f:
        f.write(page)
    print(f"wrote {len(traces)} traces into {os.path.relpath(PAGE, ROOT)}")


if __name__ == "__main__":
    main()
