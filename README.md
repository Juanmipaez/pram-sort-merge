# pram-sort-merge

Classic PRAM algorithms (S. G. Akl's CREW MERGE and CREW SORT) implemented in CUDA C and C + OpenMP,
and measured against sequential code and library sorts on real hardware.

**Status: work in progress.**

## Data

Needs `curl`, `unzip`, numpy and about 25 GB of free disk. Kaggle serves both datasets without a login.

```sh
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
./scripts/download_flights.sh && .venv/bin/python scripts/prepare_flights.py
./scripts/download_spotify.sh && .venv/bin/python scripts/prepare_spotify.py
make && build/show flights --check && build/show spotify --check
```

The key format is described in [docs/keys.md](docs/keys.md).

## Results so far

All results, two summary plots and the final table: [docs/results.md](docs/results.md).

- [CREW MERGE on 24 CPU cores (OpenMP)](docs/omp_scaling.md): memory-bandwidth bound from ~8 threads;
  3.95× over SEQUENTIAL MERGE on 200 M random keys, 2.52× on the Spotify merge.

## Credits

This project grew out of two course projects for Computación Paralela (UNAL, 2026-2) by
Rusbel Danilo Jaramillo, Juan Camilo Marín and Juan Miguel Páez Tatis.
This repository is an independent rewrite and extension.
