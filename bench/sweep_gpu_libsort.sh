#!/usr/bin/env bash
# Library GPU sorts (Thrust, CUB) against CREW SORT on the same keys
# (ROADMAP M8): build/cuda libsort, and build/cuda sort rerun in the same
# session so the comparison doesn't mix runs from different days.
#
#   bench/sweep_gpu_libsort.sh [OUT_DIR [PART...]]   (default results/gpu_libsort, all parts)
#
# Parts, one CSV each (columns as results/gpu_sort.csv):
#   libs   thrust, thrust-merge, cub-radix, cub-merge (src/baselines_gpu.h) on the
#          first 1 M, 4 M, 10 M, 25 M and all 60.4 M flights, and on 60.4 M
#          random keys
#   bandwidth  GPU read/write/copy/memcpy and pinned h2d/d2h (build/cuda bandwidth)
#          on 461 MiB arrays (60.4 M keys), the ceiling for the sorts' passes
#   crew   CREW SORT v0 (M6) and shared-net (M7's pick) on the same inputs, each
#          at its fastest launch in results/gpu_sort_v1 (same for both variants):
#          1 M: 512x256, 4 M: 1024x256, 10 M: 2048x256, 25 M: 8192x256,
#          60.4 M (flights and random): 16384x256
# The sequential and OpenMP rows of the final table come from results/omp_sort
# (bench/sweep_omp_sort.sh, same machine). Table: .venv/bin/python bench/final_table.py
#
# Each call is its own build/cuda run (--reps 9 after a warm-up), and the
# charger is checked before each one: unplugged, the sweep stops.
# Resumable: a part whose CSV exists is skipped; each CSV is written as
# .partial and renamed when complete.
#
# Takes about 2 minutes, ~1.5 GB of RAM (1 GB of it page-locked) and up to
# ~2 GB of GPU memory. Refuses to start on a busy machine (load average or
# another GPU compute process) or on battery; FORCE=1 skips those checks.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${1:-results/gpu_libsort}
shift || true
ONLY=("$@")
REPS=9
LIBS=thrust,thrust-merge,cub-radix,cub-merge
CREW_VARIANTS=v0,shared-net
FLIGHTS=data/flights/keys.u64
FLIGHTS_N=60435613
RANDOM_KEYS=data/synthetic/random_a_100M.u64   # the same file as bench/sweep_gpu_sort.sh
# n (empty: all flights) and CREW SORT's launch for it.
SIZES=(1M 4M 10M 25M "")
declare -A LAUNCH=([1M]=512x256 [4M]=1024x256 [10M]=2048x256 [25M]=8192x256 [all]=16384x256)

on_ac() { [[ $(cat /sys/class/power_supply/ADP*/online 2>/dev/null | head -1 || true) != 0 ]]; }
load=$(cut -d' ' -f1 /proc/loadavg)
gpu_apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l || true)
if [[ ${FORCE:-0} != 1 ]] && { awk "BEGIN { exit !($load > 2.0) }" || (( gpu_apps > 0 )); }; then
    echo "machine busy (load $load, $gpu_apps GPU compute processes); FORCE=1 to run anyway" >&2
    exit 1
fi
if [[ ${FORCE:-0} != 1 ]] && ! on_ac; then
    echo "running on battery; plug in the charger (or FORCE=1 to run anyway)" >&2
    exit 1
fi

make -s build/cuda
mkdir -p "$OUT"
[[ -f $FLIGHTS ]] || { echo "missing $FLIGHTS (scripts/prepare_flights.py)" >&2; exit 1; }
if [[ ! -f $RANDOM_KEYS ]]; then
    mkdir -p data/synthetic
    .venv/bin/python scripts/gen_synthetic.py random 100000000 --seed 11 -o "$RANDOM_KEYS"
fi

gpu_query() {
    nvidia-smi --query-gpu="$1" --format=csv,noheader 2>/dev/null || echo ?
}
{
    echo "--- run started $(date -Iseconds)"
    echo "kernel: $(uname -r)"
    echo "gpu: $(gpu_query name,driver_version,memory.total,pcie.link.gen.max,pcie.link.width.max)"
    echo "gpu max clocks (sm, mem): $(gpu_query clocks.max.sm,clocks.max.mem)"
    echo "gpu power limit: $(gpu_query power.limit)"
    echo "gpu at start (pstate, temp, power, sm clock): $(gpu_query pstate,temperature.gpu,power.draw,clocks.sm)"
    echo "cuda: $(/opt/cuda/bin/nvcc --version | tail -2 | head -1)"
    echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
    echo "platform_profile: $(cat /sys/firmware/acpi/platform_profile 2>/dev/null || echo ?)"
    echo "on AC: $(cat /sys/class/power_supply/ADP*/online 2>/dev/null | head -1 || echo ?)"
    echo "memory: $(free -g | awk '/Mem:/ { print $2 " GiB" }')"
    echo "libraries: $LIBS; CREW SORT variants: $CREW_VARIANTS"
    echo "parts: ${ONLY[*]:-all}"
    echo "load average at start: $(cat /proc/loadavg)"
} >> "$OUT/machine.txt"

log() { echo "[$(date +%T)] $*"; }

# Wake the GPU and the PCIe link first: in a dry run the very first copies of
# the sweep ran 8x slower than all later ones despite the 1 s warm-up.
build/cuda bandwidth --n 16M --reps 3 --no-csv > /dev/null
echo "pcie link after warm-up (gen, width): $(gpu_query pcie.link.gen.current,pcie.link.width.current)" \
    >> "$OUT/machine.txt"
# The driver may drop the memory clock between reps (12001 -> 9001 MHz on the
# RTX 5070 Laptop), which makes bandwidth-bound sorts bimodal; see
# docs/gpu_libsort.md. Record what the clock does during a short run.
build/cuda bandwidth --n 16M --reps 3 --no-csv > /dev/null &
sleep 0.5
echo "gpu memory clock under load: $(gpu_query pstate,clocks.mem)" >> "$OUT/machine.txt"
wait

for part in libs bandwidth crew; do
    if (( ${#ONLY[@]} )) && [[ ! " ${ONLY[*]} " == *" $part "* ]]; then
        continue
    fi
    if [[ -f $OUT/$part.csv ]]; then
        log "$part: already done, skipping"
        continue
    fi
    csv="$OUT/$part.csv.partial"
    rm -f "$csv"
    log "$part"
    if [[ $part == bandwidth ]]; then
        build/cuda bandwidth --n $FLIGHTS_N --reps $REPS --csv "$csv" > /dev/null
        mv "$csv" "$OUT/$part.csv"
        continue
    fi
    run() {   # FILE N(empty: all keys) LAUNCH
        local file=$1 n=$2 launch=$3
        if [[ ${FORCE:-0} != 1 ]] && ! on_ac; then
            echo "charger unplugged during $part; stopping ($csv left incomplete)" >&2
            echo "stopped on battery during $part at $(date -Iseconds)" >> "$OUT/machine.txt"
            exit 1
        fi
        if [[ $part == libs ]]; then
            build/cuda libsort "$file" --lib $LIBS ${n:+--n "$n"} --reps $REPS --csv "$csv"
        else
            build/cuda sort "$file" --launch "$launch" --variant $CREW_VARIANTS ${n:+--n "$n"} \
                --reps $REPS --csv "$csv"
        fi 2>&1 > /dev/null | sed "s|^|  ${n:-all} $file: |" >&2
    }
    for n in "${SIZES[@]}"; do run "$FLIGHTS" "$n" "${LAUNCH[${n:-all}]}"; done
    run "$RANDOM_KEYS" $FLIGHTS_N "${LAUNCH[all]}"
    mv "$csv" "$OUT/$part.csv"
done

{
    echo "gpu at end (pstate, temp, power, sm clock): $(gpu_query pstate,temperature.gpu,power.draw,clocks.sm)"
    echo "load average at end: $(cat /proc/loadavg)"
} >> "$OUT/machine.txt"
log "done: $OUT"
