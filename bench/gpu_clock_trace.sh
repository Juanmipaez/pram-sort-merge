#!/usr/bin/env bash
# What the GPU's clocks do during the sorts of bench/sweep_gpu_libsort.sh
# (docs/gpu_libsort.md, "The memory clock"): CUB radix and merge sort and CREW
# SORT v0 and shared-net on all flights, every rep's time printed, with
# nvidia-smi sampling the P-state, clocks, power and clock-event reasons every
# 200 ms. Nothing goes to the result CSVs.
#
#   bench/gpu_clock_trace.sh [OUT_DIR]   (default results/gpu_libsort/clock_trace)
#
# Writes OUT_DIR/runs.txt (build/cuda output: per-rep times, medians, checks)
# and OUT_DIR/clocks.csv. Takes about 30 s. Refuses on a busy machine or on
# battery unless FORCE=1.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${1:-results/gpu_libsort/clock_trace}
FLIGHTS=data/flights/keys.u64
REPS=15

load=$(cut -d' ' -f1 /proc/loadavg)
gpu_apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l || true)
on_ac=$(cat /sys/class/power_supply/ADP*/online 2>/dev/null | head -1 || echo 1)
if [[ ${FORCE:-0} != 1 ]] && { awk "BEGIN { exit !($load > 2.0) }" || (( gpu_apps > 0 )) || [[ $on_ac == 0 ]]; }; then
    echo "machine busy or on battery (load $load, $gpu_apps GPU processes, AC $on_ac); FORCE=1 to run anyway" >&2
    exit 1
fi

make -s build/cuda
mkdir -p "$OUT"
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_event_reasons.active \
    --format=csv -lms 200 > "$OUT/clocks.csv" &
smi=$!
trap 'kill $smi 2>/dev/null || true' EXIT
{
    echo "# $(date -Iseconds), load $(cut -d' ' -f1-3 /proc/loadavg), AC $on_ac"
    echo "# idle before: $(nvidia-smi --query-gpu=pstate,clocks.mem --format=csv,noheader)"
    build/cuda libsort "$FLIGHTS" --lib cub-radix,cub-merge --reps $REPS --no-csv
    build/cuda sort "$FLIGHTS" --launch 16384x256 --variant v0,shared-net --reps $REPS --no-csv
} > "$OUT/runs.txt" 2>&1
sleep 0.5
echo "wrote $OUT/runs.txt and $OUT/clocks.csv"
