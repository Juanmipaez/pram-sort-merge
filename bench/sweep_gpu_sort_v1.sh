#!/usr/bin/env bash
# CREW SORT v1 on the GPU (RTX 5070 Laptop): every --variant of build/cuda sort
# against M6's v0, on the flights and on random keys (ROADMAP M7, GPU v1).
#
#   bench/sweep_gpu_sort_v1.sh [OUT_DIR [PART...]]   (default results/gpu_sort_v1, all parts)
#
# Variants (src/crew_sort_cuda.cu), each one change on top of another, so each
# change is measured on its own:
#   v0          M6: per-thread QUICKSORT, then 2 kernels per merge round
#   net         v0 with a bitonic network in registers for chunks <= 32 keys
#   block       local sort + the in-block rounds (2w | threads per block) in one
#               kernel, __syncthreads() as the barrier, keys in global memory
#   shared      block with the block's keys in shared memory
#   shared-net  shared with the network for the local sort
# A variant that can't run a launch is skipped by build/cuda with a message:
# shared/shared-net need 2 T m keys in shared memory (at 60.4 M keys and 256
# threads per block, only from p = 2^22), and the network kernels hold at most
# 640 threads per block.
#
# Parts, one CSV each (columns as results/gpu_sort.csv):
#   full    all 60.4 M flights, p = 2^12 .. 2^24, 256 threads per block
#   shapes  all flights, p = 2^20, 2^22, 2^24 with 32..1024 threads per block
#           (the number of in-block rounds is log2 of it)
#   sizes   the first 1 M, 4 M, 10 M and 25 M flights, p = 2^10 .. 2^24
#   random  60.4 M random keys (as many as the flights), p = 2^12 .. 2^24
# The p series starts at 2^12 because below it v0's per-thread QUICKSORT alone
# takes seconds at 60 M keys (results/gpu_sort). The sequential baselines are
# results/gpu_sort/seq.csv (bench/sweep_gpu_sort.sh, same machine).
#
# Each launch is its own build/cuda run (all variants, --reps 9 after a warm-up),
# and the charger is checked before each one: unplugged, the sweep stops.
# Resumable: a part whose CSV exists is skipped; each CSV is written as
# .partial and renamed when complete.
# Plots: .venv/bin/python bench/plot.py gpu-sort-v1
#
# Takes about 15 minutes, ~1.5 GB of RAM (1 GB of it page-locked) and up to
# 1.8 GB of GPU memory. Refuses to start on a busy machine (load average or
# another GPU compute process) or on battery; FORCE=1 skips those checks.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${1:-results/gpu_sort_v1}
shift || true
ONLY=("$@")
REPS=9
VARIANTS=v0,net,block,shared,shared-net
FLIGHTS=data/flights/keys.u64
SIZES=(1M 4M 10M 25M)         # plus all 60,435,613 flights
FLIGHTS_N=60435613
RANDOM_KEYS=data/synthetic/random_a_100M.u64   # the same file as bench/sweep_gpu_sort.sh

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
if [[ ! -f $RANDOM_KEYS ]] && { (( ! ${#ONLY[@]} )) || [[ " ${ONLY[*]} " == *" random "* ]]; }; then
    mkdir -p data/synthetic
    .venv/bin/python scripts/gen_synthetic.py random 100000000 --seed 11 -o "$RANDOM_KEYS"
fi

# Launches, as BLOCKSxTHREADS, one per line.
p_series() {   # from to (exponents of 2), 256 threads per block
    local e
    for ((e = $1; e <= $2; e++)); do echo "$(((1 << e) / 256))x256"; done
}
shapes() {
    local e t
    for e in 20 22 24; do
        for t in 32 64 128 512 1024; do echo "$(((1 << e) / t))x$t"; done   # 256: in full
    done
}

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
    echo "variants: $VARIANTS"
    echo "parts: ${ONLY[*]:-all}"
    echo "load average at start: $(cat /proc/loadavg)"
} >> "$OUT/machine.txt"

log() { echo "[$(date +%T)] $*"; }

for part in full shapes sizes random; do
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
    sort_gpu() {   # FILE N(empty: all keys) LAUNCH...
        local file=$1 n=$2 launch
        shift 2
        for launch in "$@"; do
            if [[ ${FORCE:-0} != 1 ]] && ! on_ac; then
                echo "charger unplugged during $part; stopping ($csv left incomplete)" >&2
                echo "stopped on battery during $part at $(date -Iseconds)" >> "$OUT/machine.txt"
                exit 1
            fi
            build/cuda sort "$file" --launch "$launch" --variant $VARIANTS ${n:+--n "$n"} \
                --reps $REPS --csv "$csv" 2>&1 > /dev/null | sed "s/^/  $launch: /" >&2
        done
    }
    case $part in
    full)   mapfile -t l < <(p_series 12 24); sort_gpu "$FLIGHTS" "" "${l[@]}" ;;
    shapes) mapfile -t l < <(shapes);         sort_gpu "$FLIGHTS" "" "${l[@]}" ;;
    sizes)
        mapfile -t l < <(p_series 10 24)
        for n in "${SIZES[@]}"; do sort_gpu "$FLIGHTS" "$n" "${l[@]}"; done ;;
    random) mapfile -t l < <(p_series 12 24); sort_gpu "$RANDOM_KEYS" $FLIGHTS_N "${l[@]}" ;;
    esac
    mv "$csv" "$OUT/$part.csv"
done

{
    echo "gpu at end (pstate, temp, power, sm clock): $(gpu_query pstate,temperature.gpu,power.draw,clocks.sm)"
    echo "load average at end: $(cat /proc/loadavg)"
} >> "$OUT/machine.txt"
log "done: $OUT"
