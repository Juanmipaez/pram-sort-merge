#!/usr/bin/env bash
# CREW SORT on the GPU (RTX 5070 Laptop) on the flights, 1 M keys to all
# 60.4 M, across launch configurations, with the local sort and every merge
# round timed separately (ROADMAP M6).
#
#   bench/sweep_gpu_sort.sh [OUT_DIR [PART...]]   (default results/gpu_sort, all parts)
#
# Parts, one CSV each:
#   seq    SEQUENTIAL QUICKSORT, MERGESORT and C's qsort on one P-core
#          (taskset -c 2) at every size (columns as results/cpu.csv)
#   full   all 60.4 M flights: the p series, block shapes and course launches
#          (columns as results/gpu_sort.csv)
#   sizes  the first 1 M, 4 M, 10 M and 25 M flights: the p series and the
#          course launches
#   random 60.4 M random keys (as many as the flights), p = 2^12 .. 2^24:
#          separates what the flights data does to the rounds from what the
#          algorithm does
#   balance bench/crew_balance.py on the flights and the random keys (not timed,
#          CPU only): the longest segment each merge round gives a processor,
#          against n/p, at p = 2^12, 2^13, 2^16, 2^20 and 2^22
# The p series is p = 2^8 .. 2^24 with 256 threads per block (one block of 256
# at p = 256); the block shapes are 32..1024 threads per block at p = 2^12,
# 2^16 and 2^22; the course launches are 8x32 and 32x128. Below p = 256 each
# thread's QUICKSORT alone takes tens of seconds at 60 M, so the series starts
# there. --n N takes the first N flights in file (year) order, as the course
# took the first N rows of its CSV.
#
# The GPU bandwidth ceilings for the write-up are results/gpu_merge/bandwidth.csv
# (bench/sweep_gpu_merge.sh). Resumable: a part whose CSV exists is skipped;
# each CSV is written as .partial and renamed when complete.
# Plots: .venv/bin/python bench/plot.py gpu-sort
#
# Takes about 15 minutes (2 of them for balance, which is CPU only), ~1.5 GB
# of RAM (1 GB of it page-locked) and up to 1.8 GB of GPU memory. Refuses to
# start on a busy machine (load average or another GPU compute process) or on
# battery; FORCE=1 skips those checks.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${1:-results/gpu_sort}
shift || true
ONLY=("$@")
REPS=9
SEQ_REPS=5
SEQ_CPU=2                     # a P-core
FLIGHTS=data/flights/keys.u64
SIZES=(1M 4M 10M 25M)         # plus all 60,435,613 flights
FLIGHTS_N=60435613
RANDOM_KEYS=data/synthetic/random_a_100M.u64   # the same file as bench/sweep_gpu_merge.sh

load=$(cut -d' ' -f1 /proc/loadavg)
gpu_apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l || true)
if [[ ${FORCE:-0} != 1 ]] && { awk "BEGIN { exit !($load > 2.0) }" || (( gpu_apps > 0 )); }; then
    echo "machine busy (load $load, $gpu_apps GPU compute processes); FORCE=1 to run anyway" >&2
    exit 1
fi
on_ac=$(cat /sys/class/power_supply/ADP*/online 2>/dev/null | head -1 || true)
if [[ ${FORCE:-0} != 1 && $on_ac == 0 ]]; then
    echo "running on battery; plug in the charger (or FORCE=1 to run anyway)" >&2
    exit 1
fi

make -s build/cuda build/seq
mkdir -p "$OUT"
[[ -f $FLIGHTS ]] || { echo "missing $FLIGHTS (scripts/prepare_flights.py)" >&2; exit 1; }
if [[ ! -f $RANDOM_KEYS ]] && { (( ! ${#ONLY[@]} )) || [[ " ${ONLY[*]} " == *" random "* ]] \
                              || [[ " ${ONLY[*]} " == *" balance "* ]]; }; then
    mkdir -p data/synthetic
    .venv/bin/python scripts/gen_synthetic.py random 100000000 --seed 11 -o "$RANDOM_KEYS"
fi

# Launch lists, as BLOCKSxTHREADS.
p_series() {   # from to (exponents of 2)
    local list=() e p
    for ((e = $1; e <= $2; e++)); do
        p=$((1 << e))
        if ((p < 256)); then list+=("1x$p"); else list+=("$((p / 256))x256"); fi
    done
    local IFS=,; echo "${list[*]}"
}
shapes() {
    local list=() e t
    for e in 12 16 22; do
        for t in 32 64 128 512 1024; do     # 256 is in the p series
            list+=("$(((1 << e) / t))x$t")
        done
    done
    local IFS=,; echo "${list[*]}"
}
COURSE=8x32,32x128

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
    echo "seq baselines on CPU $SEQ_CPU (P-cores: $(cat /sys/devices/cpu_core/cpus 2>/dev/null || echo ?))"
    echo "platform_profile: $(cat /sys/firmware/acpi/platform_profile 2>/dev/null || echo ?)"
    echo "on AC: $(cat /sys/class/power_supply/ADP*/online 2>/dev/null | head -1 || echo ?)"
    echo "memory: $(free -g | awk '/Mem:/ { print $2 " GiB" }')"
    echo "parts: ${ONLY[*]:-all}"
    echo "load average at start: $(cat /proc/loadavg)"
} >> "$OUT/machine.txt"

log() { echo "[$(date +%T)] $*"; }

for part in seq full sizes random balance; do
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
    sort_gpu() {   # launches [N [FILE]] (N empty: all keys)
        build/cuda sort "${3:-$FLIGHTS}" --launch "$1" ${2:+--n "$2"} --reps $REPS \
            --csv "$csv" > /dev/null
    }
    case $part in
    seq)
        for n in "${SIZES[@]}" all; do
            nflag=(--n "$n")
            [[ $n == all ]] && nflag=()
            for v in quicksort mergesort qsort; do
                taskset -c $SEQ_CPU build/seq sort $v "$FLIGHTS" "${nflag[@]}" \
                    --reps $SEQ_REPS --csv "$csv" > /dev/null
            done
        done ;;
    full) sort_gpu "$(p_series 8 24),$(shapes),8x32" ;;   # 32x128 is a shape
    sizes)
        for n in "${SIZES[@]}"; do sort_gpu "$(p_series 8 24),$COURSE" "$n"; done ;;
    random) sort_gpu "$(p_series 12 24)" $FLIGHTS_N "$RANDOM_KEYS" ;;
    balance)
        for f in "$FLIGHTS" "$RANDOM_KEYS"; do
            .venv/bin/python bench/crew_balance.py "$f" --n $FLIGHTS_N \
                --p 4096,8192,65536,1048576,4194304 -o "$csv" 2> /dev/null
        done ;;
    esac
    mv "$csv" "$OUT/$part.csv"
done

{
    echo "gpu at end (pstate, temp, power, sm clock): $(gpu_query pstate,temperature.gpu,power.draw,clocks.sm)"
    echo "load average at end: $(cat /proc/loadavg)"
} >> "$OUT/machine.txt"
log "done: $OUT"
