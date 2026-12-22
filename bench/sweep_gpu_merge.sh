#!/usr/bin/env bash
# CREW MERGE on the GPU (RTX 5070 Laptop) across launch configurations, next
# to the GPU's memory and PCIe bandwidth (ROADMAP M5).
#
#   bench/sweep_gpu_merge.sh [OUT_DIR [PART...]]   (default results/gpu_merge, all parts)
#
# Parts, one CSV each (columns as results/gpu.csv):
#   bandwidth  build/cuda bandwidth at the merge sizes and at 1 GiB
#   spotify    Spotify A + B (20.3 M): the p series, block shapes and course configs
#   random     two lists of 100 M random keys: the same launches
#   sizes      the input-size series of M4 (Spotify 1 M, 4 M; random 1 M-50 M), p series
# The p series is p = 2^5 .. 2^24 with 256 threads per block (one block of p
# threads below 256); the block shapes are 32..1024 threads per block at
# p = 2^14, 2^17 and 2^20; the course configs are 8x32 and 32x128.
#
# The CPU baselines for the comparison are results/omp_scaling/{seq,close-active}.csv
# (bench/sweep_omp_scaling.sh, same input files). Resumable: a part whose CSV
# exists is skipped; each CSV is written as .partial and renamed when complete.
# Plots: .venv/bin/python bench/plot.py gpu-merge
#
# Takes about 10 minutes and ~8 GB of RAM (4.8 GB of it page-locked) and 3.3 GB
# of GPU memory. Refuses to start on a busy machine (load average or another
# GPU compute process) or on battery; FORCE=1 skips those checks.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${1:-results/gpu_merge}
shift || true
ONLY=("$@")
REPS=9
SPOTIFY=(data/spotify/a.u64 data/spotify/b.u64)
RANDOM_N=100000000
RANDOM_AB=(data/synthetic/random_a_100M.u64 data/synthetic/random_b_100M.u64)
SPOTIFY_N=20321904            # |A| + |B|

load=$(cut -d' ' -f1 /proc/loadavg)
gpu_apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l || true)
if [[ ${FORCE:-0} != 1 ]] && { awk "BEGIN { exit !($load > 2.0) }" || (( gpu_apps > 0 )); }; then
    echo "machine busy (load $load, $gpu_apps GPU compute processes); FORCE=1 to run anyway" >&2
    exit 1
fi
# On battery the laptop lowers its power limits, and the CPU baselines
# (results/omp_scaling) were measured on AC.
on_ac=$(cat /sys/class/power_supply/ADP*/online 2>/dev/null | head -1 || true)
if [[ ${FORCE:-0} != 1 && $on_ac == 0 ]]; then
    echo "running on battery; plug in the charger (or FORCE=1 to run anyway)" >&2
    exit 1
fi

make -s build/cuda
mkdir -p "$OUT" data/synthetic
for f in "${SPOTIFY[@]}"; do [[ -f $f ]] || { echo "missing $f" >&2; exit 1; }; done
[[ -f ${RANDOM_AB[0]} ]] || .venv/bin/python scripts/gen_synthetic.py random $RANDOM_N \
    --seed 11 -o "${RANDOM_AB[0]}"
[[ -f ${RANDOM_AB[1]} ]] || .venv/bin/python scripts/gen_synthetic.py random $RANDOM_N \
    --seed 12 --start $RANDOM_N -o "${RANDOM_AB[1]}"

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
    for e in 14 17 20; do
        for t in 32 64 128 512 1024; do     # 256 is in the p series
            list+=("$(((1 << e) / t))x$t")
        done
    done
    local IFS=,; echo "${list[*]}"
}
COURSE=8x32,32x128
ALL_LAUNCHES="$(p_series 5 24),$(shapes),$COURSE"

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
    echo "parts: ${ONLY[*]:-all}"
    echo "load average at start: $(cat /proc/loadavg)"
} >> "$OUT/machine.txt"

log() { echo "[$(date +%T)] $*"; }

for part in bandwidth spotify random sizes; do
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
    merge() {   # A B launches [--n N]
        build/cuda merge "$1" "$2" --launch "$3" "${@:4}" --reps $REPS --csv "$csv" > /dev/null
    }
    case $part in
    bandwidth)
        for n in 1M 4M 20M $SPOTIFY_N 50M 134217728 200M; do
            build/cuda bandwidth --n "$n" --reps $REPS --csv "$csv" > /dev/null
        done ;;
    spotify) merge "${SPOTIFY[@]}" "$ALL_LAUNCHES" ;;
    random)  merge "${RANDOM_AB[@]}" "$ALL_LAUNCHES" ;;
    sizes)
        for n in 1M 4M; do merge "${SPOTIFY[@]}" "$(p_series 8 22)" --n "$n"; done
        for n in 1M 4M 20M 50M; do merge "${RANDOM_AB[@]}" "$(p_series 8 22)" --n "$n"; done ;;
    esac
    mv "$csv" "$OUT/$part.csv"
done

{
    echo "gpu at end (pstate, temp, power, sm clock): $(gpu_query pstate,temperature.gpu,power.draw,clocks.sm)"
    echo "load average at end: $(cat /proc/loadavg)"
} >> "$OUT/machine.txt"
log "done: $OUT"
