#!/usr/bin/env bash
# How CREW MERGE (OpenMP) scales on the 24 cores (8 P + 16 E) of the
# Core Ultra 9 275HX, next to the machine's memory bandwidth (ROADMAP M4).
#
#   bench/sweep_omp_scaling.sh [OUT_DIR [CONFIG...]]   (default results/omp_scaling, all)
#
# Writes one CSV per thread-placement configuration (bandwidth probe rows and
# CREW MERGE rows, same columns as results/cpu.csv), seq.csv with the
# single-thread SEQUENTIAL MERGE baselines pinned to a P-core, and appends the
# machine's state to machine.txt. Resumable: a configuration (or seq.csv) whose
# CSV already exists is skipped; each CSV is written as .partial and renamed
# when complete. Plots: .venv/bin/python bench/plot.py omp-scaling
#
# Inputs: data/spotify/{a,b}.u64 (scripts/prepare_spotify.py) and two random
# lists of 100 M keys, generated here if missing (B's indices start after A's,
# so all keys are distinct). The full sweep takes about 30 minutes and needs
# ~6 GB of RAM.
#
# Refuses to start on a busy machine (load average or GPU in use); FORCE=1
# skips that check.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${1:-results/omp_scaling}
shift || true
ONLY=("$@")
REPS=7
SPOTIFY=(data/spotify/a.u64 data/spotify/b.u64)
RANDOM_N=100000000
RANDOM_AB=(data/synthetic/random_a_100M.u64 data/synthetic/random_b_100M.u64)
SEQ_CPU=2                     # a P-core, as for every single-thread benchmark

# name | CPUs (taskset) | OMP_PLACES | OMP_PROC_BIND | OMP_WAIT_POLICY | thread counts | extras
# Unset variables are left to libgomp's defaults (OMP_WAIT_POLICY unset: spin
# for a while, then sleep). "extras": also the branchy merge on random keys and
# the input-size series. "bwsizes": only the bandwidth probe, at the sizes of
# the size series (so each size has its own ceiling; small arrays fit in cache).
CONFIGS=(
    "unbound|0-23||||1-24,32,48|"
    "close|0-23|cores|close||1-24,32,48|extras"
    "spread|0-23|cores|spread||1-24,32,48|"
    "pcores|0-7|cores|close||1-8,16,24|"
    "ecores|8-23|cores|close||1-16,32|"
    "close-active|0-23|cores|close|active|1-24,32,48|extras"
    "bandwidth-sizes|0-23|cores|close|active|1-24|bwsizes"
)
SPOTIFY_SIZES=(1M 4M)
RANDOM_SIZES=(1M 4M 20M 50M)
SPOTIFY_N=20321904            # |A| + |B|

load=$(cut -d' ' -f1 /proc/loadavg)
gpu_apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l || true)
if [[ ${FORCE:-0} != 1 ]] && { awk "BEGIN { exit !($load > 2.0) }" || (( gpu_apps > 0 )); }; then
    echo "machine busy (load $load, $gpu_apps GPU compute processes); FORCE=1 to run anyway" >&2
    exit 1
fi

make -s build/omp build/seq build/bandwidth
mkdir -p "$OUT" data/synthetic
for f in "${SPOTIFY[@]}"; do [[ -f $f ]] || { echo "missing $f" >&2; exit 1; }; done
[[ -f ${RANDOM_AB[0]} ]] || .venv/bin/python scripts/gen_synthetic.py random $RANDOM_N \
    --seed 11 -o "${RANDOM_AB[0]}"
[[ -f ${RANDOM_AB[1]} ]] || .venv/bin/python scripts/gen_synthetic.py random $RANDOM_N \
    --seed 12 --start $RANDOM_N -o "${RANDOM_AB[1]}"

{
    echo "--- run started $(date -Iseconds)"
    echo "kernel: $(uname -r)"
    echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
    echo "P-cores: $(cat /sys/devices/cpu_core/cpus)  E-cores: $(cat /sys/devices/cpu_atom/cpus)"
    echo "platform_profile: $(cat /sys/firmware/acpi/platform_profile 2>/dev/null || echo ?)"
    echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo ?)"
    echo "epp: $(cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference 2>/dev/null || echo ?)"
    echo "on AC: $(cat /sys/class/power_supply/ADP*/online 2>/dev/null | head -1 || echo ?)"
    echo "memory: $(free -g | awk '/Mem:/ { print $2 " GiB" }')"
    echo "compiler: $(gcc --version | head -1)"
    echo "configurations: ${ONLY[*]:-all}"
    echo "load average at start: $(cat /proc/loadavg)"
} >> "$OUT/machine.txt"

log() { echo "[$(date +%T)] $*"; }
OMP_UNSET=(-u OMP_PLACES -u OMP_PROC_BIND -u OMP_WAIT_POLICY)

if [[ ! -f $OUT/seq.csv ]]; then
    log "sequential baselines (taskset -c $SEQ_CPU)"
    rm -f "$OUT/seq.csv.partial"
    seq_merge() {   # variant A B [--n N]
        env "${OMP_UNSET[@]}" taskset -c $SEQ_CPU build/seq merge "$@" --reps $REPS \
            --csv "$OUT/seq.csv.partial" > /dev/null
    }
    for v in branchless branchy; do
        seq_merge $v "${SPOTIFY[@]}"
        seq_merge $v "${RANDOM_AB[@]}"
    done
    for n in "${SPOTIFY_SIZES[@]}"; do seq_merge branchy "${SPOTIFY[@]}" --n "$n"; done
    for n in "${RANDOM_SIZES[@]}"; do seq_merge branchless "${RANDOM_AB[@]}" --n "$n"; done
    mv "$OUT/seq.csv.partial" "$OUT/seq.csv"
fi

for cfg in "${CONFIGS[@]}"; do
    IFS='|' read -r name cpus places bind wait threads extras <<< "$cfg"
    if (( ${#ONLY[@]} )) && [[ ! " ${ONLY[*]} " == *" $name "* ]]; then
        continue
    fi
    if [[ -f $OUT/$name.csv ]]; then
        log "$name: already done, skipping"
        continue
    fi
    csv="$OUT/$name.csv.partial"
    rm -f "$csv"
    run() {   # program args...
        env "${OMP_UNSET[@]}" ${places:+OMP_PLACES=$places} ${bind:+OMP_PROC_BIND=$bind} \
            ${wait:+OMP_WAIT_POLICY=$wait} taskset -c "$cpus" "$@" > /dev/null
    }
    omp_merge() {   # variant A B [--n N]
        run build/omp merge "$@" --threads "$threads" --reps $REPS --csv "$csv"
    }
    if [[ $extras == bwsizes ]]; then
        log "$name: bandwidth by size"
        for n in 1M 4M $SPOTIFY_N 50M; do
            run build/bandwidth --n "$n" --threads "$threads" --csv "$csv"
        done
        mv "$csv" "$OUT/$name.csv"
        continue
    fi
    log "$name: bandwidth"
    run build/bandwidth --threads "$threads" --csv "$csv"
    log "$name: merges"
    for v in branchy branchless; do omp_merge $v "${SPOTIFY[@]}"; done
    omp_merge branchless "${RANDOM_AB[@]}"
    if [[ $extras == extras ]]; then
        omp_merge branchy "${RANDOM_AB[@]}"
        log "$name: input sizes"
        for n in "${SPOTIFY_SIZES[@]}"; do omp_merge branchy "${SPOTIFY[@]}" --n "$n"; done
        for n in "${RANDOM_SIZES[@]}"; do omp_merge branchless "${RANDOM_AB[@]}" --n "$n"; done
    fi
    mv "$csv" "$OUT/$name.csv"
done

echo "load average at end: $(cat /proc/loadavg)" >> "$OUT/machine.txt"
log "done: $OUT"
