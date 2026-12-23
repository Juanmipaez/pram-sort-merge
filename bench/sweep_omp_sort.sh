#!/usr/bin/env bash
# How CREW SORT (OpenMP) scales on the 24 cores (8 P + 16 E) of the
# Core Ultra 9 275HX, on the flights, against the hand-written sequential
# QUICKSORT and MERGESORT (ROADMAP M7).
#
#   bench/sweep_omp_sort.sh [OUT_DIR [PART...]]   (default results/omp_sort, all parts)
#
# Parts, one CSV each:
#   seq          SEQUENTIAL QUICKSORT, MERGESORT and C's qsort on one P-core
#                (taskset -c 2): the flights at every size, and the random keys
#                (columns as results/cpu.csv)
#   unbound, close, spread, pcores, ecores, close-active
#                CREW SORT (branchy merge) on all 60.4 M flights for each thread
#                placement, the same placements as bench/sweep_omp_scaling.sh
#                (columns as results/cpu_sort.csv)
#   variants     close-active, the branchless merge on the flights and both
#                merges on 60.4 M random keys (as many as the flights)
#   sizes        close-active, the first 1 M, 4 M, 10 M and 25 M flights
# --n N takes the first N flights in file (year) order, as in
# bench/sweep_gpu_sort.sh. The memory-bandwidth ceilings for the write-up are
# in results/omp_scaling/ (bench/sweep_omp_scaling.sh).
#
# Resumable: a part whose CSV exists is skipped; each CSV is written as
# .partial and renamed when complete. Plots: .venv/bin/python bench/plot.py omp-sort
#
# Stall guard (CREW SORT parts): each thread count is its own build/omp run,
# preceded by a cool-down (package temperature <= COOL_C, at most COOL_MAX_S s),
# so 24 threads at 100 °C don't slow the runs that follow. A row is suspect
# when one repetition stalled (max > STALL_RATIO x min) or the whole run was
# slow (median > STALL_RATIO x the fastest of: the seq QUICKSORT median for the
# same data, the accepted medians at fewer threads), both only if the gap is
# over STALL_MIN_MS. A suspect row is rerun up to STALL_RETRIES times; the first
# clean attempt is kept, else the lowest median. Every suspect attempt is
# logged to OUT/stalls.log. (Multi-second ~13x stalls were seen on AC with an
# otherwise idle machine; cause unknown.)
#
# Takes about 50 minutes and ~1.5 GB of RAM. Refuses to start on a busy
# machine (load average or GPU in use), and refuses to start or go on on battery
# (see require_ac); FORCE=1 skips those checks.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT=${1:-results/omp_sort}
shift || true
ONLY=("$@")
REPS=5
SEQ_CPU=2                     # a P-core, as for every single-thread benchmark
FLIGHTS=data/flights/keys.u64
FLIGHTS_N=60435613
SIZES=(1M 4M 10M 25M)
RANDOM_KEYS=data/synthetic/random_a_100M.u64   # the same file as the other sweeps
ALL=1-24,32,48
STALL_RATIO=1.5
STALL_MIN_MS=20
STALL_RETRIES=3
COOL_C=60
COOL_MAX_S=30

# name | CPUs (taskset) | OMP_PLACES | OMP_PROC_BIND | OMP_WAIT_POLICY | thread counts
# Unset variables are left to libgomp's defaults.
PLACEMENTS=(
    "unbound|0-23||||$ALL"
    "close|0-23|cores|close||$ALL"
    "spread|0-23|cores|spread||$ALL"
    "pcores|0-7|cores|close||1-8,16,24"
    "ecores|8-23|cores|close||1-16,32"
    "close-active|0-23|cores|close|active|$ALL"
    "variants|0-23|cores|close|active|$ALL"
    "sizes|0-23|cores|close|active|$ALL"
)

load=$(cut -d' ' -f1 /proc/loadavg)
gpu_apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l || true)
if [[ ${FORCE:-0} != 1 ]] && { awk "BEGIN { exit !($load > 2.0) }" || (( gpu_apps > 0 )); }; then
    echo "machine busy (load $load, $gpu_apps GPU compute processes); FORCE=1 to run anyway" >&2
    exit 1
fi
on_ac() {
    [[ $(cat /sys/class/power_supply/ADP*/online 2>/dev/null | head -1 || true) != 0 ]]
}
# On battery the firmware cuts multi-core power: CREW SORT with 24 threads ran
# ~1.5x slower while single-core times barely moved. So the charger is checked
# before and after every timed program, not only at the start; if it is out,
# the part being written is dropped (its .partial removed) and the sweep stops.
require_ac() {   # [partial CSV to drop]
    [[ ${FORCE:-0} == 1 ]] && return 0
    on_ac && return 0
    [[ -n ${1:-} ]] && rm -f "$1"
    echo "[$(date +%T)] on battery; ${1:+dropped $1; }plug in the charger and rerun" \
        "(finished parts are kept), or FORCE=1 to run anyway" >&2
    exit 1
}
require_ac

make -s build/omp build/seq
mkdir -p "$OUT"
[[ -f $FLIGHTS ]] || { echo "missing $FLIGHTS (scripts/prepare_flights.py)" >&2; exit 1; }
if [[ ! -f $RANDOM_KEYS ]]; then
    mkdir -p data/synthetic
    .venv/bin/python scripts/gen_synthetic.py random 100000000 --seed 11 -o "$RANDOM_KEYS"
fi

{
    echo "--- run started $(date -Iseconds)"
    echo "kernel: $(uname -r)"
    echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
    echo "P-cores: $(cat /sys/devices/cpu_core/cpus)  E-cores: $(cat /sys/devices/cpu_atom/cpus)"
    echo "seq baselines on CPU $SEQ_CPU"
    echo "platform_profile: $(cat /sys/firmware/acpi/platform_profile 2>/dev/null || echo ?)"
    echo "governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo ?)"
    echo "epp: $(cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference 2>/dev/null || echo ?)"
    echo "on AC: $(cat /sys/class/power_supply/ADP*/online 2>/dev/null | head -1 || echo ?)"
    echo "memory: $(free -g | awk '/Mem:/ { print $2 " GiB" }')"
    echo "compiler: $(gcc --version | head -1)"
    echo "parts: ${ONLY[*]:-all}"
    echo "load average at start: $(cat /proc/loadavg)"
} >> "$OUT/machine.txt"

log() { echo "[$(date +%T)] $*"; }
OMP_UNSET=(-u OMP_PLACES -u OMP_PROC_BIND -u OMP_WAIT_POLICY)

CORETEMP=$(grep -l '^coretemp$' /sys/class/hwmon/hwmon*/name 2>/dev/null | head -1 || true)
CORETEMP=${CORETEMP%/name}
pkg_temp() {   # package temperature in °C, or 0 if unknown
    if [[ -n $CORETEMP ]]; then echo $(( $(cat "$CORETEMP/temp1_input") / 1000 )); else echo 0; fi
}
cool_down() {
    local i=0
    while (( i++ < COOL_MAX_S )) && (( $(pkg_temp) > COOL_C )); do sleep 1; done
}
expand_list() {   # "1-3,8" -> "1 2 3 8"
    local part
    for part in ${1//,/ }; do
        if [[ $part == *-* ]]; then seq "${part%-*}" "${part#*-}"; else echo "$part"; fi
    done
}
size_to_n() {   # 1M -> 1000000 (as build/omp's --n)
    case $1 in *M) echo $(( ${1%M} * 1000000 )) ;; *k) echo $(( ${1%k} * 1000 )) ;; *) echo "$1" ;; esac
}
seq_median() {   # FILE n: SEQUENTIAL QUICKSORT median from seq.csv, or empty
    [[ -f $OUT/seq.csv ]] || return 0
    awk -F, -v f="$1" -v n="$2" '$3 == "quicksort" && $4 == f && $5 == n { print $8; exit }' "$OUT/seq.csv"
}
suspect() {   # CSV row, reference median (may be empty): prints the reason, or nothing
    awk -F, -v row="$1" -v ref="$2" -v k="$STALL_RATIO" -v gap="$STALL_MIN_MS" 'BEGIN {
        split(row, c); med = c[10]; lo = c[11]; hi = c[12]
        if (hi > k * lo && hi - lo > gap)
            printf "stalled repetition: max %.1f vs min %.1f ms", hi, lo
        else if (ref != "" && med > k * ref && med - ref > gap)
            printf "slow run: median %.1f vs reference %.1f ms", med, ref
    }'
}

wanted() {   # part
    (( ! ${#ONLY[@]} )) || [[ " ${ONLY[*]} " == *" $1 "* ]]
}

if wanted seq && [[ ! -f $OUT/seq.csv ]]; then
    log "seq (taskset -c $SEQ_CPU)"
    csv="$OUT/seq.csv.partial"
    rm -f "$csv"
    seq_sort() {   # variant FILE [--n N]
        require_ac "$csv"
        env "${OMP_UNSET[@]}" taskset -c $SEQ_CPU build/seq sort "$@" --reps $REPS \
            --csv "$csv" > /dev/null
        require_ac "$csv"
    }
    for v in quicksort mergesort qsort; do
        for n in "${SIZES[@]}"; do seq_sort $v "$FLIGHTS" --n "$n"; done
        seq_sort $v "$FLIGHTS"
        seq_sort $v "$RANDOM_KEYS" --n $FLIGHTS_N
    done
    mv "$csv" "$OUT/seq.csv"
elif wanted seq; then
    log "seq: already done, skipping"
fi

for cfg in "${PLACEMENTS[@]}"; do
    IFS='|' read -r name cpus places bind wait threads <<< "$cfg"
    wanted "$name" || continue
    if [[ -f $OUT/$name.csv ]]; then
        log "$name: already done, skipping"
        continue
    fi
    log "$name"
    csv="$OUT/$name.csv.partial"
    tmp="$OUT/$name.csv.attempt"
    rm -f "$csv" "$tmp"
    omp_run() {   # p out.csv variant FILE [--n N]
        local p=$1 out=$2
        shift 2
        cool_down
        require_ac "$csv"
        env "${OMP_UNSET[@]}" ${places:+OMP_PLACES=$places} ${bind:+OMP_PROC_BIND=$bind} \
            ${wait:+OMP_WAIT_POLICY=$wait} taskset -c "$cpus" \
            build/omp sort "$@" --threads "$p" --reps $REPS --csv "$out" > /dev/null
        require_ac "$csv"
    }
    omp_sort() {   # variant FILE [--n N]: every thread count, guarded
        local file=$2 n=$FLIGHTS_N p try best ref reason row
        [[ ${3:-} == --n ]] && n=$(size_to_n "$4")
        ref=$(seq_median "$file" "$n")
        for p in $(expand_list "$threads"); do
            best=
            for (( try = 0; try <= STALL_RETRIES; try++ )); do
                rm -f "$tmp"
                omp_run "$p" "$tmp" "$@"
                row=$(tail -n 1 "$tmp")
                reason=$(suspect "$row" "$ref")
                if [[ -z $best ]] || awk -F, -v a="$row" -v b="$best" \
                        'BEGIN { split(a, x); split(b, y); exit !(x[10] < y[10]) }'; then
                    best=$row
                fi
                [[ -z $reason ]] && { best=$row; break; }
                echo "$(date -Iseconds) $name $1 $(basename "$file") n=$n p=$p" \
                    "attempt $((try + 1)): $reason" >> "$OUT/stalls.log"
                log "  $name $1 n=$n p=$p suspect ($reason)," \
                    "$( (( try < STALL_RETRIES )) && echo rerunning || echo keeping the lowest median)"
            done
            [[ -f $csv ]] || head -n 1 "$tmp" > "$csv"
            echo "$best" >> "$csv"
            ref=$(awk -F, -v r="$ref" -v b="$best" 'BEGIN { split(b, y); print (r == "" || y[10] < r) ? y[10] : r }')
        done
    }
    case $name in
    variants)
        omp_sort branchless "$FLIGHTS"
        for v in branchy branchless; do omp_sort $v "$RANDOM_KEYS" --n $FLIGHTS_N; done ;;
    sizes)
        for n in "${SIZES[@]}"; do omp_sort branchy "$FLIGHTS" --n "$n"; done ;;
    *)
        omp_sort branchy "$FLIGHTS" ;;
    esac
    rm -f "$tmp"
    mv "$csv" "$OUT/$name.csv"
done

echo "load average at end: $(cat /proc/loadavg)" >> "$OUT/machine.txt"
log "done: $OUT"
