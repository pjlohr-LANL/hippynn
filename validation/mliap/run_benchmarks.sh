#!/usr/bin/env bash
# Run benchmark_mliap.py over the comparison matrix, one JSON line per case in bench-<device>-<time>.jsonl, then
# summarize it with compare_benchmarks.py.
#
#   UPSTREAM=<lanl/hippynn development checkout> MODIFIED=<this checkout> DEVICE=cuda ./run_benchmarks.sh
#
# Variants, run one after another for each setting so that drift in the machine affects them alike:
#   upstream  0 outputs   (omitted when UPSTREAM is unset)
#   modified  0, 1 and 3 per-atom outputs
# DEVICE        model_device (cuda for CUDA and ROCm; cpu to check the scripts)
# LAMMPS_MODES  plain and/or kokkos (default: both)
# ATOMS         system sizes (default: 120 6000 48000)
# KERNELS       HIPPYNN_USE_CUSTOM_KERNELS values (default: pytorch auto); each value is the same for every variant
# WARMUP, STEPS, REPEATS  benchmark_mliap.py's --warmup, --steps and --repeats (default: 20, 100, 5)
# PYTHON        interpreter command (default: python); see run_matrix.sh for macOS
# Exits 1 if a case crashes or compare_benchmarks.py finds variants that computed different things.
set -u
MODIFIED=${MODIFIED:?set MODIFIED to this hippynn checkout}
UPSTREAM=${UPSTREAM:-}
DEVICE=${DEVICE:-cuda}
LAMMPS_MODES=${LAMMPS_MODES:-"plain kokkos"}
ATOMS=${ATOMS:-"120 6000 48000"}
KERNELS=${KERNELS:-"pytorch auto"}
WARMUP=${WARMUP:-20}
STEPS=${STEPS:-100}
REPEATS=${REPEATS:-5}
PYTHON=${PYTHON:-python}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT="bench-${DEVICE}-$(date +%Y%m%d-%H%M%S).jsonl"
LOGS="${OUT%.jsonl}-logs"  # the full output of each case that crashes
mkdir -p "$LOGS"

variants=("modified $MODIFIED 0" "modified $MODIFIED 1" "modified $MODIFIED 3")
[ -n "$UPSTREAM" ] && variants=("upstream $UPSTREAM 0" "${variants[@]}")

for kernels in $KERNELS; do for mode in $LAMMPS_MODES; do for atoms in $ATOMS; do
    for variant in "${variants[@]}"; do
        read -r label checkout n <<< "$variant"
        log="$LOGS/$label-$n-$kernels-$mode-$atoms.log"
        if HIPPYNN_USE_CUSTOM_KERNELS=$kernels $PYTHON "$HERE/benchmark_mliap.py" --hippynn "$checkout" \
                --label "$label" --device "$DEVICE" --lammps "$mode" --atoms "$atoms" --outputs "$n" \
                --warmup "$WARMUP" --steps "$STEPS" --repeats "$REPEATS" > "$log" 2>&1 \
                && grep -q '^{' "$log"; then
            grep '^{' "$log" | tail -1 | sed "s/^{/{\"kernels_requested\": \"$kernels\", /"
            rm -f "$log"
        else
            echo "{\"status\": \"CRASH\", \"log\": \"$log\", \"case\": \"$label $n outputs, $kernels $mode $atoms atoms\"}"
        fi
    done
done; done; done | tee "$OUT"

echo "--- $OUT"
failed=0
grep -q '"status": "CRASH"' "$OUT" && failed=1
$PYTHON "$HERE/compare_benchmarks.py" "$OUT" || failed=1
rmdir "$LOGS" 2>/dev/null  # only if no case crashed
[ -d "$LOGS" ] && echo "Logs of the crashed cases: $LOGS"
exit $failed
