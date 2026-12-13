#!/usr/bin/env bash
# Run validate_mliap.py over the validation matrix, one JSON line per case in results-<device>-<time>.jsonl, then
# benchmark_mliap.py, one JSON line per case in bench-<device>-<time>.jsonl.
#
#   HIPPYNN=<checkout> DEVICE=cuda LAMMPS_MODES="plain kokkos" RANKS="1 4" MPIRUN="mpirun -np" ./run_matrix.sh
#
# DEVICE      model_device (cuda for CUDA and ROCm; cpu to check the kit itself)
# LAMMPS_MODES plain ML-IAP (CPU arrays) and/or kokkos (device-resident arrays when DEVICE=cuda)
# RANKS       rank counts; >1 needs mpi4py and an MPI LAMMPS, and leaves 2 of 4 ranks without local atoms
# PYTHON      interpreter command (default: python). On macOS, /bin/bash drops DYLD_* variables, so pass them
#             in it: PYTHON="env DYLD_FALLBACK_LIBRARY_PATH=<python lib dir> <python>"
#
# Pass 1 uses the PyTorch kernels everywhere. Pass 2 repeats the single-rank periodic cases once per available
# custom-kernel implementation. Pass 3 benchmarks plain and KOKKOS LAMMPS at about 120 and 6000 atoms with 0, 1
# and 3 per-atom outputs, with the PyTorch kernels and HIPPYNN's automatic choice (BENCH=0 skips it).
# Exits 1 if any validation case fails or crashes, or a benchmark crashes; their full output stays in
# results-<device>-<time>-logs/.
set -u
HIPPYNN=${HIPPYNN:?set HIPPYNN to the hippynn checkout}
DEVICE=${DEVICE:-cuda}
LAMMPS_MODES=${LAMMPS_MODES:-"plain kokkos"}
RANKS=${RANKS:-"1 4"}
PYTHON=${PYTHON:-python}
BENCH=${BENCH:-1}
MPIRUN=${MPIRUN:-"mpirun -np"}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT="results-${DEVICE}-$(date +%Y%m%d-%H%M%S).jsonl"
LOGS="${OUT%.jsonl}-logs"  # the full output of each case that fails or crashes
mkdir -p "$LOGS"
case_number=0

run() {  # run <ranks> <kernels> <args...>
    local n=$1 kernels=$2; shift 2
    case_number=$((case_number + 1))
    local log="$LOGS/case-$case_number.log" launcher=() code line
    [ "$n" -gt 1 ] && launcher=($MPIRUN "$n")
    echo "ranks=$n HIPPYNN_USE_CUSTOM_KERNELS=$kernels validate_mliap.py --device $DEVICE $*" > "$log"
    HIPPYNN_USE_CUSTOM_KERNELS=$kernels ${launcher[@]+"${launcher[@]}"} $PYTHON "$HERE/validate_mliap.py" \
        --hippynn "$HIPPYNN" --device "$DEVICE" "$@" >> "$log" 2>&1
    code=$?
    line=$(grep '^{' "$log" | tail -1)
    if [ -z "$line" ]; then
        echo "{\"status\": \"CRASH\", \"exit\": $code, \"log\": \"$log\", \"case\": \"ranks=$n kernels=$kernels $*\"}"
    elif [ "$code" -eq 0 ]; then
        echo "$line"
        rm -f "$log"
    else  # A case that printed PASS and then failed to exit cleanly is a crash.
        line=${line/\"status\": \"PASS\"/\"status\": \"CRASH\"}
        echo "${line%\}}, \"exit\": $code, \"log\": \"$log\"}"
    fi
}

{
for mode in $LAMMPS_MODES; do for n in $RANKS; do for layers in 1 2 3; do for structure in periodic open; do
    for units in none nm-hartree; do for init in direct saved; do
        run "$n" pytorch --lammps "$mode" --layers "$layers" --structure "$structure" --units "$units" --init "$init"
    done; done
done; done; done; done

kernels=$(HIPPYNN_USE_CUSTOM_KERNELS=pytorch PYTHONPATH="$HIPPYNN" $PYTHON -c \
    "import hippynn.custom_kernels as k; print(' '.join(i for i in k.CUSTOM_KERNELS_AVAILABLE if i != 'pytorch'))" \
    2>/dev/null)
for kernel in $kernels; do for mode in $LAMMPS_MODES; do for layers in 1 2 3; do
    run 1 "$kernel" --lammps "$mode" --layers "$layers" --structure periodic --units none --init direct
done; done; done

} | tee "$OUT"

echo "--- $OUT"
grep -o '"status": "[A-Z]*"' "$OUT" | sort | uniq -c
failed=0
grep -q -e '"status": "FAIL"' -e '"status": "CRASH"' "$OUT" && failed=1

if [ "$BENCH" = 1 ]; then
    BENCH_OUT="bench-${DEVICE}-$(date +%Y%m%d-%H%M%S).jsonl"
    for kernels in pytorch auto; do for mode in $LAMMPS_MODES; do for atoms in 120 6000; do for n in 0 1 3; do
        log="$LOGS/bench-$kernels-$mode-$atoms-$n.log"
        if HIPPYNN_USE_CUSTOM_KERNELS=$kernels $PYTHON "$HERE/benchmark_mliap.py" --hippynn "$HIPPYNN" \
                --device "$DEVICE" --lammps "$mode" --atoms "$atoms" --outputs "$n" > "$log" 2>&1; then
            grep '^{' "$log" | tail -1
            rm -f "$log"
        else
            echo "{\"status\": \"CRASH\", \"log\": \"$log\", \"case\": \"$kernels $mode $atoms atoms $n outputs\"}"
        fi
    done; done; done; done | tee "$BENCH_OUT"
    grep -q '"status": "CRASH"' "$BENCH_OUT" && failed=1
    echo "--- $BENCH_OUT"
fi

rmdir "$LOGS" 2>/dev/null  # only if no case failed
if [ "$failed" = 1 ]; then
    echo "Logs of the failed cases: $LOGS"
    exit 1
fi
