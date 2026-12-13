#!/usr/bin/env bash
# Run validate_mliap.py over the validation matrix; one JSON line per case, collected in results-<device>-<time>.jsonl.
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
# custom-kernel implementation. Pass 3 counts synchronizations and times steps at two sizes (GPU only).
set -u
HIPPYNN=${HIPPYNN:?set HIPPYNN to the hippynn checkout}
DEVICE=${DEVICE:-cuda}
LAMMPS_MODES=${LAMMPS_MODES:-"plain kokkos"}
RANKS=${RANKS:-"1 4"}
PYTHON=${PYTHON:-python}
MPIRUN=${MPIRUN:-"mpirun -np"}
HERE=$(cd "$(dirname "$0")" && pwd)
OUT="results-${DEVICE}-$(date +%Y%m%d-%H%M%S).jsonl"

run() {  # run <ranks> <kernels> <args...>
    local n=$1 kernels=$2; shift 2
    local launcher=()
    [ "$n" -gt 1 ] && launcher=($MPIRUN "$n")
    HIPPYNN_USE_CUSTOM_KERNELS=$kernels ${launcher[@]+"${launcher[@]}"} $PYTHON "$HERE/validate_mliap.py" \
        --hippynn "$HIPPYNN" --device "$DEVICE" "$@" 2>/dev/null | grep '^{' \
        || echo "{\"status\": \"CRASH\", \"case\": \"ranks=$n kernels=$kernels $*\"}"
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

if [ "$DEVICE" = cuda ]; then
    for mode in $LAMMPS_MODES; do for atoms in 120 6000; do
        run 1 pytorch --lammps "$mode" --layers 2 --structure periodic --atoms "$atoms" --repeats 20 --sync-count
    done; done
fi
} | tee "$OUT"

echo "--- $OUT"
grep -o '"status": "[A-Z]*"' "$OUT" | sort | uniq -c
