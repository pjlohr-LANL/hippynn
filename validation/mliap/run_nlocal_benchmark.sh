#!/usr/bin/env bash
# Isolate PR 3 (the ML-IAP local atom count kept on the CPU): benchmark PR 2's tip (baseline) against PR 3's tip
# (optimized), with 0, 1 and 3 per-atom outputs, then compare them with compare_nlocal.py.
#
#   BASELINE=<checkout of de0e935> OPTIMIZED=<checkout of 08c2753> DEVICE=cuda ./run_nlocal_benchmark.sh
#
# Both checkouts must be clean and at the expected commits (BASELINE_COMMIT, OPTIMIZED_COMMIT), so the only difference
# between the variants is PR 3. Everything else is the same for both: interpreter, LAMMPS, model, structure, kernels,
# commands and steps.
#
# Each round runs every setting once with each variant, one process per case, the two variants of a setting back to
# back. The order alternates between rounds (baseline first in odd rounds, optimized first in even ones), so drift in
# the machine affects both alike. The spread across rounds is the run-to-run variability.
#
# DEVICE        model_device (cuda for CUDA and ROCm; cpu or mps to check the scripts)
# LAMMPS_MODES  plain and/or kokkos (default: both)
# ATOMS         system sizes (default: 120 6000 48000)
# OUTPUTS       per-atom outputs (default: 0 1 3)
# KERNELS       HIPPYNN_USE_CUSTOM_KERNELS values (default: pytorch auto)
# ROUNDS        independent repetitions of the whole matrix (default: 5)
# WARMUP, STEPS, REPEATS  benchmark_mliap.py's --warmup, --steps and --repeats (default: 20, 100, 5)
# PYTHON        interpreter command (default: python); see run_matrix.sh for macOS
# Exits 1 if a case crashes or compare_nlocal.py finds a problem.
set -u
BASELINE=${BASELINE:?set BASELINE to a checkout of PR 2, de0e935}
OPTIMIZED=${OPTIMIZED:?set OPTIMIZED to a checkout of PR 3, 08c2753}
BASELINE_COMMIT=${BASELINE_COMMIT:-de0e935}
OPTIMIZED_COMMIT=${OPTIMIZED_COMMIT:-08c2753}
DEVICE=${DEVICE:-cuda}
LAMMPS_MODES=${LAMMPS_MODES:-"plain kokkos"}
ATOMS=${ATOMS:-"120 6000 48000"}
OUTPUTS=${OUTPUTS:-"0 1 3"}
KERNELS=${KERNELS:-"pytorch auto"}
ROUNDS=${ROUNDS:-5}
WARMUP=${WARMUP:-20}
STEPS=${STEPS:-100}
REPEATS=${REPEATS:-5}
PYTHON=${PYTHON:-python}
HERE=$(cd "$(dirname "$0")" && pwd)

for pair in "$BASELINE $BASELINE_COMMIT" "$OPTIMIZED $OPTIMIZED_COMMIT"; do
    read -r checkout commit <<< "$pair"
    head=$(git -C "$checkout" rev-parse HEAD) || exit 1
    case $head in "$commit"*) ;; *) echo "$checkout is at $head, not $commit." >&2; exit 1 ;; esac
    if [ -n "$(git -C "$checkout" status --porcelain --untracked-files=no)" ]; then
        echo "$checkout has uncommitted changes." >&2
        exit 1
    fi
done

OUT="nlocal-${DEVICE}-$(date +%Y%m%d-%H%M%S).jsonl"
CHECKS="${OUT%.jsonl}-checks"  # one .npz per case: one evaluation's energy, forces and per-atom outputs
LOGS="${OUT%.jsonl}-logs"      # the full output of each case that crashes
mkdir -p "$CHECKS" "$LOGS"

for round in $(seq 1 "$ROUNDS"); do
    if [ $((round % 2)) -eq 1 ]; then order="baseline optimized"; else order="optimized baseline"; fi
    for kernels in $KERNELS; do for mode in $LAMMPS_MODES; do for atoms in $ATOMS; do for n in $OUTPUTS; do
        for label in $order; do
            if [ "$label" = baseline ]; then checkout=$BASELINE; else checkout=$OPTIMIZED; fi
            name="$label-$n-$kernels-$mode-$atoms-r$round"
            log="$LOGS/$name.log"
            if HIPPYNN_USE_CUSTOM_KERNELS=$kernels $PYTHON "$HERE/benchmark_mliap.py" --hippynn "$checkout" \
                    --label "$label" --device "$DEVICE" --lammps "$mode" --atoms "$atoms" --outputs "$n" \
                    --warmup "$WARMUP" --steps "$STEPS" --repeats "$REPEATS" --check-file "$CHECKS/$name.npz" \
                    > "$log" 2>&1 && grep -q '^{' "$log"; then
                grep '^{' "$log" | tail -1 | sed "s/^{/{\"kernels_requested\": \"$kernels\", \"round\": $round, /"
                rm -f "$log"
            else
                echo "{\"status\": \"CRASH\", \"log\": \"$log\", \"case\": \"$name\"}"
            fi
        done
    done; done; done; done
done | tee "$OUT"

echo "--- $OUT"
failed=0
grep -q '"status": "CRASH"' "$OUT" && failed=1
$PYTHON "$HERE/compare_nlocal.py" "$OUT" --csv "${OUT%.jsonl}.csv" || failed=1
rmdir "$LOGS" 2>/dev/null  # only if no case crashed
[ -d "$LOGS" ] && echo "Logs of the crashed cases: $LOGS"
exit $failed
