#!/bin/bash
#SBATCH --job-name=cpp9-namd
#SBATCH --partition=gpu
#SBATCH --account=s17_cint_g
#SBATCH --constraint=gpu80
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=16:00:00
#SBATCH --chdir=/users/pjlohr/projects/cpp/training/cpp9-v4-namd
#SBATCH --output=slurm-%j.log
set -euo pipefail
REPO=${REPO:-/users/pjlohr/github/hippynn}
PY=${PY:-/users/pjlohr/.venvs/cpp9-namd/bin/python}
RUN=${RUN:-/users/pjlohr/projects/cpp/training/cpp9-v4-namd}
MODE=${MODE:-smoke}
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 MPLBACKEND=Agg
cd "$REPO"
"$PY" -c 'import sys,torch,triton,hippynn,pandas,ase; assert sys.version_info >= (3,14); assert torch.cuda.is_available(); print(torch.__version__,torch.cuda.get_device_name(),hippynn.__file__)'
WORKFLOW=examples/ml_namd/examples/cpp9/workflow.py
if [[ "$MODE" == smoke ]]; then
    SOURCE_RUN=$RUN
    RUN="$RUN-smoke"
    if [[ ! -f "$RUN/dataset.json" ]]; then
        "$PY" "$WORKFLOW" subset --data "$SOURCE_RUN" --run "$RUN"
    fi
    EPOCHS=2
elif [[ "$MODE" == production ]]; then
    [[ -f "$RUN-smoke/evaluation.json" ]] || { echo 'Complete the smoke run first'; exit 1; }
    EPOCHS=300
else
    echo 'MODE must be smoke or production'; exit 1
fi
HIPPYNN_USE_CUSTOM_KERNELS=False HIPPYNN_USE_ENV_KERNELS=pytorch_raw "$PY" -m unittest discover -s examples/ml_namd/examples/cpp9 -v > "$RUN/workflow-tests.log" 2>&1
export HIPPYNN_USE_CUSTOM_KERNELS=triton
"$PY" -m pytest -q tests/test_kernels_tensor_envsum.py tests/test_kernels_polynomials.py \
    tests/test_kernels_envsum.py tests/test_kernels_indexmul.py tests/test_premix_triton.py \
    tests/test_bond_contraction.py tests/test_excited_forces.py tests/test_multistate_nacr.py \
    tests/test_ml_namd_head.py tests/test_ml_namd_tensor.py -m "not slow" > "$RUN/kernel-tests.log" 2>&1
"$PY" -m pytest -q tests/test_kernels_envsum.py -m slow -k "triton and True" >> "$RUN/kernel-tests.log" 2>&1
"$PY" -c 'import importlib.metadata as m,sys,json,torch; print(json.dumps(dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,packages={d.metadata["Name"]:d.version for d in m.distributions()}),indent=2))' > "$RUN/environment.json"
git rev-parse HEAD > "$RUN/source-commit.txt"
for STAGE in A B; do
    if [[ "$STAGE" == B && ! -f "$RUN/genA_pool/genA_source.json" ]]; then
        "$PY" "$WORKFLOW" gena --run "$RUN"
    fi
    if [[ ! -f "$RUN/profile_$STAGE.json" ]]; then
        "$PY" "$WORKFLOW" profile --run "$RUN" --stage "$STAGE"
    fi
    if [[ ! -f "$RUN/$STAGE/model/training_summary.json" ]]; then
        EXTRA=()
        if [[ -f "$RUN/$STAGE/model/best_checkpoint.pt" ]]; then EXTRA+=(--resume); fi
        "$PY" "$WORKFLOW" train --run "$RUN" --stage "$STAGE" --epochs "$EPOCHS" "${EXTRA[@]}"
    fi
done
"$PY" "$WORKFLOW" evaluate --run "$RUN" --batch 1
