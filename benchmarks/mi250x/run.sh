#!/usr/bin/env bash
# Run within an existing, approved allocation. This script submits no jobs.
set -euo pipefail
if [[ $# != 2 && ${3:-} != scheduler && ${3:-} != density ]]; then
    echo "Usage: bash run.sh TREES NEW_RESULTS_DIRECTORY [scheduler|density [--widths 150] [--reverse]]" >&2
    exit 2
fi
kit=$(cd "$(dirname "$0")" && pwd)
trees=$(cd "$1" && pwd)
mkdir "$2"
out=$(cd "$2" && pwd)
cd "$out"
exec > >(tee run.log) 2>&1
export PYTHONDONTWRITEBYTECODE=1 HIPPYNN_WARN_LOW_DISTANCES=0
export HIPPYNN_USE_CUSTOM_KERNELS=auto HIPPYNN_USE_PREMIX_KERNELS=auto
export HIPPYNN_TRITON_AUTOTUNE=fast HIPPYNN_INTERACTION_SCHEDULE=auto
export HIPPYNN_USE_INDEXMUL_KERNELS=auto HIPPYNN_USE_ENV_KERNELS=auto HIPPYNN_USE_TENSOR_ENV_KERNELS=auto
export HIPPYNN_USE_POLYNOMIAL_KERNELS=auto
# Keep the A100 FP32 comparison at full precision in every Python process.
export NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
tree() {
    cd "$trees/$1"
    export PYTHONPATH="$PWD${initial_path:+:$initial_path}"
}
initial_path=${PYTHONPATH:-}
tree pr2
python "$kit/check_device.py" "$out/device.json"
if [[ $# -gt 2 ]]; then
    study=$3
    shift 3
    versions=(base3 kernel3)
    if [[ $study == density ]]; then
        for arg in "$@"; do
            if [[ $arg == --reverse ]]; then
                versions=(kernel3 base3)
            fi
        done
        set -- --density "$@"
    fi
    for version in "${versions[@]}"; do
        tree "$version"
        python "$kit/scheduler.py" cuda "$out/$study-$version.csv" "$@"
    done
    exit 0
fi
test_cases() {
    python -m pytest -p no:cacheprovider -o addopts= -q -rs "$@"
}
test_cases tests/test_premix_triton.py
test_cases tests/test_kernels_indexmul.py -k 'premix_kernels or compiled_premix'
python "$kit/wide_check.py" cuda
tree pr3
test_cases tests/test_excited_forces.py tests/test_multistate_nacr.py
tree pr4
test_cases tests/test_kernels_indexmul.py -k 'one_hot or boolean_input or force_training or compiled_interaction_sum'
tree pr2
python "$kit/orders.py" cuda "$out/wide.csv" --wide --atoms 384 --reps 21
tree both3
python "$kit/orders.py" cuda "$out/orders.csv" --atoms 384 --reps 21
python "$kit/first_layer.py" cuda "$out/first.csv"
for batch in 4 32; do
    for version in base3 kernel3 species3 both3; do
        tree "$version"
        python "$kit/models.py" cuda "$out/$version-$batch" --batch "$batch" --reps 11
    done
done
python "$kit/report.py" "$out"
