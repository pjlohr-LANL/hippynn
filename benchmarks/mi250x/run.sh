#!/usr/bin/env bash
# Run within an existing, approved allocation. This script submits no jobs.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: bash run.sh TREES NEW_RESULTS_DIRECTORY" >&2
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
tree() {
    cd "$trees/$1"
    export PYTHONPATH="$PWD${initial_path:+:$initial_path}"
}
initial_path=${PYTHONPATH:-}
tree pr2
python - <<'PY'
import torch, triton, hippynn
from pathlib import Path
from hippynn import custom_kernels as ck
from hippynn.custom_kernels.registry import PremixKernels
assert Path(hippynn.__file__).resolve().is_relative_to(Path.cwd())
assert torch.version.hip and torch.cuda.is_available(), "ROCm device required"
print("PyTorch", torch.__version__, "ROCm", torch.version.hip, "Triton", triton.__version__)
print("Device", torch.cuda.get_device_name(), torch.cuda.get_device_properties(0))
assert "gfx90a" in torch.cuda.get_device_properties(0).gcnArchName, "Expected a gfx90a GPU"
assert ck.set_custom_kernels("auto") == "triton"
assert {"triton", "triton_tiled"} <= set(PremixKernels.get_available_implementations())
assert ck.mixmsg is PremixKernels.get_implementation("triton").mixmsg
PY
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
