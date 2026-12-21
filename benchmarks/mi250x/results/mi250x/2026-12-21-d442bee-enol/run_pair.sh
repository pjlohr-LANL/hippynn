#!/bin/bash
set -eo pipefail
umask 077
source ./paths.sh
export PYTHONPATH="$PWD/training:$PWD/pyseqm:$PWD/deps"
export HIPPYNN_USE_CUSTOM_KERNELS=False HIPPYNN_USE_ENV_KERNELS=pytorch_raw
test "$(git -C pyseqm rev-parse HEAD)" = e273f6d6f72bb2ced3f0e1a8491b39d09f4d2b5c
test "$(git -C hippynn-bench rev-parse HEAD)" = d442bee1d005bb31845597d37d8140d781ced0c0
date -u
python - <<'PY'
import torch,hippynn,sys,seqm,psutil,matplotlib
from pathlib import Path
assert torch.cuda.device_count()==1 and torch.version.hip
prop=torch.cuda.get_device_properties(0)
assert 'MI250X' in prop.name and 'gfx90a' in prop.gcnArchName
assert Path(hippynn.__file__).resolve().is_relative_to(Path.cwd()/'training')
assert Path(seqm.__file__).resolve().is_relative_to(Path.cwd()/'pyseqm')
print(prop.name,torch.__version__,torch.version.hip,sys.version,psutil.__version__,matplotlib.__version__)
PY
if [[ ! -f "$GENA/genA_source.json" ]]; then
    test ! -e "$MODEL_A/best_model.pt"
    python "$EX/01_make_split.py" --seed 42
    python "$EX/02_train_model_A.py" --seed 42 --device cuda
fi
python verify_pair.py
if [[ ! -e "$MODEL_B/best_model.pt" ]]; then
    python "$EX/03_train_model_B.py" --seed 42 --head both
fi
python verify_pair.py both
sha256sum "$MODEL_A"/{experiment_structure,best_model}.pt "$MODEL_B"/{experiment_structure,best_model}.pt > before.sha256
export PYTHONPATH="$PWD/pyseqm:$PWD/deps"
run_trial() {
    date -u
    BENCHMARK_GPU=mi250x python hippynn-bench/benchmarks/mi250x/validate_pr3.py --device cuda \
     --model-a "$MODEL_A" --model-b "$MODEL_B" --coords "$ICS/enol1ps_R0.npy" \
     --velocities "$ICS/enol1ps_V0.npy" --species "$ICS/enol1ps_Z.npy" \
     --count "$1" --steps "$2" --seed 422 --output "$3"
    sha256sum --quiet -c before.sha256
}
run_trial 3 8 pr3-validation.json
run_trial 16 50 pr3-validation-16x50.json
date -u
