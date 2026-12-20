# CPP9 V4: multistate energies/forces and scaled couplings

This workflow combines the [ML-NAMD example](https://github.com/lanl/hippynn/pull/214)
with the [excited-state optimizations](../../docs/excited_state_performance.md)
and [grouped Triton kernels](https://github.com/pjlohr-LANL/hippynn/pull/2).
The earlier AcAc benchmarks use 15 atoms. Profile the 90-atom models below to measure CPP9 performance.

Model A learns S0–S3 energies and forces. Frozen A predictions supply GAP/GDV inputs
to Model B's v3 hybrid head for pairs 12, 13, and 23. B learns reference scaled
couplings `(E_j-E_i)*NACR_ij`, in eV/angstrom. Energy offsets are inferred and checked
against `absolute_state_energies`; already shifted `E0`–`E3` labels are not shifted again.
C54H36 atom order is preserved throughout. This milestone trains/evaluates models;
it does not run dynamics or establish production dynamics accuracy.

## Start an A100 benchmark on Chicoma

Use a separate checkout and environment so an existing training checkout can
keep running. The default job on this branch benchmarks **Model A only**.
It reads the prepared CPP9 pool, measures disposable optimizer steps and
evaluation, then exits without launching training or updating checkpoints.
Both models keep 145 features, 20 sensitivities and 90 atoms.

```bash
git clone --branch feature/excited-state-kernels --single-branch \
  https://github.com/pjlohr-LANL/hippynn.git "$HOME/hippynn-cpp9-kernels"
cd "$HOME/hippynn-cpp9-kernels"
export REPO="$PWD" VENV="$HOME/.venvs/cpp9-kernels"
export PY="$VENV/bin/python"
export RUN="$HOME/projects/cpp/training/cpp9-v4-namd"
CPP9=examples/ml_namd/examples/cpp9
bash "$CPP9/setup_env.sh"

# Model A needs $RUN/pool. If absent, follow the preparation instructions below.
MODE=benchmark STAGE=A sbatch "$CPP9/run.sbatch"

# Model B needs $RUN/genA_pool from a completed frozen Model A calculation.
MODE=benchmark STAGE=B sbatch "$CPP9/run.sbatch"
```

Submit either stage independently. Model B reads the prepared gaps and force
differences from `genA_pool`. If only raw labels are available, start with
Model A. The smoke workflow below creates its own frozen inputs after fitting A.
To benchmark those inputs, point `RUN` at the smoke directory.

The benchmark defaults to batches 1, 16 and 64. To change them, use for example
`BATCHES="1 8 16 32 64" STAGE=A sbatch "$CPP9/run.sbatch"`.
Only sizes that fit the input pool are measured. Each job creates a fresh
directory under `$RUN-benchmarks` or the specified `BENCH_DIR`. Its path appears
in `slurm-<jobid>.log` in the submission directory. Inside, look for

* `profile_A.csv` or `profile_B.csv` for train and evaluation throughput,
  allocated and reserved GiB, memory failures and numerical checks
* `profile_A.json` or `profile_B.json` for the selected configuration, device,
  software versions, selected kernel families and source commit
* `profile_*_cases.json`, per-case logs and first-step tensor snapshots for diagnosis

Compare training throughput and memory headroom separately. The combined score
weights one train and one evaluation pass equally. Actual epoch time depends on
the validation fraction. Rerun the profile on the intended device. A faster
kernel on an MI250X may have different performance on an A100.

## Environment

The setup script uses `uv`, Python >=3.14 and torch >=2.15. It installs this
checkout in editable mode. Give it a dedicated virtual environment to keep the
existing AcAc and ALF installations intact.

```bash
bash examples/ml_namd/examples/cpp9/setup_env.sh
```

Defaults use Chicoma's Python 3.14 and `$HOME/.venvs/cpp9-kernels`. Override
`PYTHON314` and `VENV` when needed. Package index access is required. A created venv
without a successful install is not ready for training. The script records installed
versions. On GPU nodes the job preflight additionally requires usable CUDA.

## Prepare accepted labels (CPU)

```bash
"$PY" examples/ml_namd/examples/cpp9/workflow.py prepare \
  --data "$HOME/projects/cpp/datasets/cpp9-production-v4-topk" \
  --run "$RUN"
```

This can use the site's NumPy/h5py interpreter without the training environment.
The converter checks every virtual backing dependency before reading; preserve the
source's hidden `.alf-label-parts`. It writes standalone arrays, source shard hashes,
frame IDs, energy/species metadata, and seed-42 split masks outside Git.
It rejects missing sources, nonfinite labels, inconsistent offsets, IDs, species, or
pair order. Rerunning requires a fresh output pool rather than overwriting one.

The approximately 80/10/10 split stratifies duplicate groups by reference S1–S2 gap.
Translation-equivalent coordinates rounded to 1e-6 angstrom stay together. Both models
reuse these masks. This is an in-distribution split, not an independent trajectory or
global configurational-coverage benchmark; related acquired structures can remain
correlated. There is no additional label filtering or mixing with other campaigns.

## GPU qualification, smoke, and production

To fit models, use a fresh prepared run directory and explicitly select
`smoke` or `production`. These modes profile their own inputs and write
checkpoints. The separate benchmark directories above are never used for restart.

```bash
MODE=smoke sbatch examples/ml_namd/examples/cpp9/run.sbatch
# Only after the smoke job writes evaluation.json
MODE=production sbatch examples/ml_namd/examples/cpp9/run.sbatch
```

The job requests one 80 GB GPU on `gpu80` with account `s17_cint_g`, eight CPU threads and 16 hours.
Submit from the repository root or export `REPO`. Set `PY` and an absolute `RUN`
when using other locations. The smoke run uses a separate `$RUN-smoke` directory with up to 1000 rows,
preserves production split assignments, and runs two epochs per model. Production
uses the full prepared pool, at most 300 epochs, patience 50, HIP-HOP145, and the PR's
baseline learning rate, cutoffs, regularization, and phase-insensitive coupling loss.

### How the profiler chooses kernels

In smoke and production mode, after the workflow and kernel tests, each model runs in fresh processes at
batch sizes 1, 2, 4, 8, 16, 32 and 64 up to the pool size. The reference uses
raw PyTorch with postmix. The profiler also tries PyTorch with premix.
The Triton candidates cover postmix and three versions of premix.

| Premix setting | How the 20 × 145 interaction computes `mixmsg` |
| --- | --- |
| `pytorch` | Uses the active Triton `indexmul` through the PyTorch wrapper. |
| `triton` | Falls back to `indexmul` because 32 × 256 padded entries exceed the limit of 4,096. |
| `triton_tiled` | Computes 128 and 17 feature columns separately and joins the results. |

The last two settings also enable grouped `angsum` where supported. A final
pair of candidates tests both `triton` and `triton_tiled` with the per-layer `heuristic` schedule, so the
one-hot input layer can use postmix while the second layer uses premix.
Tiling leaves the global HIPPYNN defaults unchanged.

The profiler measures optimizer steps and evaluation separately with TF32
disabled. It checks model outputs and parameter gradients against PyTorch
with FP32 absolute and relative tolerances of 1e-4. This comparison uses
first-step training predictions and gradients. Evaluation checks finiteness.
If PyTorch postmix runs out of memory, the reference processes smaller groups,
computes one loss on the full batch and recomputes each group's graph to
accumulate gradients. `reference_chunk` gives the group size. Split references
are excluded from timing selection. Without a matching full-batch reference,
the candidate is marked `no_reference` and cannot win. The profiler minimizes the
sum of training and evaluation time per geometry subject to 20% reserved
memory headroom in both modes. Training reuses the winning batch size,
interaction order and premix implementation. Reprofile before training if
the commit, GPU model, device memory, PyTorch, CUDA, ROCm or Triton version
changes. Use the individual `profile` command below in the affected run directory.

Frozen Model A generates the inputs for Model B using the PyTorch schedule
and batch with the fastest qualified evaluation time per geometry.
For standard negative energy gradients, it computes only the S1–S3
first derivatives and releases the graph. Other force definitions use the
saved nodes. Final evaluation still reports forces for all four states.

Each profile has logs and JSON memory/timing measurements. Non-OOM errors stop the
workflow for inspection. Model B training and final evaluation verify that the
frozen Model A hash matches genA provenance. No optimizer updates from profiling
are reused by training, and no model selection uses test errors.

Resubmit the same command after an allocation expires. Completed stages are skipped;
incomplete training resumes from its best saved checkpoint, including optimizer state
(best-checkpoint restart, not exact last-step continuation). A partially written genA
directory must be inspected and moved aside before regenerating, to avoid silently
reusing mixed inputs. Profile restarts repeat an unfinished profile.

## Outputs and individual commands

Each run contains `A/model`, `B/model`, `genA_pool`, `profile_A*.json`,
`profile_B*.json`, configurations, environment/source records, `test_predictions.npz`,
and `evaluation.json`. Reports include per-state energy/force errors, gap errors,
phase-insensitive coupling and magnitude errors, and coupling errors by gap range.
The final evaluation reloads checkpoints in a fresh process and uses float64,
reference-backend inference with a conservative batch of one.

Use the isolated interpreter on an allocated GPU for individual stages.
These commands write into `$RUN` directly. Use the benchmark job above when
profiling an existing training run without changing its files.

```bash
export PYTHONHASHSEED=42
"$PY" examples/ml_namd/examples/cpp9/workflow.py profile --run "$RUN" --stage A
"$PY" examples/ml_namd/examples/cpp9/workflow.py train --run "$RUN" --stage A
"$PY" examples/ml_namd/examples/cpp9/workflow.py gena --run "$RUN"
"$PY" examples/ml_namd/examples/cpp9/workflow.py profile --run "$RUN" --stage B
"$PY" examples/ml_namd/examples/cpp9/workflow.py train --run "$RUN" --stage B
"$PY" examples/ml_namd/examples/cpp9/workflow.py evaluate --run "$RUN"
```

Pass `--resume` to `train` only when continuing an existing checkpoint. The
CPU converter and numerical helper tests can also run without CUDA.

```bash
HIPPYNN_USE_CUSTOM_KERNELS=False HIPPYNN_USE_ENV_KERNELS=pytorch_raw \
  "$PY" -m unittest discover -s examples/ml_namd/examples/cpp9 -v
```
