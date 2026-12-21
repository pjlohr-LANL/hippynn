# CPP9 V4 HIP-HOP width comparison

This branch pairs the [training example](https://github.com/pjlohr-LANL/hippynn/tree/25ca585/examples/ml_namd)
with [interaction scheduling and selected derivatives](https://github.com/pjlohr-LANL/hippynn/tree/76f9044).
It uses the same HIPPYNN library as `integration/premix-selected-derivatives`.
The grouped and tiled kernels from fork PR #2 and the species optimization from #4
are separate experiments.

Use the same reference labels at every width. The network that sampled the
geometries can have a different width. Each fit starts from new weights.
`FEATURES` sets the width of both HIP-HOP models (default 145). The two interaction
layers, 20 sensitivities, cutoffs, loss weights and seed stay fixed.

* Model A trains on S0–S3 energies and forces, including gradients through the forces.
* After training, frozen A supplies gaps and force differences for pairs 12, 13 and 23.
  This step needs only first derivatives of S1–S3 for the standard force definition.
* Model B uses the gap-gated v3 head and learns reference scaled couplings
  `(E_j - E_i) * NACR_ij` in eV/angstrom. Its inputs come from the matching frozen A.

## Prepare once

Use a separate checkout and virtual environment. Setup requires `uv`, Python 3.14+
and package index access. The GPU jobs require CUDA, PyTorch 2.15+ and Triton.
Set `PYTHON314` to select a Python executable. Adjust Slurm account, partition
and GPU options for your site. The example requests one 80 GB GPU.

```bash
git clone --branch integration/cpp9-widths --single-branch https://github.com/pjlohr-LANL/hippynn.git hippynn-widths
cd hippynn-widths
export REPO="$PWD" VENV="$HOME/.venvs/hippynn-widths"
export PY="$VENV/bin/python"
CPP9=examples/ml_namd/examples/cpp9
bash "$CPP9/setup_env.sh"
export RUN=/absolute/path/to/prepared-data
```

Keep `RUN` outside Git. Reuse a prepared directory containing `pool/`, `split/`,
`frames.json` and `dataset.json`. To prepare a fresh directory from accepted HDF5
labels, set `DATA` to the parent of `h5store/`. Preserve the hidden `.alf-label-parts`
backing files and run this command once on CPU.

```bash
"$PY" "$CPP9/workflow.py" prepare --data "$DATA" --run "$RUN"
```

The converter expects 90 atoms (C54H36) in consistent order, checks energy offsets
against `absolute_state_energies` and keeps the existing energy shift. The seed-42
split is approximately 80/10/10. It groups translated duplicates rounded to
1e-6 angstrom and stratifies by the S1–S2 gap. Related geometries may remain
correlated across partitions. Keep the prepared source unchanged during comparisons.

## Profile Model A first

```bash
for width in 45 96 145; do
    MODE=benchmark STAGE=A FEATURES="$width" BATCHES="1 4 8 16 32" sbatch "$CPP9/run.sbatch"
done
```

Each job samples the same training rows, measures disposable optimizer steps and
evaluation, and writes to a fresh directory under `$RUN-benchmarks`. The Slurm log
gives the path. Compare `profile_A.csv` at a common batch size and at each width's
best feasible batch. Record training frames/s, evaluation frames/s and peak reserved
GiB. Use `result=ok` rows. `profile_A.json` identifies the winner, GPU and software.

The profiler tests PyTorch postmix and premix and Triton with auto, postmix and
premix. It compares first-step predictions and parameter gradients to PyTorch
postmix with TF32 disabled and FP32 absolute and relative tolerances of 1e-4.
A chunked reference can check a larger batch after an out-of-memory error. It
is excluded from timing selection. The winner minimizes train plus evaluation
seconds per geometry with at least 20% reserved memory headroom in each mode.
Estimate epoch time from the actual training and validation counts and their
respective rates. Confirm it with a timed epoch before projecting a full fit.

## Fit and evaluate

Start with a short smoke job. To control batch size across widths, set `BATCHES`
to a single size that passed profiling. Both stages profile again on their inputs.

```bash
MODE=smoke FEATURES=145 BATCHES=4 sbatch "$CPP9/run.sbatch"
```

Smoke uses up to 1,000 frames with the original partition assignments and runs
two epochs per model in `$RUN-w145-smoke`. Check `evaluation.json` and both profiles.
To time B independently after smoke, use the matching frozen inputs.

```bash
RUN="$RUN-w145-smoke" MODE=benchmark STAGE=B FEATURES=145 sbatch "$CPP9/run.sbatch"
```

After a successful smoke run for the chosen width, submit the full fit separately.

```bash
MODE=production FEATURES=145 BATCHES=4 sbatch "$CPP9/run.sbatch"
```

Production links the shared data and masks into `$RUN-w145`. Each width has its
own profiles, `A/model`, `genA_pool` and `B/model`. Each model trains for up to
300 epochs with patience 50. Resubmission resumes incomplete fits from the best
checkpoint. Inspect a partial `genA_pool` before regenerating. For manual commands
pass `--features` and the width-specific `--run` to `workflow.py`. Reprofile after
changing the checkout, GPU or software stack.

Choose width with validation metrics. Reserve the test results for final reporting.
`evaluation.json` and `test_predictions.npz` cover all four states, gaps and
phase-insensitive coupling errors by gap range. Final evaluation reloads both
checkpoints, checks frozen A provenance and uses float64 PyTorch inference.
