# CPP9 V4: multistate energies/forces and scaled couplings

This workflow combines the [ML-NAMD example](https://github.com/lanl/hippynn/pull/214)
with the [excited-state optimizations](../../docs/excited_state_performance.md)
and [grouped Triton kernels](https://github.com/pjlohr-LANL/hippynn/pull/2).
The example benchmarks use 15 atoms. Profile the 90-atom models below to measure CPP9 performance.

Model A learns S0–S3 energies and forces. Frozen A predictions supply GAP/GDV inputs
to Model B's v3 hybrid head for pairs 12, 13, and 23. B learns reference scaled
couplings `(E_j-E_i)*NACR_ij`, in eV/angstrom. Energy offsets are inferred and checked
against `absolute_state_energies`; already shifted `E0`–`E3` labels are not shifted again.
C54H36 atom order is preserved throughout. This milestone trains/evaluates models;
it does not run dynamics or establish production dynamics accuracy.

## Environment

Current development requires Python >=3.14 and torch >=2.15. Do not use the older
AcAc environment pins or change the existing ALF environment. Install separately:

```bash
bash examples/ml_namd/examples/cpp9/setup_env.sh
```

Defaults use Chicoma's Python 3.14 and `/users/pjlohr/.venvs/cpp9-namd`; override
`PYTHON314` and `VENV` when needed. Package index access is required. A created venv
without a successful install is not ready for training. The script records installed
versions. On GPU nodes the job preflight additionally requires usable CUDA.

## Prepare accepted labels (CPU)

```bash
python examples/ml_namd/examples/cpp9/workflow.py prepare \
  --data /users/pjlohr/projects/cpp/datasets/cpp9-production-v4-topk \
  --run /users/pjlohr/projects/cpp/training/cpp9-v4-namd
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

After the environment install succeeds, submit from the repository root:

```bash
sbatch examples/ml_namd/examples/cpp9/run.sbatch
# Only after the smoke job writes evaluation.json:
sbatch --export=ALL,MODE=production examples/ml_namd/examples/cpp9/run.sbatch
```

Defaults: `gpu80`, one A100 80 GB, account `s17_cint_g`, eight CPU threads, 16 hours.
Set `REPO`, `PY`, and `RUN` explicitly with `--export` when using other locations.
Slurm logs go to the default external run directory; override `--chdir` and `--output`
when relocating a run. The default smoke run uses a separate `RUN-smoke` directory with up to 1000 rows,
preserves production split assignments, and runs two epochs per model. Production
uses the full prepared pool, at most 300 epochs, patience 50, HIP-HOP145, and the PR's
baseline learning rate, cutoffs, regularization, and phase-insensitive coupling loss.

### How the profiler chooses kernels

After the workflow and kernel tests, each model runs in fresh processes at
batch sizes 1, 2, 4, 8, 16, 32 and 64 up to the pool size. The reference uses
raw PyTorch with postmix. The profiler also tries PyTorch with premix.
The Triton candidates cover postmix and three versions of premix.

| Premix setting | How the 20 × 145 interaction computes `mixmsg` |
| --- | --- |
| `pytorch` | Uses the active Triton `indexmul` through the PyTorch wrapper. |
| `triton` | Falls back to `indexmul` because 32 × 256 padded entries exceed the limit of 4,096. |
| `triton_tiled` | Computes 128 and 17 feature columns separately and joins the results. |

The last two settings also enable grouped `angsum` where supported. A final
candidate uses `triton_tiled` with the per-layer `heuristic` schedule, so the
one-hot input layer can use postmix while the second layer uses premix.
Tiling leaves the global HIPPYNN defaults unchanged.

The profiler measures optimizer steps and evaluation separately with TF32
disabled. It checks model outputs and parameter gradients against PyTorch
with FP32 absolute and relative tolerances of 1e-4. When a reference batch
runs out of memory, an optimized batch must pass the batch-one check for
that same schedule and kernel implementation. The profiler minimizes the
sum of training and evaluation time per geometry subject to 20% reserved
memory headroom in both modes. Training reuses the winning batch size,
interaction order and premix implementation. Reprofile before training if
the source commit changes.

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

For individual stages, use the isolated environment's Python:

```bash
python examples/ml_namd/examples/cpp9/workflow.py profile --run "$RUN" --stage A
python examples/ml_namd/examples/cpp9/workflow.py train --run "$RUN" --stage A
python examples/ml_namd/examples/cpp9/workflow.py gena --run "$RUN"
python examples/ml_namd/examples/cpp9/workflow.py profile --run "$RUN" --stage B
python examples/ml_namd/examples/cpp9/workflow.py train --run "$RUN" --stage B
python examples/ml_namd/examples/cpp9/workflow.py evaluate --run "$RUN"
```

Pass `--resume` to `train` only when continuing an existing checkpoint. CPU converter
and numerical helper tests run independently of CUDA:

```bash
python -m unittest discover -s examples/ml_namd/examples/cpp9 -v
```
