# HIPPYNN benchmarks on MI250X and A100

The timing studies compare grouped premix kernels, first-layer species handling and selected excited-state derivatives using synthetic inputs. The separate [PySEQM validation](#trained-model-validation-with-pyseqm) requires trained checkpoints and matching initial conditions.

Both GPUs use the same branch, directory, pinned source trees, random seeds, warm-ups and timed cases. The original MI250X results from `1fb0b4f` work with the comparison script without a rerun.

## Prepare on a host with Git access

Use a new scratch directory shared with the compute node. Fetch all branches and their full history so Git can find the pinned commits. The same clone supplies the scripts and the input trees.

```bash
git clone --branch benchmarks/mi250x --no-single-branch https://github.com/pjlohr-LANL/hippynn.git hippynn-bench
python hippynn-bench/benchmarks/mi250x/prepare.py hippynn-bench trees > tree-ids.txt
cat tree-ids.txt
```

Preparation uses a temporary Git index to export seven directories. It leaves the checkout and branch references unchanged. The script prints the Git tree ID for each variant. Keep these IDs with the results.

| Directory | Contents |
| --- | --- |
| `pr2` | Grouped premix kernels at `44e878f` |
| `pr3` | Selected derivatives at `6a11238`, based on `8edb99a` |
| `pr4` | First-layer species optimization at `fb44bd3` |
| `base3` | Fork development at `128103c` with the four-file derivative patch |
| `kernel3` | Same baseline plus grouped premix |
| `species3` | Same baseline plus first-layer species handling |
| `both3` | Same baseline plus both optimizations |

## Run inside an allocation

Use one visible MI250X GCD with ROCm or one full NVIDIA A100 with CUDA. Verify the physical device and allocation, since other GPUs share gfx90a and some A100s are partitioned with MIG. Use PyTorch with `torch.compiler.set_stance`, compatible Triton and the test dependencies from [pyproject.toml](../../pyproject.toml). Match software versions where possible and record differences. Run one command below from the same scratch directory as above, using a clean environment and a new output directory per run.

```bash
BENCHMARK_GPU=mi250x bash hippynn-bench/benchmarks/mi250x/run.sh trees results-mi250x
BENCHMARK_GPU=a100 bash hippynn-bench/benchmarks/mi250x/run.sh trees results-a100
```

The driver automatically detects the runtime. The optional `BENCHMARK_GPU` variable checks that it matches the requested target. PyTorch uses the `cuda` device API for both. The driver disables NVIDIA TF32 overrides for the FP32 comparison, verifies Triton dispatch, then runs tests and measurements. It uses `PYTHONPATH` to select each tree, stops on failure and submits no jobs.

## Compare two runs

Use the original MI250X directory and the new A100 directory in that order. Verify matching tree IDs and comparable software settings. The comparison only needs Python and the four CSVs from each run. New runs include `device.json` with device and software details. Confirm older hardware and precision settings from the run log if this file is absent.

```bash
python hippynn-bench/benchmarks/mi250x/compare.py results-mi250x results-a100 comparison
```

The new directory contains four side-by-side CSVs. Cases are matched by workload, independent of row order. Duplicate or mismatched cases, invalid times and failed numerical checks stop the comparison. The timing columns ending in `_mi250x_over_a100` divide MI250X GCD time by A100 time. A median ratio of 1.25 means the A100 processes 1.25 times as many equal batches per second. Use warm medians for throughput. Compare first-call costs separately. The two devices can choose different kernels. This measures the full software stack on each device.

For approved result sharing, use a unique `benchmarks/mi250x/results/<gpu>/<run-id>/` directory on this branch. Include only reviewed `wide.csv`, `orders.csv`, `first.csv`, `summary.csv`, `device.json` when available, and `tree-ids.txt`. Keep raw logs, per-case JSON, NPZ files, machine paths and scheduler details private. Fetch current branch changes before publishing and preserve other runs.

## Interpret the results

- **run.log** includes versions, test results and wide-layer checks. Integer-valued inputs allow exact comparison to a dense CPU reference through second derivatives. The compiled test changes atom and pair counts and fails on recompilation.
- **wide.csv** holds premix fixed at 150, 256, 321 and 513 features with 3, 11 and 32 neighbors. Compare `auto` against `triton` (indexmul for wide tables) and `triton_tiled` (forced tiling). For each shape, divide the automatic median by the smaller forced median. Repeat ratios above 1.10 in a fresh process. First calls can share compilation caches.
- **orders.csv** compares automatic scheduling, premix and postmix. **first.csv** alternates the first-layer order while holding the hidden-layer choice fixed. The selector times the forward pass. Check whether including derivatives changes the winner.
- **summary.csv** compares outputs and timings for the four model variants above. A `vs_base` greater than one favors the tested variant. `all_over_selected` measures the benefit of requesting two forces and two coupling pairs instead of four forces and six pairs. Peak allocation includes the first call.
- **JSON** files contain timing samples. **NPZ** files hold energies, forces and gap-weighted couplings. Inspect any nonfinite result or relative L2 error at or above 1e-4 before interpreting speed. Repeat marginal results with the variant order reversed.

Whole-model cases cover scalar HIP-NN, vector, quadrupole and HIP-HOP networks with two interaction layers and 20 sensitivities. Batches contain 4 or 32 systems of 12 atoms. Extra quadrupole cases cover sparse neighbors. Keep generated trees and raw results outside the repository.

## Follow-up for premix and postmix scheduling

Use the same prepared trees and allocation as above. The optional `scheduler` command runs only this study. It writes `device.json`, `scheduler-base3.csv` and `scheduler-kernel3.csv`. The first tree has selected derivatives and the second adds grouped premix kernels. Both exclude the first-layer species patch so the order comparison is independent of that change.

```bash
BENCHMARK_GPU=mi250x bash hippynn-bench/benchmarks/mi250x/run.sh trees schedule-1 scheduler
BENCHMARK_GPU=mi250x bash hippynn-bench/benchmarks/mi250x/run.sh trees schedule-2 scheduler --reverse
```

Use a fresh process for the second run to reverse policy order. For a shorter check, add `--widths 150` to each command. Use `BENCHMARK_GPU=a100` on an A100. The original two-argument driver still runs the original suite.

- Each full CSV has 96 rows. Two-layer HIP-NN-Quad models use 64, 150 and 321 features. The first two cases change neighbor density at 384 atoms. A smaller batch and a denser 36-atom system exercise different atom counts and up to 35 neighbors per atom.
- `forward` evaluates ground-state energy without gradients. `ground` adds forces. `excited` computes four energies and forces for states 3 and 1. `excited_couplings` also computes gap-weighted charge couplings for pairs (1, 3) and (2, 3). State indices start at zero. Model parameters are frozen.
- Compiled runs use Inductor with a full dynamic graph for the HIP-NN-Quad network including both interaction sums. Pair finding, output heads and calls to autograd remain eager and are included in the timings. A hook outside the timing loop checks that the compiled network backward executes once, twice or four times. The runner disables AOTAutograd buffer donation for retained graphs and fails on recompilation when input sizes change.
- Timings are synchronized medians in milliseconds over 11 calls after three warmups, with the pair cache cleared each time. Compare orders within a row. `postmix` and `premix` force both layers. `post_pre` forces postmix in the first layer and premix in the hidden layer. `pre_post` does the reverse. For automatic selection, `first` and `hidden` report the eager cache choices or the predicted compiled choices from the pinned pair costs.
- `auto_over_best` divides automatic time by the fastest forced time. Flag ratios above 1.10 that reproduce in both runs. Check which layer changes and whether the winner changes between forward and forces. The runner checks every policy against eager postmix on the same tree and stops for nonfinite results or relative L2 error at or above 1e-4.
- For approved sharing, keep each run in its own results directory with the two scheduler CSVs, `device.json` and the corresponding `tree-ids.txt`. Keep logs private. The original `compare.py` expects the original four CSVs.

## Neighbor density at fixed batch size

Use the same pinned trees for both runs. The `density` study keeps 12 systems of 36 atoms each (432 atoms total) on a 4 × 3 × 3 grid. Only the grid spacing changes across the 16 densities. The species, coordinate perturbations, model weights and cutoff stay fixed for each workload. The densest case matches the original scheduler study.

```bash
BENCHMARK_GPU=mi250x bash hippynn-bench/benchmarks/mi250x/run.sh trees density-1 density
BENCHMARK_GPU=mi250x bash hippynn-bench/benchmarks/mi250x/run.sh trees density-2 density --reverse
```

The second run reverses tree, policy and density order. Each of `density-base3.csv` and `density-kernel3.csv` contains 144 rows per run covering 64, 150 and 321 features and the three force workloads above. All timed cases use the compiled network. The same eager postmix reference, backward checks and recompilation checks apply. The runner also verifies the atom and directed pair counts at the network input.

Match runs by tree, width, workload and spacing. Sort by `neighbors`, the number of directed pairs per atom (about 4.17 to 35). The two forced schedules keep first-layer postmix. A `post_pre_over_postmix` below 1 favors hidden-layer premix and above 1 favors hidden-layer postmix. Report where the winner changes between adjacent densities, including any disagreements between runs. Compare `auto_over_best` separately.

For approved sharing, save each run under its own results directory with the two density CSVs, `device.json` and `tree-ids.txt`. Keep raw logs private.

## Trained model validation with PySEQM

This standalone check compares upstream development (`8edb99a`) with fork PR #3 (`6a11238`). Both use the same composed surface-hopping adapter (`25ca585`) in separate processes. The reference evaluates the saved Model A force nodes. The candidate must use `multistate_forces` for S1–S3 with `create_graph=False`. The runner checks which path actually ran. It uses eager PyTorch with FP64 models and the adapter's usual FP32 rounding of force differences. The kernel changes from #2 and #4 are excluded.

Use the full fork clone above. Skip `prepare.py`. Use Python 3.14+ and PyTorch 2.15+ with the HIPPYNN and PySEQM dependencies, including Matplotlib. To use the tested [PySEQM revision](https://github.com/lanl/PYSEQM/commit/e273f6d6f72bb2ced3f0e1a8491b39d09f4d2b5c), run these commands in scratch before starting the trial.

```bash
git init -q pyseqm
git -C pyseqm fetch --depth=1 https://github.com/lanl/PYSEQM.git e273f6d6f72bb2ced3f0e1a8491b39d09f4d2b5c
git -C pyseqm checkout --detach FETCH_HEAD
export PYTHONPATH="$PWD/pyseqm${PYTHONPATH:+:$PYTHONPATH}"
```

Set these variables to private paths. Use only trusted checkpoints. The loader unpickles `experiment_structure.pt` and loads `best_model.pt` in each model directory.

- `MODEL_A` holds a trained energy and force model with inputs `Z`, `R`, outputs `sE0` through `sE3` and negative energy gradients `F1` through `F3`.
- `MODEL_B` holds its matching direct v3 coupling model with `GDV` and `GAP` inputs and `dENACR` outputs for pairs 12, 13 and 23.
- `R0` and `V0` are matching `.npy` arrays of shape `(N, 15, 3)` in Å and Å/fs. `Z` is a `.npy` array of shape `(15,)` or `(N, 15)`. The adapter expects atomic numbers `8 8 6 6 6 6 6 1 1 1 1 1 1 1 1` in training order.

Run from scratch with one verified MI250X GCD visible. Use a new output file for each run. For a CPU check, omit `BENCHMARK_GPU` and pass `--device cpu`.

```bash
BENCHMARK_GPU=mi250x python hippynn-bench/benchmarks/mi250x/validate_pr3.py \
  --device cuda --model-a "$MODEL_A" --model-b "$MODEL_B" \
  --coords "$R0" --velocities "$V0" --species "$Z" \
  --output pr3-validation.json
```

The defaults start the first three trajectories on S3 and run eight 0.1 fs steps with seed 422. Use `--start`, `--count`, `--steps` and `--seed` to repeat a specific window. The comparison covers energies, forces, signed gaps and scaled couplings from the first evaluation onward, plus coordinates, velocities, active forces, phase-matched couplings, time-derivative couplings and electronic amplitudes after each step. Floating-point tolerances are `atol=1e-8` and `rtol=1e-6`. Active states and hop events must match exactly. Nonfinite data, zero excited-state gaps, gap sign disagreements and early termination fail the check.

Model B predicts couplings directly. To also test charge-derived couplings, append `--charge-model "$CHARGE_MODEL"` for a separate saved all-pairs `NACRMultiStateNode` output with at least three channels. Supply both `--charge-coords` and `--charge-species` if that checkpoint needs its own inputs. The same frame window applies. This compares the last and first upper-triangular pairs, in that order, with slices from the reference. Without this checkpoint the JSON reports `"charge_pairs": "not tested"`.

Only a successful comparison writes the aggregate JSON. Keep checkpoints, initial conditions, trajectories and logs private. Report the PySEQM revision with the numerical differences and hop counts. A run with zero hops leaves hop acceptance and velocity rescaling untested. This short check cannot establish population statistics or long-term stability.
