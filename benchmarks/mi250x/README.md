# HIPPYNN benchmarks on MI250X and A100

These scripts compare grouped premix kernels, first-layer species handling and selected excited-state derivatives. They use synthetic inputs. No trained model, external dataset or scheduler script is required.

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
