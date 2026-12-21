# HIPPYNN benchmarks on MI250X

These scripts compare grouped premix kernels, first-layer species handling and selected excited-state derivatives. They use synthetic inputs. No trained model, external dataset or scheduler script is required.

## Prepare on a host with Git access

Use a new scratch directory shared with the compute node. Fetch all branches and their full history so Git can find the pinned commits. The same clone supplies the scripts and the input trees.

```bash
git clone --branch benchmarks/mi250x --no-single-branch https://github.com/pjlohr-LANL/hippynn.git hippynn-bench
python hippynn-bench/benchmarks/mi250x/prepare.py hippynn-bench trees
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

Use one visible MI250X GCD, PyTorch with ROCm and `torch.compiler.set_stance`, compatible Triton, and the test dependencies from [pyproject.toml](../../pyproject.toml). Run from the same scratch directory as above. The driver selects each source tree through `PYTHONPATH`. Use a clean environment and a new results directory on each run.

```bash
bash hippynn-bench/benchmarks/mi250x/run.sh trees results
```

The driver checks the GPU architecture and Triton dispatch, runs focused tests, then measures the kernels and whole models. It stops on the first failure. It does not submit jobs. Record the hardware model separately since several devices share the gfx90a architecture.

## Interpret the results

- **run.log** includes versions, test results and wide-layer checks. Integer-valued inputs allow exact comparison to a dense CPU reference through second derivatives. The compiled test changes atom and pair counts and fails on recompilation.
- **wide.csv** holds premix fixed at 150, 256, 321 and 513 features with 3, 11 and 32 neighbors. Compare `auto` against `triton` (indexmul for wide tables) and `triton_tiled` (forced tiling). For each shape, divide the automatic median by the smaller forced median. Repeat ratios above 1.10 in a fresh process. First calls can share compilation caches.
- **orders.csv** compares automatic scheduling, premix and postmix. **first.csv** alternates the first-layer order while holding the hidden-layer choice fixed. The selector times the forward pass. Check whether including derivatives changes the winner.
- **summary.csv** compares outputs and timings for the four model variants above. A `vs_base` greater than one favors the tested variant. `all_over_selected` measures the benefit of requesting two forces and two coupling pairs instead of four forces and six pairs. Peak allocation includes the first call.
- **JSON** files contain timing samples. **NPZ** files hold energies, forces and gap-weighted couplings. Inspect any nonfinite result or relative L2 error at or above 1e-4 before interpreting speed. Repeat marginal results with the variant order reversed.

Whole-model cases cover scalar HIP-NN, vector, quadrupole and HIP-HOP networks with two interaction layers and 20 sensitivities. Batches contain 4 or 32 systems of 12 atoms. Extra quadrupole cases cover sparse neighbors. Keep generated trees and results outside the repository.
