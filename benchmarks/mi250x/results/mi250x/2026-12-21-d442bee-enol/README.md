# PR #3 on trained enol models

**Ready for review of the selected-force path.** The two implementations agreed throughout both PySEQM comparisons. The charge-pair path and hop handling need separate coverage. The 20-epoch models serve as numerical regression fixtures. Their predictions are too inaccurate to draw conclusions about physical populations or reaction dynamics.

## Dynamics

Both implementations loaded the same two trained checkpoints. The reference used saved force nodes and PR #3 used selected S1–S3 derivatives with `create_graph=False`. Both runs started at frame zero on S3 with seed 422, 0.1 fs steps and the same first three initial conditions. The longer run expands the batch to 16. The adapter uses FP64 with its standard FP32 rounding of force differences. The validator used `atol=1e-8` and `rtol=1e-6`, with exact checks on active states and hop logs.

| Maximum absolute difference | 3 trajectories × 8 steps | 16 trajectories × 50 steps |
|---|---:|---:|
| Energies | 3.55e-15 | 4.44e-15 |
| Selected forces | 4.66e-15 | 4.82e-14 |
| Signed gaps | 4.44e-15 | 7.55e-15 |
| Scaled couplings | 4.94e-15 | 8.44e-15 |
| Phase-matched couplings | 2.53e-14 | 1.17e-13 |
| Time-derivative couplings | 3.19e-16 | 1.39e-15 |
| Active forces | 4.66e-15 | 2.84e-14 |
| Coordinates | 0 | 4.44e-16 |
| Velocities | 6.94e-18 | 1.67e-16 |
| Electronic amplitudes | 3.47e-14 | 3.55e-14 |

Both runs completed with zero nonfinite outputs, early terminations, active-state differences, gap-sign differences between implementations, or hop-log differences. Neither run attempted a hop. There were zero accepted and zero frustrated hops. Hop acceptance and velocity rescaling remain untested. Model B predicts scaled couplings directly. No separate trained all-pairs charge checkpoint or known hopping window was available.

## Training and held-out accuracy

The [Harvard Dataverse replication archive](https://doi.org/10.7910/DVN/HCL8EK) matched the published MD5 and all 44 SHA-256 entries. The subset has 100 seed-42 draws without replacement from each of 20 quantiles of absolute reference GAP12. The same 2,000 indices were applied to all 19 source arrays with unchanged dtype and atom order. The 1,000 initial conditions had zero exact coordinate overlaps with the selected geometries.

Both models used the 145-feature HIP-HOP network with two interactions and 20 sensitivities, batch 64, seed 42 and 20 epochs. The example uses FP32 for training. Model A's validation loss fell from 32.99 to 7.614 at epoch 20. The frozen checkpoint generated all GDV and GAP inputs. Model B used the original scaled coupling labels, learned v3 gap gate and hybrid head for 12, 13 and 23. Its best validation loss was 0.6601 at epoch 18, down from 15.22. Epochs are numbered from one. Both checkpoints and their experiment structures were unchanged through the comparisons. Model A's weight hash matched genA_source.json, and all three split masks matched byte for byte.

| Pooled RMSE at the best checkpoint | Train, 1,600 | Validation, 200 | Test, 200 | Simple test baseline |
|---|---:|---:|---:|---:|
| Energy, eV | 0.553 | 0.551 | 0.558 | 0.567 |
| Force component, eV/Å | 0.605 | 0.590 | 0.638 | 1.311 |
| Phase-insensitive scaled coupling component, eV/Å | 0.291 | 0.295 | 0.295 | 0.355 |

Energy and force errors pool S0–S3. Coupling errors minimize over the two signs per geometry and pair. Baselines predict each state's training mean energy and zero for vectors. Final metrics use each model's best validation-loss checkpoint on the complete splits. Per-epoch training loss uses the example's 10% subsample.

Model A improved forces appreciably, but its energy RMSE barely improved on the training mean. The held-out absolute errors in predicted gaps averaged 1.029, 0.704 and 0.392 eV for pairs 12, 13 and 23. Five of 200 test geometries had the wrong sign for GAP23 relative to the reference labels. This is a limitation of the fitted model shared by both implementations. The sampled subset has no reference GAP12 below 10 meV. Avoid using these models for near-crossing physics.

## Reproduction

Use Python 3.14.11, NumPy 2.5.5, PyTorch 2.15.0+rocm7.14, ROCm 7.14.1, HIP 7.14.60850, Matplotlib 3.11.2 and compatible HIPPYNN dependencies. The device was one AMD Instinct MI250X GCD, gfx90a. The reference PyTorch backend was used throughout. The pinned fork validator is `d442bee`, training library and upstream reference `8edb99a`, PR #3 `6a11238`, examples and adapter `25ca585`, and PySEQM `e273f6d6f72bb2ced3f0e1a8491b39d09f4d2b5c`.

From a fresh private working directory, set `KIT` to the absolute path of this results directory. The setup step fetches the public sources and archive. Run the training step in a one-GCD allocation.

```bash
umask 077
bash "$KIT/setup.sh"
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=42 NUMBA_DISABLE_CUDA=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
bash run_pair.sh > trial.private.log 2>&1
source paths.sh
PYTHONPATH="$PWD/training:$PWD/deps:$PWD/pyseqm" python metrics.py
```

The first attempt stopped at the first validation plot because pandas was missing. The successful run started fresh using isolated psutil 7.2.2, pandas 2.3.3 and pytz 2026.6. Setup includes those dependencies. The only training source change was the epoch cap in the scratch copy of config_gen.py. The config templates replace machine-specific roots with variable names. The training scripts generate the actual absolute paths. Hardware-dependent floating-point variation can change trained weights. The exact checkpoints are private. Retraining may produce different weights.

See the [aggregate results](aggregate.json), [three-trajectory validation](pr3-validation.json), [sixteen-trajectory validation](pr3-validation-16x50.json) and [training metrics](metrics.csv). The metric files include all final train, validation and test errors and the epoch losses. The provenance files hold the original dataset and checkpoint hashes. Checkpoints, raw logs, machine paths, data and indices stay in private storage.
