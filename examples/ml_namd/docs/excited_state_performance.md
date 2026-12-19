# Excited-state tests and benchmarks

Use this checkout for kernel development. The [reference environment](installation_and_environment.md)
documents the original training and surface-hopping calculations. It pins an older HIPPYNN.

## Run the checks

Start in the repository root with Python and PyTorch matching [pyproject.toml](../../../pyproject.toml).
Install the PyTorch build for your hardware first. The following commands exercise
the HIPPYNN layers and predictors with synthetic data, without PySEQM or AcAc checkpoints.

```bash
python -m pip install -e '.[tests]' opt_einsum matplotlib
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import hippynn, torch; print(hippynn.__file__, torch.__version__)'
export HIPPYNN_USE_CUSTOM_KERNELS=False
python -m pytest tests/test_bond_contraction.py tests/test_excited_forces.py \
    tests/test_multistate_nacr.py tests/test_ml_namd_head.py tests/test_ml_namd_tensor.py
python examples/ml_namd/tools/benchmark_excited.py --device cpu --batch 1
```

On a GPU node, repeat the tests for each backend. ROCm uses PyTorch's `cuda` device
name too. Run each timing in a fresh process so the backend is selected before import.

```bash
for backend in pytorch triton; do
    export HIPPYNN_USE_CUSTOM_KERNELS="$backend"
    python -m pytest tests/test_bond_contraction.py tests/test_excited_forces.py \
        tests/test_multistate_nacr.py tests/test_ml_namd_head.py tests/test_ml_namd_tensor.py
    for dtype in float64 float32; do
        python examples/ml_namd/tools/benchmark_excited.py --device cuda \
            --dtype "$dtype" --batch 1 16 64 256 --repeats 20
    done
done
```

For a direct backend comparison, add `--check-pytorch` to a Triton run. This
checks the same weights and inputs against the PyTorch implementation before
timing. The Model B check holds the inputs from A fixed to isolate the coupling
calculation. Use explicit backend settings with this option.

The benchmark uses random weights, 15 atoms per system, 210 directed edges,
145 features, 20 sensitivities and two independent HIP-HOP networks. It checks
outputs within each backend and reports median synchronized milliseconds per
batch after warmup. Record the commit, GPU, software versions and backend.

* **Model A** compares four force evaluations retaining higher derivatives with
  three first-derivative evaluations for S1–S3. Both calculate S0–S3 energies.
  The benchmark compares only the three forces shared by both paths.
* **Model B** compares two contraction orders for the same three hybrid heads
  (12, 13, 23). Both include the full second network and the same vector reductions.
  Each pair keeps its own learned radial functions and gap gate.

These timings exclude neighbor-list construction, file transfers, propagation
and hopping. They cannot establish population agreement or total trajectory speed.

## Use the interfaces

* `hippynn.layers.excited.multistate_forces(energies, positions, states=[1, 2, 3], create_graph=False)`
  takes an energy matrix with one row per independent system and zero-based columns.
  Compute energies with gradients enabled. The inference call releases the graph on
  its final derivative. Keep the default `create_graph=True` to train with force losses.
* For the separate charge-based `NACRMultiStateNode`, pass
  `module_kwargs={"n_target": 4, "pairs": [(1, 2), (1, 3), (2, 3)]}` for matching
  energy and charge columns. Omitting `pairs` preserves all upper-triangle pairs.
  Both derivative interfaces start with `chunk_size=1`. Larger chunks batch reverse
  passes and require compatible backward operations. Check memory and derivatives
  on the target backend before using them.
* `HBondSymmetric.forward` accepts `contraction="premix"` to project features
  once per atom and reuse them through `sensesum`. Regular bond predictions
  default to `"einsum"`. The direct v3 head requests premixing and skips the
  unused hierarchy penalty when supported. It sums the two edge terms before
  accumulating equal and opposite contributions onto atoms.
* Use `ModelBComposedPredictor.predict_tensor(Z, R)` to keep results and intermediate
  gaps and force differences on the model device. `predict(Z, R)` still returns NumPy
  arrays. The composed FSSH driver requests S0 energy for the stopping condition
  and all three excited-state forces for coupling and hopping. Other force conventions
  continue to use the saved graph.

## Before using trained models for dynamics

1. Load the same trusted Model A and B checkpoints in the reference and candidate
   environments. Use the same species order, units, energy offsets and geometries.
   Include small positive and negative gaps and compare every pair separately.
2. Compare shifted energies, forces, signed gaps, GDVs and phase-aligned scaled
   couplings. The training convention subtracts forces in FP64 before casting the
   GDV to FP32. Recover the coupling using the signed shifted-energy difference
   `E_j - E_i`. Flag exact degeneracies or nonfinite results for investigation.
3. Compare phase matching, couplings dotted with velocity, active forces and
   velocity rescaling with identical initial conditions. Check short NVE energy
   drift and [FSSH populations](fssh_mlip_guide.md) before increasing the batch.
   Use the supplied [population check](../tests/acceptance/check_populations.py)
   for enol and keto with the reference ensemble sizes.
4. Time complete steps including PySEQM propagation. Report trajectories per
   second and peak device memory alongside isolated network timings.
