# ML-IAP hardware validation

These scripts validate this branch on CUDA and ROCm GPUs. They live only on the fork's
`integration/mliap-upstream` branch and are not part of any upstream PR.

## Environment

- PyTorch with CUDA or ROCm. ROCm's PyTorch also calls the device `cuda`.
- The `lammps` Python module, built with ML-IAP, PYTHON and KOKKOS (CUDA or HIP back end), with MPI.
- `ase` and `mpi4py`. Optional: `numba`, `cupy` or `triton`, to test HIPPYNN's custom kernels.
- This checkout importable: `pip install -e .` or `export PYTHONPATH=$PWD`.

## Steps

Run these on a GPU node, from the checkout:

1. Unit tests. The three `test_mliap_runs_on_its_model_device_when_built_directly_and_after_saving`
   cases must run, not skip:

       python -m pytest -rs tests/test_lammps_interface.py

2. Device probe. Direct construction and the pickle round trip should both print `OK`:

       python validation/mliap/probe_device.py $PWD cuda

3. Validation matrix. Plain and KOKKOS LAMMPS, 1 and 4 ranks, 1-3 interaction layers, periodic and open
   structures, with and without unit conversion, interfaces built directly and loaded from a save, each
   available kernel, plus a sync count and step timing at about 120 and 6000 atoms:

       HIPPYNN=$PWD DEVICE=cuda RANKS="1 4" MPIRUN="mpirun -np" ./validation/mliap/run_matrix.sh

   Under Slurm, set `MPIRUN="srun -n"`. The script writes `results-cuda-<time>.jsonl` and prints a count
   of each status.

## Reading The Results

Each line is one case with `PASS`, `FAIL` or `CRASH`, the errors against HIPPYNN's own predictions,
`data_device` (for KOKKOS on a GPU it must be `["cuda"]`), the memory check, `syncs_per_step` and
`ms_per_step`. To rerun a `CRASH` case with its output visible, run its `validate_mliap.py` command directly.

A failure with `"ghost_neighbor_list": true` is plain ML-IAP with a multilayer model and ghost atoms. Those
forces depend on LAMMPS applying the pair forces centred on ghost atoms, so such a failure belongs to the
held ghost-neighbor work, not to this branch.

Keep the `.jsonl` file, along with the LAMMPS version, the PyTorch version and the GPU model.
