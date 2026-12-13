# ML-IAP hardware validation

These scripts validate this branch on CUDA and ROCm GPUs. They live only on the fork's
`integration/mliap-upstream` branch and are not part of any upstream PR.

## Environment

- PyTorch with CUDA or ROCm. ROCm's PyTorch also calls the device `cuda`.
- The `lammps` Python module, built with ML-IAP, PYTHON and KOKKOS (CUDA or HIP back end), with MPI.
- For KOKKOS with HIP: LAMMPS's `src/KOKKOS/mliap_data_kokkos.h` gives ML-IAP device arrays (`dev(1)`) only under
  `KOKKOS_ENABLE_CUDA`. Add `KOKKOS_ENABLE_HIP` to that condition before building, or the KOKKOS cases hand the
  interface host arrays and fail for a reason outside HIPPYNN.
- `ase` and `mpi4py`. Optional: `numba`, `cupy` or `triton`, to test HIPPYNN's custom kernels.
- This checkout importable: `pip install -e .` or `export PYTHONPATH=$PWD`.

## Steps

Run these on a GPU node, from the checkout:

1. Unit tests. The three `test_mliap_runs_on_its_model_device_when_built_directly_and_after_saving`
   cases must run, not skip:

       python -m pytest -rs tests/test_lammps_interface.py

2. Device probe. Direct construction and the pickle round trip should both print `OK`:

       python validation/mliap/probe_device.py $PWD cuda

3. Validation matrix and benchmark. Validation: plain and KOKKOS LAMMPS, 1 and 4 ranks, 1-3 interaction layers,
   periodic and open structures, with and without unit conversion, interfaces built directly and loaded from a
   save, each available kernel. Benchmark: plain and KOKKOS LAMMPS at about 120 and 6000 atoms, with 0, 1 and 3
   per-atom outputs, with the PyTorch kernels and HIPPYNN's automatic choice:

       HIPPYNN=$PWD DEVICE=cuda RANKS="1 4" MPIRUN="mpirun -np" ./validation/mliap/run_matrix.sh

   Under Slurm, set `MPIRUN="srun -n"`. The script writes `results-cuda-<time>.jsonl` and
   `bench-cuda-<time>.jsonl`, prints a count of each validation status, keeps the full output of each failed
   case in `results-cuda-<time>-logs/`, and exits 1 if any validation case failed or crashed, or a benchmark
   crashed. Check the scripts on a CPU first (`DEVICE=cpu`) before using a GPU allocation; `BENCH=0` skips the
   benchmark.

## Reading The Results

Each line is one case with `PASS`, `FAIL` or `CRASH` and its errors. A case fails on any nonfinite value; any
mismatch with HIPPYNN's own energy, forces or per-atom outputs (as the callback received them); a periodic
structure without interacting pairs across its boundaries; 4 ranks of which none is without local atoms; or, on
any rank, a callback missing for an evaluation with local atoms, a requested custom kernel that didn't run,
KOKKOS data that isn't on the GPU, or GPU memory that changes over repeated evaluations. `per_rank` holds each
rank's record: evaluations, callbacks and their errors, custom-kernel calls, the device of the data LAMMPS passed,
local atoms and, on a GPU, memory before and after the repeated evaluations.

`"ghost_neighbor_list": true` marks plain ML-IAP with a multilayer model and ghost atoms. Its forces depend on
LAMMPS applying the pair forces centred on ghost atoms, which some LAMMPS versions skip. Investigate a failure there
before attributing it; it may belong to the held ghost-neighbor work.

Reference run on a CPU (LAMMPS 30Sep2026, KOKKOS Serial, `RANKS=1`, PyTorch, numba and sparse kernels): 60
cases, 48 `PASS` and 12 `FAIL`. All 12 are plain periodic multilayer cases with `"ghost_neighbor_list": true`, and
only their forces are off. An independent run that applied ALF's ghost-pair correction to such a case brought the
largest force error from 1.36e-2 to 8.06e-6 eV/Å. Any other failure on a GPU is new.

Keep the `.jsonl` file, along with the LAMMPS version, the PyTorch version and the GPU model.

## Reading The Benchmark

The benchmark is separate from the validation: no checks and no callback run, so the timed steps are what
production runs. After warm-up steps, the device is synchronized only before and after the timed steps.
`ms_per_step` is the wall time per step, `hippynn_ms_per_step` the part spent in HIPPYNN's `compute_forces`
(which ends with the energy's transfer to LAMMPS, so it covers its device work) and `lammps_ms_per_step` the rest,
including LAMMPS's own synchronizations, which torch can't see.

`torch_syncs` counts, over one extra step, the torch operations that make the host wait for the GPU, and copies to
the GPU, by origin: `interface` (HIPPYNN's LAMMPS interface) or `model` (the rest of HIPPYNN). On CUDA and ROCm,
`cuda_sync_warnings` is PyTorch's own count over the same step. The counts should be the same for 0, 1 and 3
per-atom outputs. Known remaining synchronizations: the energy reported to LAMMPS (interface; plain LAMMPS also
copies energies and forces to the host), HIPPYNN's padding indexer (`nonzero`, model) and its check for distances
under the sensitivity range (one per interaction layer, model).
