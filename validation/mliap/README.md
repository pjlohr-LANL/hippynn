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

3. Validation matrix: plain and KOKKOS LAMMPS, 1 and 4 ranks, 1-3 interaction layers, periodic and open
   structures, with and without unit conversion, interfaces built directly and loaded from a save, each available
   kernel:

       HIPPYNN=$PWD DEVICE=cuda RANKS="1 4" MPIRUN="mpirun -np" ./validation/mliap/run_matrix.sh

   Under Slurm, set `MPIRUN="srun -n"`. The script writes `results-cuda-<time>.jsonl`, prints a count of each
   status, keeps the full output of each failed case in `results-cuda-<time>-logs/`, and exits 1 if any case
   failed or crashed. Check the scripts on a CPU first (`DEVICE=cpu`) before using a GPU allocation.

4. Benchmark, on one rank, against upstream HIPPYNN (lanl/hippynn development) in its own checkout:

       git worktree add ../hippynn-upstream origin/development   # origin: lanl/hippynn
       UPSTREAM=$PWD/../hippynn-upstream MODIFIED=$PWD DEVICE=cuda ./validation/mliap/run_benchmarks.sh

   For each kernel choice (`KERNELS`, default PyTorch's and HIPPYNN's automatic choice), LAMMPS mode
   (`LAMMPS_MODES`) and size (`ATOMS`, default 120, 6000 and 48000 atoms), it runs upstream with no per-atom
   outputs, then this branch with 0, 1 and 3, one process each. It writes `bench-cuda-<time>.jsonl`, then
   `compare_benchmarks.py` prints a table and exits 1 if the variants of a setting computed different things.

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

Reference runs on a CPU (LAMMPS 30Sep2026, KOKKOS Serial, PyTorch, numba and sparse kernels). `RANKS=1`: 60
cases, 48 `PASS` and 12 `FAIL`, all 12 plain periodic multilayer cases with `"ghost_neighbor_list": true`, with only
their forces off. `RANKS=4` (Open MPI): every KOKKOS case passes, with two of the four ranks without local atoms;
the 16 failures are the plain multilayer cases, periodic and open (the ranks give an open structure ghost atoms),
all with `"ghost_neighbor_list": true` and only their forces off. An independent run that applied ALF's ghost-pair correction to such a case brought the
largest force error from 1.36e-2 to 8.06e-6 eV/Å. Any other failure on a GPU is new.

Keep the `.jsonl` file, along with the LAMMPS version, the PyTorch version and the GPU model.

## Reading The Benchmark

See the [December 2026 hardware benchmark results](BENCHMARK_RESULTS.md) for the CPU, A100, and MI250 comparison.

The benchmark is separate from the validation: no checks and no callback run, so the timed steps are what
production runs. Every variant evaluates the same calculation: the same seeded model (`model_hash`), built on the
CPU, saved and loaded as LAMMPS loads a model file (upstream moves a model to its device only when loading it), in
float32 without unit conversion, on the same structure with the same kernels and LAMMPS commands.
`compare_benchmarks.py` checks the hash, the active kernels, the precision, the LAMMPS version, one force evaluation
per step and the potential energy after warm-up and after the timed steps (`pe_start`, `pe_end`).

After warm-up steps, `REPEATS` blocks of `STEPS` steps are timed, with the device synchronized only before and after
each block. `ms_per_step` lists each block's wall time per step, and `hippynn_ms_per_step` the part spent in
HIPPYNN's `compute_forces` (which ends with the energy's transfer to LAMMPS, so it covers its device work); the rest,
including LAMMPS's own synchronizations, which torch can't see, is LAMMPS's. The table shows their medians and each
variant's ratio to upstream.

`torch_syncs` counts, over one extra step, the torch operations that make the host wait for the GPU, and copies to
the GPU, by origin: `interface` (HIPPYNN's LAMMPS interface) or `model` (the rest of HIPPYNN). On CUDA and ROCm,
`cuda_sync_warnings` is PyTorch's own count over the same step. The counts should be the same for 0, 1 and 3
per-atom outputs. Upstream also keeps the local-atom count on the GPU and reads it back, which shows as interface scalar
reads. Known remaining synchronizations: the energy reported to LAMMPS (interface; plain LAMMPS also
copies energies and forces to the host), HIPPYNN's padding indexer (`nonzero`, model) and its check for distances
under the sensitivity range (one per interaction layer, model).
