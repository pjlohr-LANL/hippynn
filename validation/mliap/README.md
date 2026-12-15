# ML-IAP hardware validation

These scripts validate this branch on CUDA and ROCm GPUs. They live only on the fork, on its
`integration/mliap-upstream` branch and, with the PR 3 benchmark below, on `validation/mliap-nlocal`, and are not
part of any upstream PR.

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

## Isolating PR 3: The Local Atom Count On The CPU

The benchmark above compares upstream with the whole series, so it can't attribute the drop in interface scalar
reads to PR 3 alone. PR 1 already removes `nlocal.item()` from the check for ranks without local atoms. PR 3 keeps
the local atom count (`data.nlistatoms`) on the CPU, so that slicing the local atoms out of the model's outputs
doesn't read it back from the GPU. `run_nlocal_benchmark.sh` compares just that change:

- baseline: PR 2's tip, `de0e935` (`review/mliap-properties-v2`);
- optimized: PR 3's tip, `08c2753` (`review/mliap-performance-v2`), whose only change from PR 2 is that line.

The graph slices once for the atom energies and once for each per-atom output, so PR 2 should read the count
1 + k times per step with k outputs, and PR 3 not at all. Stand-in data on an Apple GPU gives 1, 2 and 4 interface
scalar reads for 0, 1 and 3 outputs in PR 2, and 0 in PR 3. Expected in LAMMPS, per step:

| | PR 2, 0 / 1 / 3 outputs | PR 3 |
|---|---|---|
| plain LAMMPS | 1 / 2 / 4 | 0 |
| KOKKOS | 2 / 3 / 5 | 1 (the energy reported to LAMMPS) |

### Running It

On a GPU node, from this checkout (`validation/mliap-nlocal`), with two clean checkouts of the commits:

    git fetch fork                                        # fork: pjlohr-LANL/hippynn
    git worktree add --detach ../hippynn-pr2 de0e935
    git worktree add --detach ../hippynn-pr3 08c2753
    BASELINE=$PWD/../hippynn-pr2 OPTIMIZED=$PWD/../hippynn-pr3 DEVICE=cuda \
        ./validation/mliap/run_nlocal_benchmark.sh

The script refuses checkouts at other commits or with changes. Defaults: plain and KOKKOS LAMMPS, 120, 6000 and
48000 atoms, 0, 1 and 3 outputs, PyTorch's and HIPPYNN's automatic kernels, and 5 rounds; each case warms up for 20
steps and times 5 blocks of 100. That is 72 processes per round. Plain LAMMPS at 48000 atoms takes most of the time,
so plain and KOKKOS can run as separate jobs (`LAMMPS_MODES=plain`, `LAMMPS_MODES=kokkos`) and be compared together.
Run each job on one node, and use the same environment for every job on one GPU type. Check the scripts on a CPU
first with a small matrix:

    BASELINE=... OPTIMIZED=... DEVICE=cpu ATOMS=120 ROUNDS=2 STEPS=10 REPEATS=2 \
        ./validation/mliap/run_nlocal_benchmark.sh

A Slurm job, with placeholders for the site's settings:

    #!/bin/bash
    #SBATCH --partition=<gpu partition> --nodes=1 --gres=gpu:1 --time=08:00:00
    source <environment with torch, lammps, ase and mpi4py>
    cd <this checkout>
    BASELINE=<hippynn-pr2> OPTIMIZED=<hippynn-pr3> DEVICE=cuda LAMMPS_MODES=plain \
        ./validation/mliap/run_nlocal_benchmark.sh

Apple MPS can't run these cases: LAMMPS passes float64 arrays, and MPS has no float64.

### What It Checks And Reports

Each round runs every setting with both variants back to back, one process each, in alternating order (baseline
first in odd rounds), so drift in the machine affects both alike. Everything but the HIPPYNN checkout is the same:
interpreter, LAMMPS, seeded model, structure, kernels, commands and steps. `compare_nlocal.py` then:

- fails if the variants differ in model weights, kernels, precision, LAMMPS, torch or GPU, if a step has more than one
  force evaluation, or if they disagree numerically: the potential energy, forces and per-atom outputs of one
  evaluation before the warm-up (`--check-file`), and the potential energies after the warm-up and after the timed
  steps, must agree to `--rtol` (default 1e-5) relative to each quantity's largest magnitude. It also prints the
  largest difference between rounds of one variant, which is nonzero where GPU reductions are nondeterministic;
- prints, per setting: the interface's scalar reads and all host waits in one step, baseline -> optimized (and
  PyTorch's own count of synchronizing calls on CUDA and ROCm); each variant's ms per step as the median over rounds,
  with the lowest and highest; and the paired change, optimized over baseline in the same round, as its median and
  range over rounds, with how many rounds the optimized variant was faster, both for the whole step and for HIPPYNN's
  `compute_forces`. A `!` marks a setting where the optimized variant was slower in every round by a median of
  more than 1%;
- prints a second table, by number of outputs, of the reads removed and the median change, to show whether the
  benefit grows with the outputs requested;
- writes one summary row per setting to `nlocal-<device>-<time>.csv`.

To compare separate jobs: `python validation/mliap/compare_nlocal.py nlocal-cuda-A.jsonl nlocal-cuda-B.jsonl --csv
summary.csv`. Keep the `.jsonl` files and their `-checks` folders, with the LAMMPS version, the PyTorch version and the
GPU model.
