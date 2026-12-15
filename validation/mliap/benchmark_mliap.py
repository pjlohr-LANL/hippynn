"""Time HIPPYNN's ML-IAP Unified interface in LAMMPS and count its host-device synchronizations.

Hardware validation for the fork's integration/mliap-upstream branch only; not part of any upstream PR. Separate from
validate_mliap.py: nothing here checks results, and no callback runs, so the timed steps are what production runs.
One case per invocation, on one rank; run_benchmarks.sh runs the comparison matrix.

    python benchmark_mliap.py --hippynn <checkout> --label modified --device cuda --lammps kokkos --atoms 6000 --outputs 3

--hippynn can be this branch or upstream HIPPYNN (lanl/hippynn development), which takes no atom_properties, so it
runs only --outputs 0. Every variant evaluates the same calculation:
- The model is built from the same seed by the same code (2 interaction layers), with the charge head and feature
  nodes always present, so the weights don't depend on --outputs; "model_hash" fingerprints them. 0, 1 or 3 per-atom
  outputs (charges and two feature layers) only add atom properties to the interface.
- The interface is built on the CPU, saved and loaded, as LAMMPS loads a model file, because upstream moves the model
  to its device only on loading. No unit conversion (upstream scales distances the other way), float32.
- The structure, LAMMPS commands, kernels (HIPPYNN_USE_CUSTOM_KERNELS) and steps are the same. "pe_start" (after
  warm-up) and "pe_end" (after the timed steps) let compare_benchmarks.py check that the variants agree.

Timing: NVE dynamics with a tiny timestep. After --warmup steps, --repeats blocks of --steps steps run with "pre no"
(no setup, so no extra force evaluation), with the device synchronized only before and after each block.
"ms_per_step" lists each block's wall time per step; "hippynn_ms_per_step" the time spent in compute_forces, which
ends with the energy's transfer to LAMMPS, so it covers its device work; the rest is LAMMPS.

Synchronizations: one more step, after the timing, under two counters.
- "torch_syncs": mliap_case.SyncCounter, the torch operations that make the host wait (scalar reads, data-dependent
  shapes, copies to the host) and copies to the device, by origin: HIPPYNN's LAMMPS interface or the rest of HIPPYNN
  (the model). Works on CUDA, HIP and MPS.
- "cuda_sync_warnings" (CUDA and HIP): torch.cuda.set_sync_debug_mode's warnings over the whole step, by origin.
LAMMPS's own synchronizations (KOKKOS fences) are invisible to torch; they are in the LAMMPS share of the time.

--check-file: before the warm-up, one evaluation ("run 0") whose potential energy, forces and per-atom outputs, in
atom-ID order, are saved to that .npz file, so compare_nlocal.py can check that two HIPPYNN versions agree. It runs
outside the timed and counted steps.
"""
import argparse
import inspect
import io
import json
import statistics
import subprocess
import sys
import time
import warnings

parser = argparse.ArgumentParser()
parser.add_argument("--hippynn", required=True, help="hippynn checkout to test")
parser.add_argument("--label", default="", help="name of this HIPPYNN variant in the results, such as upstream")
parser.add_argument("--device", default="cuda", help="model_device: cuda or cpu")
parser.add_argument("--lammps", choices=["plain", "kokkos"], default="kokkos")
parser.add_argument("--atoms", type=int, default=120)
parser.add_argument("--outputs", type=int, choices=[0, 1, 3], default=0)
parser.add_argument("--layers", type=int, default=2)
parser.add_argument("--warmup", type=int, default=20)
parser.add_argument("--steps", type=int, default=100)
parser.add_argument("--repeats", type=int, default=5)
parser.add_argument("--check-file", help="save one evaluation's energy, forces and per-atom outputs to this .npz")
args = parser.parse_args()
sys.path.insert(0, args.hippynn)

import os

import torch

import hippynn
from hippynn import custom_kernels
from hippynn.interfaces.lammps_interface import MLIAPInterface

import mliap_case as case

checkout = os.path.realpath(args.hippynn)
if not os.path.realpath(hippynn.__file__).startswith(checkout + os.sep):
    sys.exit(f"Imported HIPPYNN from {hippynn.__file__}, not from --hippynn {args.hippynn}.")

takes_properties = "atom_properties" in inspect.signature(MLIAPInterface.__init__).parameters
if args.outputs and not takes_properties:
    sys.exit(f"{args.hippynn}: this HIPPYNN's MLIAPInterface takes no atom_properties; use --outputs 0.")

device = torch.device(args.device)
gpu = device.type == "cuda"
kokkos = args.lammps == "kokkos"

energy, outputs = case.model(args.layers)
model_hash = case.parameter_hash(energy, *outputs.values())
options = {"atom_properties": dict(list(outputs.items())[: args.outputs])} if args.outputs else {}
built = MLIAPInterface(energy, case.ELEMENTS, model_device=device, **options)
saved = io.BytesIO()
torch.save(built, saved)
saved.seek(0)
unified = torch.load(saved, weights_only=False)  # On model_device, in either HIPPYNN.
del built


def synchronize():
    if gpu:
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


timing = {"seconds": 0.0, "calls": 0}
counter = None
compute_forces = unified.compute_forces


def timed(data):
    start = time.perf_counter()
    if counter is None:
        compute_forces(data)
    else:
        with counter:
            compute_forces(data)
    timing["seconds"] += time.perf_counter() - start
    timing["calls"] += 1


unified.compute_forces = timed

atoms = case.structure(args.atoms, periodic=True)
lmp = case.start_lammps(kokkos, gpu, comm=None)
case.load(lmp, unified, kokkos)
ghost_neighbors = args.layers > 1 and not kokkos  # Periodic: ghost atoms need their neighbors without KOKKOS.
lmp.commands_list([
    *case.setup_commands(atoms, 1, ghost_neighbors, args.layers * 2 * float(unified.rcutfac) + case.SKIN),
    "velocity all create 0.0 1", "fix integrate all nve", "timestep 0.00005", "thermo 0",
])
if args.check_file:
    import numpy as np

    lmp.command("run 0 post no")
    forces = np.ctypeslib.as_array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3)  # In atom-ID order.
    ids = np.array(lmp.numpy.extract_atom("id")[: lmp.extract_global("nlocal")])
    order = np.argsort(ids)
    values = getattr(unified, "atom_property_values", {})
    np.savez_compressed(args.check_file, pe=lmp.get_thermo("pe"), forces=forces,
                        **{f"output_{name}": value.cpu().numpy().reshape(len(ids), -1)[order]
                           for name, value in values.items()})

lmp.command(f"run {args.warmup} post no")
pe_start = lmp.get_thermo("pe")

blocks, hippynn_blocks, calls = [], [], 0
for _ in range(args.repeats):
    synchronize()
    timing.update(seconds=0.0, calls=0)
    start = time.perf_counter()
    lmp.command(f"run {args.steps} pre no post no")  # pre no: no setup, so no extra force evaluation
    synchronize()
    blocks.append(1e3 * (time.perf_counter() - start) / args.steps)
    hippynn_blocks.append(1e3 * timing["seconds"] / max(timing["calls"], 1))
    calls += timing["calls"]
pe_end = lmp.get_thermo("pe")

counter = case.SyncCounter()
cuda_warnings = None
if gpu:
    try:
        torch.cuda.set_sync_debug_mode("warn")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            lmp.command("run 1 pre no post no")
        cuda_warnings = {}
        for w in caught:
            if "synchroniz" in str(w.message):
                path = w.filename.replace("\\", "/")
                where = ("interface" if "/lammps_interface/" in path else "model") if "/hippynn/" in path else "other"
                cuda_warnings[where] = cuda_warnings.get(where, 0) + 1
    finally:
        torch.cuda.set_sync_debug_mode(0)
else:
    lmp.command("run 1 pre no post no")

commit = subprocess.run(["git", "-C", args.hippynn, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
print(json.dumps({
    "label": args.label, "hippynn_commit": commit.stdout.strip() or None,
    "case": {k: v for k, v in vars(args).items() if k not in ("hippynn", "label")},
    "lammps": lmp.version(), "torch": torch.__version__, "hip": torch.version.hip,
    "gpu": torch.cuda.get_device_name() if gpu else None,
    "kernels": custom_kernels.CUSTOM_KERNELS_ACTIVE, "dtype": str(unified.compute_dtype),
    "model_hash": model_hash, "ghost_neighbor_list": ghost_neighbors,
    "pe_start": pe_start, "pe_end": pe_end, "check_file": args.check_file,
    "ms_per_step": blocks, "median_ms_per_step": statistics.median(blocks),
    "hippynn_ms_per_step": hippynn_blocks, "median_hippynn_ms_per_step": statistics.median(hippynn_blocks),
    "evaluations_per_step": calls / (args.steps * args.repeats),
    "torch_syncs": dict(sorted(counter.counts.items())), "cuda_sync_warnings": cuda_warnings,
}), flush=True)
case.stop_lammps(lmp, kokkos, mpi_loaded="mpi4py.MPI" in sys.modules)
