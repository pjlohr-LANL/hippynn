"""Time HIPPYNN's ML-IAP Unified interface in LAMMPS and count its host-device synchronizations.

Hardware validation for the fork's integration/mliap-upstream branch only; not part of any upstream PR. Separate from
validate_mliap.py: nothing here checks results, and no callback runs, so the timed steps are what production runs.
One case per invocation, on one rank:

    python benchmark_mliap.py --hippynn <checkout> --device cuda --lammps kokkos --atoms 6000 --outputs 3

The model (2 interaction layers) is the same for every --outputs: 0, 1 or 3 per-atom outputs (charges and two
feature layers) only add atom properties to the interface. The structure is periodic.

Timing: NVE dynamics with a tiny timestep. After --warmup steps, the device is synchronized, --steps steps run with
"pre no" (no setup, so no extra force evaluation), and the device is synchronized again; nothing synchronizes in
between. "ms_per_step" is that wall time per step;
"hippynn_ms_per_step" is the time spent in compute_forces, which ends with the energy's transfer to LAMMPS, so it
covers its device work; "lammps_ms_per_step" is the rest.

Synchronizations: one more step, after the timing, under two counters.
- "torch_syncs": mliap_case.SyncCounter, the torch operations that make the host wait (scalar reads, data-dependent
  shapes, copies to the host) and copies to the device, by origin: HIPPYNN's LAMMPS interface or the rest of HIPPYNN
  (the model). Works on CUDA, HIP and MPS.
- "cuda_sync_warnings" (CUDA and HIP): torch.cuda.set_sync_debug_mode's warnings over the whole step, by origin.
LAMMPS's own synchronizations (KOKKOS fences) are invisible to torch; they are part of lammps_ms_per_step.
"""
import argparse
import json
import sys
import time
import warnings

parser = argparse.ArgumentParser()
parser.add_argument("--hippynn", required=True, help="hippynn checkout to test")
parser.add_argument("--device", default="cuda", help="model_device: cuda or cpu")
parser.add_argument("--lammps", choices=["plain", "kokkos"], default="kokkos")
parser.add_argument("--atoms", type=int, default=120)
parser.add_argument("--outputs", type=int, choices=[0, 1, 3], default=0)
parser.add_argument("--layers", type=int, default=2)
parser.add_argument("--warmup", type=int, default=20)
parser.add_argument("--steps", type=int, default=100)
args = parser.parse_args()
sys.path.insert(0, args.hippynn)

import torch

from hippynn import custom_kernels
from hippynn.interfaces.lammps_interface import MLIAPInterface

import mliap_case as case

energy, outputs = case.model(args.layers)
properties = dict(list(outputs.items())[: args.outputs])
atoms = case.structure(args.atoms, periodic=True)
unified = MLIAPInterface(energy, case.ELEMENTS, model_device=torch.device(args.device), atom_properties=properties)

device = torch.device(args.device)
gpu = device.type == "cuda"
kokkos = args.lammps == "kokkos"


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

lmp = case.start_lammps(kokkos, gpu, comm=None)
case.load(lmp, unified, kokkos)
ghost_neighbors = args.layers > 1 and not kokkos  # Periodic: ghost atoms need their neighbors without KOKKOS.
lmp.commands_list([
    *case.setup_commands(atoms, 1, ghost_neighbors, args.layers * 2 * float(unified.rcutfac) + case.SKIN),
    "velocity all create 0.0 1", "fix integrate all nve", "timestep 0.00005", "thermo 0",
])
lmp.command(f"run {args.warmup} post no")

synchronize()
timing.update(seconds=0.0, calls=0)
start = time.perf_counter()
lmp.command(f"run {args.steps} pre no post no")  # pre no: no setup, so no extra force evaluation
synchronize()
total = time.perf_counter() - start
hippynn_seconds, calls = timing["seconds"], timing["calls"]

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

print(json.dumps({
    "case": {k: v for k, v in vars(args).items() if k != "hippynn"},
    "lammps": lmp.version(), "torch": torch.__version__, "hip": torch.version.hip,
    "kernels": custom_kernels.CUSTOM_KERNELS_ACTIVE, "ghost_neighbor_list": ghost_neighbors,
    "ms_per_step": 1e3 * total / args.steps,
    "hippynn_ms_per_step": 1e3 * hippynn_seconds / max(calls, 1),
    "lammps_ms_per_step": 1e3 * (total - hippynn_seconds) / args.steps,
    "evaluations_per_step": calls / args.steps,
    "torch_syncs": dict(sorted(counter.counts.items())), "cuda_sync_warnings": cuda_warnings,
}), flush=True)
case.stop_lammps(lmp, kokkos, mpi_loaded="mpi4py.MPI" in sys.modules)
