"""Validate HIPPYNN's ML-IAP Unified interface in real LAMMPS against HIPPYNN's own predictions.

Hardware validation for the fork's integration/mliap-upstream branch only; not part of any upstream PR. Correctness
only: benchmark_mliap.py measures time and synchronization. One case per invocation, so it runs under mpirun;
run_matrix.sh enumerates the cases. Needs HIPPYNN, LAMMPS (with ML-IAP and PYTHON; KOKKOS for --lammps kokkos),
ASE, and mpi4py for several ranks.

A seeded random HIPNN model (1-3 interaction layers) with an energy and three per-atom outputs (charges and two
feature layers) runs in LAMMPS through MLIAPInterface. The reference is HIPPYNN's ASE calculator on the same atoms
in model units, converted to eV and Angstrom, and computed before the interface exists: the interface shares the
model's modules and moves them to --device. Compared: total energy, forces, and the per-atom outputs as the
atom_property_callback receives them, gathered by atom ID across ranks.

    python validate_mliap.py --hippynn <checkout> --device cuda --lammps kokkos --layers 2 \\
        --structure periodic --units nm-hartree --init saved
    mpirun -np 4 python validate_mliap.py ...   # needs mpi4py and an MPI LAMMPS

Periodic cases must have interacting pairs across the boundaries, and 4 ranks must leave at least one without local
atoms. Every value, reference included, must be finite. Every rank checks that the requested custom kernel ran, that
the callback received every evaluation with local atoms, and on a GPU that KOKKOS data is device-resident and that
memory stays flat over repeated evaluations.

Each case prints one JSON line on rank 0 and exits with 0 for PASS, 1 for FAIL. "ghost_neighbor_list" marks plain
ML-IAP with a multilayer model and ghost atoms (EXISTS 1 and a comm_modify cutoff over all layers): its forces
depend on LAMMPS applying the pair forces centred on ghost atoms, so a failure there needs a look at those forces
before it is attributed. Set HIPPYNN_USE_CUSTOM_KERNELS to pick the kernels.
"""
import argparse
import io
import json
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--hippynn", required=True, help="hippynn checkout to test")
parser.add_argument("--device", default="cuda", help="model_device: cuda or cpu")
parser.add_argument("--lammps", choices=["plain", "kokkos"], default="plain")
parser.add_argument("--layers", type=int, default=2)
parser.add_argument("--structure", choices=["periodic", "open"], default="periodic")
parser.add_argument("--units", choices=["none", "nm-hartree"], default="none")
parser.add_argument("--init", choices=["direct", "saved"], default="direct")
parser.add_argument("--atoms", type=int, default=120)
parser.add_argument("--repeats", type=int, default=200, help="evaluations for the GPU memory check")
args = parser.parse_args()
sys.path.insert(0, args.hippynn)

import numpy as np
import torch
import ase.neighborlist
import ase.units

try:
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
except ImportError:
    MPI, comm = None, None
rank = comm.Get_rank() if comm else 0
ranks = comm.Get_size() if comm else 1

from hippynn import custom_kernels
from hippynn.custom_kernels.registry import MessagePassingKernels
from hippynn.interfaces.ase_interface import HippynnCalculator
from hippynn.interfaces.lammps_interface import MLIAPInterface

import mliap_case as case

LENGTH, ENERGY = {"none": (1.0, 1.0), "nm-hartree": (ase.units.nm, ase.units.Ha)}[args.units]

energy, outputs = case.model(args.layers, LENGTH)
atoms = case.structure(args.atoms, args.structure == "periodic")
_, _, shifts = ase.neighborlist.neighbor_list("ijS", atoms, case.CUTOFF)
crossing_pairs = int(np.any(shifts != 0, axis=1).sum())  # interacting pairs that cross a periodic boundary

# Reference: HIPPYNN's ASE calculator in model units, on the CPU, before the interface moves the shared model.
model_atoms = atoms.copy()
model_atoms.set_cell(atoms.cell / LENGTH, scale_atoms=True)
calc = HippynnCalculator(energy, extra_properties=outputs, en_unit=1.0, dist_unit=1.0)
model_atoms.calc = calc
ref_energy = model_atoms.get_potential_energy() * ENERGY
ref_forces = model_atoms.get_forces() * ENERGY / LENGTH
ref_outputs = {name: np.asarray(calc.results[name]).reshape(len(atoms), -1) for name in outputs}

unified = MLIAPInterface(energy, case.ELEMENTS, model_device=torch.device(args.device),
                         energy_unit=None if args.units == "none" else ENERGY,
                         distance_unit=None if args.units == "none" else LENGTH, atom_properties=outputs)
if args.init == "saved":
    buffer = io.BytesIO()
    torch.save(unified, buffer)
    buffer.seek(0)
    unified = torch.load(buffer, weights_only=False)

# Per-rank record of what happened, judged on rank 0. The checks synchronize freely: nothing here is timed.
seen = {"rank": rank, "evaluations": 0, "with_local_atoms": 0, "callbacks": 0, "callback_errors": [],
        "data_device": set(), "kernel_calls": 0}
compute_forces = unified.compute_forces
last_callback = {}


def instrumented(data):
    seen["evaluations"] += 1
    seen["with_local_atoms"] += data.nlistatoms > 0
    if data.ntotal > 0:
        seen["data_device"].add(torch.as_tensor(data.elems).device.type)
    compute_forces(data)


def callback(values, data):
    seen["callbacks"] += 1
    if values is not unified.atom_property_values or list(values) != list(outputs):
        seen["callback_errors"].append(f"callback got {list(values)}, not the interface's {list(outputs)}")
    for name, value in values.items():
        if value.shape[0] != data.nlistatoms or not bool(torch.isfinite(value).all()):
            seen["callback_errors"].append(f"{name}: shape {tuple(value.shape)}, finite {bool(torch.isfinite(value).all())}")
    last_callback.clear()
    last_callback.update({name: value.cpu().numpy().reshape(data.nlistatoms, -1) for name, value in values.items()})


unified.compute_forces = instrumented
unified.atom_property_callback = callback

requested_kernel = os.environ.get("HIPPYNN_USE_CUSTOM_KERNELS")
envsum = custom_kernels.envsum
kernel_bound = None
if requested_kernel and requested_kernel.lower() not in ("auto", "true", "false"):
    kernel_bound = envsum is MessagePassingKernels.get_implementation(requested_kernel).envsum


def counted_envsum(*inputs):
    seen["kernel_calls"] += 1
    return envsum(*inputs)


custom_kernels.envsum = counted_envsum  # The interaction layers look custom_kernels.envsum up at each call.

gpu = torch.device(args.device).type == "cuda"
kokkos = args.lammps == "kokkos"
lmp = case.start_lammps(kokkos, gpu, comm)
case.load(lmp, unified, kokkos)
ghosts = args.structure == "periodic" or ranks > 1
ghost_neighbors = ghosts and args.layers > 1 and not kokkos  # KOKKOS exchanges ghost features instead.
lmp.commands_list(case.setup_commands(atoms, ranks, ghost_neighbors,
                                      args.layers * 2 * float(unified.rcutfac) + case.SKIN))
lmp.command("run 0 post no")

energy_lammps = lmp.get_thermo("pe")
forces_lammps = np.ctypeslib.as_array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3)
nlocal = lmp.extract_global("nlocal")
ids = np.array(lmp.numpy.extract_atom("id")[:nlocal])
seen["local_atoms"] = int(nlocal)
local_outputs = (ids, dict(last_callback))

if gpu:
    for _ in range(10):
        lmp.command("run 0 post no")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    for _ in range(args.repeats):
        lmp.command("run 0 post no")
    torch.cuda.synchronize()
    seen["memory"] = {"before": before, "after": torch.cuda.memory_allocated(),
                      "peak": torch.cuda.max_memory_allocated()}

seen["data_device"] = sorted(seen["data_device"])
per_rank = comm.gather(seen, root=0) if comm else [seen]
gathered = comm.gather(local_outputs, root=0) if comm else [local_outputs]

status = None
if rank == 0:
    errors = []

    def close(name, value, reference):
        """Record an error unless both are finite and value matches reference to float32 precision."""
        value, reference = np.asarray(value, dtype=float), np.asarray(reference, dtype=float)
        if not np.isfinite(reference).all():
            errors.append(f"the reference {name} is not finite")
            return None
        if not np.isfinite(value).all():
            errors.append(f"{name} is not finite")
            return None
        error = float(np.abs(value - reference).max())
        if error > 1e-4 * max(1.0, float(np.abs(reference).max())):
            errors.append(f"{name}: max error {error:.2e}")
        return error

    d_energy = close("energy", energy_lammps, ref_energy)
    d_forces = close("forces", forces_lammps, ref_forces)
    d_outputs = {}
    for name in outputs:
        values = np.full_like(ref_outputs[name], np.nan)
        for rank_ids, rank_values in gathered:
            if len(rank_ids):
                values[rank_ids - 1] = rank_values[name]
        d_outputs[name] = close(f"{name} from the callback", values, ref_outputs[name])

    if args.structure == "periodic" and crossing_pairs == 0:
        errors.append("no interacting pair crosses a periodic boundary")
    atoms_per_rank = [r["local_atoms"] for r in per_rank]
    if sum(atoms_per_rank) != len(atoms):
        errors.append(f"ranks own {sum(atoms_per_rank)} atoms, not {len(atoms)}")
    if ranks > 1 and 0 not in atoms_per_rank:
        errors.append(f"no rank is without local atoms: {atoms_per_rank}")
    for r in per_rank:
        where = f"rank {r['rank']}"
        if r["callbacks"] != r["with_local_atoms"]:
            errors.append(f"{where}: {r['callbacks']} callbacks for {r['with_local_atoms']} evaluations with atoms")
        errors.extend(f"{where}: {e}" for e in r["callback_errors"][:3])
        if r["with_local_atoms"] and not r["kernel_calls"]:
            errors.append(f"{where}: custom_kernels.envsum never ran")
        if kokkos and gpu and (r["data_device"] or r["with_local_atoms"]) and r["data_device"] != ["cuda"]:
            errors.append(f"{where}: KOKKOS data was on {r['data_device']}, not the GPU")
        memory = r.get("memory")
        if memory and memory["after"] != memory["before"]:
            errors.append(f"{where}: GPU memory went from {memory['before']} to {memory['after']} bytes")
    if kernel_bound is False:
        errors.append(f"envsum isn't the {requested_kernel} implementation")

    status = "FAIL" if errors else "PASS"
    print(json.dumps({
        "status": status, "errors": errors,
        "case": {k: v for k, v in vars(args).items() if k != "hippynn"}, "ranks": ranks,
        "ghost_neighbor_list": ghost_neighbors, "crossing_pairs": crossing_pairs, "atoms_per_rank": atoms_per_rank,
        "lammps": lmp.version(), "torch": torch.__version__, "hip": torch.version.hip,
        "kernels": {"requested": requested_kernel, "active": custom_kernels.CUSTOM_KERNELS_ACTIVE,
                    "envsum_is_requested": kernel_bound},
        "dE": d_energy, "dF": d_forces, "d_outputs": d_outputs, "per_rank": per_rank,
    }), flush=True)
status = comm.bcast(status, root=0) if comm else status
case.stop_lammps(lmp, kokkos, MPI is not None)
sys.exit(0 if status == "PASS" else 1)
