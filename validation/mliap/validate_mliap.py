"""Validate HIPPYNN's ML-IAP Unified interface in real LAMMPS against HIPPYNN's own predictions.

Hardware validation for the fork's integration/mliap-upstream branch only; not part of any upstream PR. One case per
invocation, so it runs under mpirun; run_matrix.sh enumerates the cases. Standalone: HIPPYNN, LAMMPS (with ML-IAP
and PYTHON; KOKKOS for --lammps kokkos), ASE, and mpi4py for several ranks.

A seeded random HIPNN model (1-3 interaction layers) with an energy, a charge and its last feature layer as a
multichannel per-atom output runs in LAMMPS through MLIAPInterface. The reference is HIPPYNN's ASE calculator on the
same atoms in model units, converted to eV and Angstrom, and computed before the interface exists: the interface
shares the model's modules and moves them to --device. Compared: total energy, forces, and both per-atom outputs as
the atom_property_callback receives them, gathered by atom ID across ranks.

    python validate_mliap.py --hippynn <checkout> --device cuda --lammps kokkos --layers 2 \\
        --structure periodic --units nm-hartree --init saved
    mpirun -np 4 python validate_mliap.py ...   # needs mpi4py and an MPI LAMMPS

The atoms sit on a jittered cubic lattice that continues across the periodic boundaries, so periodic cases have
interacting pairs across them (checked), and fill the low-x half of the box, so 4 ranks along x leave 2 without
local atoms (checked). Every rank checks that values are finite, that the requested custom kernel ran, that the
callback received every evaluation with local atoms, and on a GPU that KOKKOS data is device-resident and that
memory stays flat over repeated evaluations. --sync-count counts device synchronizations in one step; --atoms sets
the system size for timing.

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
import time
import warnings

parser = argparse.ArgumentParser()
parser.add_argument("--hippynn", required=True, help="hippynn checkout to test")
parser.add_argument("--device", default="cuda", help="model_device: cuda or cpu")
parser.add_argument("--lammps", choices=["plain", "kokkos"], default="plain")
parser.add_argument("--layers", type=int, default=2)
parser.add_argument("--structure", choices=["periodic", "open"], default="periodic")
parser.add_argument("--units", choices=["none", "nm-hartree"], default="none")
parser.add_argument("--init", choices=["direct", "saved"], default="direct")
parser.add_argument("--atoms", type=int, default=120)
parser.add_argument("--repeats", type=int, default=200, help="evaluations for the memory check")
parser.add_argument("--sync-count", action="store_true")
args = parser.parse_args()
sys.path.insert(0, args.hippynn)

import numpy as np
import torch
import ase
import ase.neighborlist
import ase.units
from lammps import lammps, mliap

try:
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
except ImportError:
    MPI, comm = None, None
rank = comm.Get_rank() if comm else 0
ranks = comm.Get_size() if comm else 1

import hippynn
from hippynn import custom_kernels
from hippynn.custom_kernels.registry import MessagePassingKernels
from hippynn.graphs import inputs, networks, targets
from hippynn.interfaces.ase_interface import HippynnCalculator
from hippynn.interfaces.lammps_interface import MLIAPInterface

SPECIES, ELEMENTS = [0, 8, 1], ["O", "H"]
CUTOFF = 3.0  # Angstrom, the model's interaction cutoff
SPACING = 2.2  # Angstrom between lattice sites, below the cutoff; each site is jittered by up to 0.3 per axis
SKIN = 1.0  # Angstrom
LENGTH, ENERGY = {"none": (1.0, 1.0), "nm-hartree": (ase.units.nm, ase.units.Ha)}[args.units]


def lattice_sites_per_edge(n):
    """Even, at least 8 (a box wider than 3 interaction layers' reach), with room for n atoms in the low-x half."""
    sites = 8
    while (sites // 2) * sites * sites < n:
        sites += 2
    return sites


SITES = lattice_sites_per_edge(args.atoms)
BOX = SPACING * SITES  # Angstrom, cubic; a whole number of lattice spacings, so the lattice continues across it


def model(layers):
    torch.manual_seed(0)
    species = inputs.SpeciesNode(db_name="Z")
    positions = inputs.PositionsNode(db_name="R")
    network = networks.Hipnn("HIPNN", (species, positions), module_kwargs=dict(
        possible_species=SPECIES, n_features=8, n_sensitivities=8, dist_soft_min=0.8 / LENGTH,
        dist_soft_max=2.6 / LENGTH, dist_hard_max=CUTOFF / LENGTH, n_interaction_layers=layers, n_atom_layers=1,
        sensitivity_type="inverse", resnet=True))
    return targets.HEnergyNode("E", network), targets.HChargeNode("Q", network), network.feature_nodes[-1]


def structure(n):
    """n atoms, a third O, on jittered cubic lattice sites in the low-x half of the box."""
    rng = np.random.default_rng(0)
    axis = SPACING * (np.arange(SITES) + 0.5)
    sites = np.array([(x, y, z) for x in axis[: SITES // 2] for y in axis for z in axis])
    positions = sites[rng.permutation(len(sites))[:n]] + rng.uniform(-0.3, 0.3, (n, 3))
    symbols = ["O" if i % 3 == 0 else "H" for i in range(n)]
    return ase.Atoms(symbols, positions=positions, cell=[BOX] * 3, pbc=args.structure == "periodic")


energy, charges, features = model(args.layers)
atoms = structure(args.atoms)
outputs = {"charges": charges.atom_charges, "features": features}
_, _, shifts = ase.neighborlist.neighbor_list("ijS", atoms, CUTOFF)
crossing_pairs = int(np.any(shifts != 0, axis=1).sum())  # interacting pairs that cross a periodic boundary

# Reference: HIPPYNN's ASE calculator in model units, on the CPU, before the interface moves the shared model.
model_atoms = atoms.copy()
model_atoms.set_cell(atoms.cell / LENGTH, scale_atoms=True)
calc = HippynnCalculator(energy, extra_properties=outputs, en_unit=1.0, dist_unit=1.0)
model_atoms.calc = calc
ref_energy = model_atoms.get_potential_energy() * ENERGY
ref_forces = model_atoms.get_forces() * ENERGY / LENGTH
ref_outputs = {name: np.asarray(calc.results[name]).reshape(len(atoms), -1) for name in outputs}

unified = MLIAPInterface(energy, ELEMENTS, model_device=torch.device(args.device),
                         energy_unit=None if args.units == "none" else ENERGY,
                         distance_unit=None if args.units == "none" else LENGTH, atom_properties=outputs)
if args.init == "saved":
    buffer = io.BytesIO()
    torch.save(unified, buffer)
    buffer.seek(0)
    unified = torch.load(buffer, weights_only=False)

# Per-rank record of what happened, judged on rank 0.
seen = {"rank": rank, "evaluations": 0, "with_local_atoms": 0, "callbacks": 0, "callback_errors": [],
        "data_device": set(), "seconds": [], "kernel_calls": 0}
compute_forces = unified.compute_forces
last_callback = {}


def instrumented(data):
    seen["evaluations"] += 1
    seen["with_local_atoms"] += data.nlistatoms > 0
    seen["data_device"].add(torch.as_tensor(data.elems).device.type)
    start = time.perf_counter()
    compute_forces(data)
    seen["seconds"].append(time.perf_counter() - start)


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
cmdargs = ["-log", "none", "-screen", "none", "-nocite"]
if kokkos:
    cmdargs += ["-k", "on", *(["g", "1"] if gpu else ["t", "1"]), "-sf", "kk",
                "-pk", "kokkos", "neigh", "half", "newton", "on", *(["gpu/aware", "off"] if gpu else [])]
lmp = lammps(cmdargs=cmdargs, comm=comm) if comm else lammps(cmdargs=cmdargs)
(mliap.activate_mliappy_kokkos if kokkos else mliap.activate_mliappy)(lmp)
(mliap.load_unified_kokkos if kokkos else mliap.load_unified)(unified)

ghosts = args.structure == "periodic" or ranks > 1
ghost_neighbors = ghosts and args.layers > 1 and not kokkos  # KOKKOS exchanges ghost features instead.
cutoff = 2 * float(unified.rcutfac)
lmp.commands_list([
    "units metal", "atom_style atomic", "atom_modify map array",
    f"boundary {'p p p' if args.structure == 'periodic' else 'f f f'}",
    *([f"processors {ranks} 1 1"] if ranks > 1 else []),
    f"region box block 0 {BOX} 0 {BOX} 0 {BOX}", "create_box 2 box",
    *(f"create_atoms {ELEMENTS.index(s) + 1} single {x} {y} {z}"
      for s, (x, y, z) in zip(atoms.get_chemical_symbols(), atoms.positions)),
    "mass 1 15.999", "mass 2 1.008",
    f"pair_style mliap unified EXISTS {int(ghost_neighbors)}", "pair_coeff * * O H",
    f"neighbor {SKIN} bin",
    *([f"comm_modify cutoff {args.layers * cutoff + SKIN}"] if ghost_neighbors else []),
    "thermo_style custom pe",
])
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

if gpu and args.sync_count:
    torch.cuda.set_sync_debug_mode("warn")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lmp.command("run 0 post no")
    torch.cuda.set_sync_debug_mode(0)
    seen["syncs_per_step"] = sum("synchroniz" in str(w.message) for w in caught)

seen["data_device"] = sorted(seen["data_device"])
seen["ms_per_step"] = 1e3 * float(np.median(seen["seconds"])) if seen["seconds"] else None
del seen["seconds"]
per_rank = comm.gather(seen, root=0) if comm else [seen]
gathered = comm.gather(local_outputs, root=0) if comm else [local_outputs]

status = None
if rank == 0:
    errors = []

    def close(name, value, reference):
        """Record an error unless value is finite and matches reference to float32 precision; return the error."""
        value, reference = np.asarray(value, dtype=float), np.asarray(reference, dtype=float)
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
        if kokkos and gpu and r["data_device"] != ["cuda"]:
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
lmp.close()
if kokkos:
    lmp.lib.lammps_kokkos_finalize()  # Without it, KOKKOS crashes the process at exit.
if MPI is None:
    lmp.lib.lammps_mpi_finalize()  # mpi4py finalizes MPI itself when it is loaded.
sys.exit(0 if status == "PASS" else 1)
