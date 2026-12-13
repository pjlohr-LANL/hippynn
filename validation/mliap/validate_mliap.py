"""Validate HIPPYNN's ML-IAP Unified interface in real LAMMPS against HIPPYNN's own predictions.

Hardware validation for the fork's integration/mliap-upstream branch only; not part of any upstream PR. One case per
invocation, so it runs under mpirun; run_matrix.sh enumerates the cases. Standalone: HIPPYNN, LAMMPS (with ML-IAP
and PYTHON; KOKKOS for --lammps kokkos), ASE, and mpi4py for several ranks.

A seeded random HIPNN model (1-3 interaction layers) with an energy, a charge and its last feature layer as a
multichannel per-atom output runs in LAMMPS through MLIAPInterface. The reference is HIPPYNN's ASE calculator on the
same atoms in model units (the calculator's own dist_unit doesn't convert its neighbor-list cutoff), converted to eV
and Angstrom, and computed before the interface exists: the interface shares the model's modules and moves them to
--device. Compared: total energy, forces, and both per-atom outputs gathered by atom ID across ranks.

    python validate_mliap.py --hippynn <checkout> --device cuda --lammps kokkos --layers 2 \\
        --structure periodic --units nm-hartree --init saved
    mpirun -np 4 python validate_mliap.py ... --ranks-empty   # needs mpi4py and an MPI LAMMPS

Each case prints one JSON line on rank 0 with PASS or FAIL. "ghost_neighbor_list" marks plain ML-IAP with a
multilayer model and ghost atoms (EXISTS 1 and a comm_modify cutoff over all layers): its forces depend on LAMMPS
applying the pair forces centred on ghost atoms, which some LAMMPS revisions skip; a failure there belongs to the
held ghost-neighbor work, not to these branches. Set HIPPYNN_USE_CUSTOM_KERNELS to pick the kernels.

On CUDA (and ROCm, whose PyTorch device is also "cuda") the script also checks that KOKKOS hands the interface
device-resident arrays, that GPU memory stays flat over repeated evaluations, and counts device synchronizations in
one step (--sync-count). --atoms sets the system size for timing.
"""
import argparse
import io
import json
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
from hippynn.graphs import inputs, networks, targets
from hippynn.interfaces.ase_interface import HippynnCalculator
from hippynn.interfaces.lammps_interface import MLIAPInterface

SPECIES, ELEMENTS, NUMBERS = [0, 8, 1], ["O", "H"], {"O": 8, "H": 1}
SPACING = 2.2  # Angstrom between lattice sites; jittered by up to 0.3 in each direction
BOX = max(14.0, SPACING * np.ceil((2 * args.atoms) ** (1 / 3) + 1))  # Angstrom, cubic
SKIN = 1.0  # Angstrom
LENGTH, ENERGY = {"none": (1.0, 1.0), "nm-hartree": (ase.units.nm, ase.units.Ha)}[args.units]


def model(layers):
    torch.manual_seed(0)
    species = inputs.SpeciesNode(db_name="Z")
    positions = inputs.PositionsNode(db_name="R")
    network = networks.Hipnn("HIPNN", (species, positions), module_kwargs=dict(
        possible_species=SPECIES, n_features=8, n_sensitivities=8, dist_soft_min=0.8 / LENGTH,
        dist_soft_max=2.6 / LENGTH, dist_hard_max=3.0 / LENGTH, n_interaction_layers=layers, n_atom_layers=1,
        sensitivity_type="inverse", resnet=True))
    return targets.HEnergyNode("E", network), targets.HChargeNode("Q", network), network.feature_nodes[-1]


def structure(n):
    """n atoms, a third O, on jittered lattice sites in the low-x half of the box, so 4 ranks along x leave 2 empty."""
    rng = np.random.default_rng(0)
    axis = np.arange(SPACING / 2, BOX - SPACING / 2, SPACING)
    sites = np.array([(x, y, z) for x in axis[axis < BOX / 2 - SPACING / 2] for y in axis for z in axis])
    assert len(sites) >= n, "box too small"
    positions = sites[rng.permutation(len(sites))[:n]] + rng.uniform(-0.3, 0.3, (n, 3))
    symbols = ["O" if i % 3 == 0 else "H" for i in range(n)]
    return ase.Atoms(symbols, positions=positions, cell=[BOX] * 3, pbc=args.structure == "periodic")


energy, charges, features = model(args.layers)
atoms = structure(args.atoms)
outputs = {"charges": charges.atom_charges, "features": features}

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

seen = {"elems_device": set(), "callbacks": 0, "seconds": []}
compute_forces = unified.compute_forces


def instrumented(data):
    seen["elems_device"].add(torch.as_tensor(data.elems).device.type)
    start = time.perf_counter()
    compute_forces(data)
    seen["seconds"].append(time.perf_counter() - start)


unified.compute_forces = instrumented
unified.atom_property_callback = lambda values, data: seen.__setitem__("callbacks", seen["callbacks"] + 1)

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
local = {name: value.cpu().numpy().reshape(nlocal, -1) for name, value in unified.atom_property_values.items()}
gathered = comm.gather((ids, local), root=0) if comm else [(ids, local)]

memory = None
if gpu:
    for _ in range(10):
        lmp.command("run 0 post no")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    for _ in range(args.repeats):
        lmp.command("run 0 post no")
    torch.cuda.synchronize()
    memory = {"before": before, "after": torch.cuda.memory_allocated(), "peak": torch.cuda.max_memory_allocated()}

syncs = None
if gpu and args.sync_count:
    torch.cuda.set_sync_debug_mode("warn")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lmp.command("run 0 post no")
    torch.cuda.set_sync_debug_mode(0)
    syncs = sum("synchroniz" in str(w.message) for w in caught)

if rank == 0:
    errors = []
    d_energy = float(abs(energy_lammps - ref_energy))
    if d_energy > 1e-4 * max(1.0, abs(ref_energy)):
        errors.append(f"energy {energy_lammps:.6f} vs {ref_energy:.6f}")
    d_forces = float(np.abs(forces_lammps - ref_forces).max())
    if d_forces > 1e-4 * max(1.0, float(np.abs(ref_forces).max())):
        errors.append(f"max force error {d_forces:.2e}")
    d_outputs = {}
    for name in outputs:
        values = np.full_like(ref_outputs[name], np.nan)
        for rank_ids, rank_values in gathered:
            if rank_values:
                values[rank_ids - 1] = rank_values[name]
        d_outputs[name] = float(np.nanmax(np.abs(values - ref_outputs[name]))) if not np.isnan(values).any() else None
        if d_outputs[name] is None or d_outputs[name] > 1e-4 * max(1.0, float(np.abs(ref_outputs[name]).max())):
            errors.append(f"{name}: {d_outputs[name]}")
    if kokkos and gpu and seen["elems_device"] != {"cuda"}:
        errors.append(f"KOKKOS data was on {seen['elems_device']}, not the GPU")
    if memory and memory["after"] != memory["before"]:
        errors.append(f"GPU memory grew from {memory['before']} to {memory['after']} bytes")
    status = "FAIL" if errors else "PASS"
    print(json.dumps({
        "status": status, "errors": errors,
        "case": {k: v for k, v in vars(args).items() if k != "hippynn"}, "ranks": ranks,
        "ghost_neighbor_list": ghost_neighbors,
        "lammps": lmp.version(), "hip": torch.version.hip, "kernels": hippynn.custom_kernels.CUSTOM_KERNELS_ACTIVE,
        "dE": d_energy, "dF": d_forces, "d_outputs": d_outputs, "callbacks": seen["callbacks"],
        "data_device": sorted(seen["elems_device"]), "memory": memory, "syncs_per_step": syncs,
        "ms_per_step": 1e3 * float(np.median(seen["seconds"])) if seen["seconds"] else None,
    }))
lmp.close()
