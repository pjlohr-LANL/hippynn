"""Shared pieces of the ML-IAP validation and benchmark scripts: model, structure, LAMMPS setup, sync counter.

Hardware validation for the fork's integration/mliap-upstream branch only; not part of any upstream PR.
"""
import collections
import traceback

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

SPECIES, ELEMENTS = [0, 8, 1], ["O", "H"]
CUTOFF = 3.0  # Angstrom, the model's interaction cutoff
SPACING = 2.2  # Angstrom between lattice sites, below the cutoff; each site is jittered by up to 0.3 per axis
SKIN = 1.0  # Angstrom


def model(layers, length=1.0):
    """A seeded random HIPNN with an energy and three per-atom outputs; ``length`` is its distance unit in Angstrom.

    The outputs are the charges, the last feature layer and the first one. Their nodes don't change the network, so
    interfaces with any subset of them evaluate the same model.
    """
    from hippynn.graphs import inputs, networks, targets

    torch.manual_seed(0)
    species = inputs.SpeciesNode(db_name="Z")
    positions = inputs.PositionsNode(db_name="R")
    network = networks.Hipnn("HIPNN", (species, positions), module_kwargs=dict(
        possible_species=SPECIES, n_features=8, n_sensitivities=8, dist_soft_min=0.8 / length,
        dist_soft_max=2.6 / length, dist_hard_max=CUTOFF / length, n_interaction_layers=layers, n_atom_layers=1,
        sensitivity_type="inverse", resnet=True))
    charges = targets.HChargeNode("Q", network)
    outputs = {"charges": charges.atom_charges, "features": network.feature_nodes[-1],
               "first_features": network.feature_nodes[0]}
    return targets.HEnergyNode("E", network), outputs


def parameter_hash(*nodes):
    """A fingerprint of the weights of the modules behind ``nodes``, equal across HIPPYNN versions for equal weights."""
    import hashlib

    modules, seen, stack = {}, set(), list(nodes)
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        module = getattr(node, "torch_module", None)
        if isinstance(module, torch.nn.Module):
            modules[node.name] = module
        stack.extend(getattr(node, "parents", ()))
    digest = hashlib.sha256()
    for name in sorted(modules):
        for key, value in sorted(modules[name].state_dict().items()):
            digest.update(f"{name}.{key}".encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()[:16]


def sites_per_edge(n):
    """Even, at least 8 (a box wider than 3 interaction layers' reach), with room for n atoms in the low-x half."""
    sites = 8
    while (sites // 2) * sites * sites < n:
        sites += 2
    return sites


def structure(n, periodic):
    """n atoms, a third O, on a jittered cubic lattice in the low-x half of a box of whole lattice spacings.

    The lattice continues across the periodic boundaries, so periodic structures have interacting pairs across them,
    and 4 ranks along x leave the upper 2 without local atoms.
    """
    import ase

    sites = sites_per_edge(n)
    box = SPACING * sites
    rng = np.random.default_rng(0)
    axis = SPACING * (np.arange(sites) + 0.5)
    grid = np.array([(x, y, z) for x in axis[: sites // 2] for y in axis for z in axis])
    positions = grid[rng.permutation(len(grid))[:n]] + rng.uniform(-0.3, 0.3, (n, 3))
    symbols = ["O" if i % 3 == 0 else "H" for i in range(n)]
    return ase.Atoms(symbols, positions=positions, cell=[box] * 3, pbc=periodic)


def start_lammps(kokkos, gpu, comm):
    from lammps import lammps

    cmdargs = ["-log", "none", "-screen", "none", "-nocite"]
    if kokkos:
        cmdargs += ["-k", "on", *(["g", "1"] if gpu else ["t", "1"]), "-sf", "kk",
                    "-pk", "kokkos", "neigh", "half", "newton", "on", *(["gpu/aware", "off"] if gpu else [])]
    return lammps(cmdargs=cmdargs, comm=comm) if comm else lammps(cmdargs=cmdargs)


def load(lmp, unified, kokkos):
    from lammps import mliap

    (mliap.activate_mliappy_kokkos if kokkos else mliap.activate_mliappy)(lmp)
    (mliap.load_unified_kokkos if kokkos else mliap.load_unified)(unified)


def setup_commands(atoms, ranks, ghost_neighbors, comm_cutoff):
    box = atoms.cell[0, 0]
    return [
        "units metal", "atom_style atomic", "atom_modify map array",
        f"boundary {'p p p' if atoms.pbc.all() else 'f f f'}",
        *([f"processors {ranks} 1 1"] if ranks > 1 else []),
        f"region box block 0 {box} 0 {box} 0 {box}", "create_box 2 box",
        *(f"create_atoms {ELEMENTS.index(s) + 1} single {x} {y} {z}"
          for s, (x, y, z) in zip(atoms.get_chemical_symbols(), atoms.positions)),
        "mass 1 15.999", "mass 2 1.008",
        f"pair_style mliap unified EXISTS {int(ghost_neighbors)}", "pair_coeff * * O H",
        f"neighbor {SKIN} bin",
        *([f"comm_modify cutoff {comm_cutoff}"] if ghost_neighbors else []),
        "thermo_style custom pe",
    ]


def stop_lammps(lmp, kokkos, mpi_loaded):
    lmp.close()
    if kokkos:
        lmp.lib.lammps_kokkos_finalize()  # Without it, KOKKOS crashes the process at exit.
    if not mpi_loaded:
        lmp.lib.lammps_mpi_finalize()  # mpi4py finalizes MPI itself when it is loaded.


class SyncCounter(TorchDispatchMode):
    """Counts the torch operations that make the host wait for an accelerator, by where they come from.

    Kinds: "scalar read" (``.item()``, ``int()``, ``bool()`` and slicing with a device tensor), "data-dependent
    shape" (``nonzero`` and the like) and "to host" (a copy from an accelerator to the CPU). "to device" copies are
    counted too: they are transfers, not waits. Origins: "interface" (HIPPYNN's LAMMPS interface), "model" (the rest
    of HIPPYNN) and "other". Works on CUDA, HIP and MPS. Custom kernels outside torch operations aren't seen, nor are
    LAMMPS' own synchronizations.
    """

    aten = torch.ops.aten
    DATA_DEPENDENT = {aten.nonzero, aten.unique_consecutive, aten._unique2, aten.masked_select,
                      aten.repeat_interleave}

    def __init__(self):
        super().__init__()
        self.counts = collections.Counter()

    @staticmethod
    def origin():
        for frame in reversed(traceback.extract_stack()):
            path = frame.filename.replace("\\", "/")
            if "/hippynn/" in path and "/validation/" not in path:
                return "interface" if "/lammps_interface/" in path else "model"
        return "other"

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        tensors = [t for t in tree_flatten((args, kwargs))[0] if isinstance(t, torch.Tensor)]
        source = next((t.device for t in tensors if t.device.type != "cpu"), None)
        kind = None
        packet = func.overloadpacket
        if packet is self.aten._local_scalar_dense and source is not None:
            kind = "scalar read"
        elif packet in self.DATA_DEPENDENT and source is not None:
            kind = "data-dependent shape"
        elif packet in (self.aten._to_copy, self.aten.copy_, self.aten.scalar_tensor):
            if packet is self.aten.copy_:
                origin, destination = args[1].device, args[0].device
            elif packet is self.aten._to_copy:
                origin, destination = args[0].device, torch.device(kwargs.get("device") or args[0].device)
            else:  # A Python scalar made into a tensor on a device.
                origin, destination = torch.device("cpu"), torch.device(kwargs.get("device") or "cpu")
            if origin.type != "cpu" and destination.type == "cpu":
                kind = "to host"
            elif origin.type == "cpu" and destination.type != "cpu":
                kind = "to device"
        result = func(*args, **kwargs)
        if kind:
            self.counts[f"{self.origin()}: {kind}"] += 1
        return result
