"""One isolated FP64 run, launched by validate_pr3.py."""
from collections import defaultdict
import itertools
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from validate_pr3 import arguments


def load_inputs(args, coords, species, velocities=None):
    def array(path):
        return np.load(path, allow_pickle=False, mmap_mode="r")

    def batch(values):
        values = np.array(values[args.start:args.start + args.count])
        if len(values) != args.count or not np.isfinite(values).all():
            raise ValueError("Missing or nonfinite initial conditions")
        return torch.as_tensor(values, device=args.device)

    xyz = batch(array(coords)).double()
    z = array(species)
    if z.ndim == 1:
        z = torch.tensor(z, device=args.device).repeat(args.count, 1)
    else:
        z = batch(z)
    if z.ndim != 2 or xyz.shape != (*z.shape, 3) or not torch.equal(z, z.long()):
        raise ValueError("Expected matching atomic numbers and (batch, atoms, 3) coordinates")
    if velocities is None:
        return z.long(), xyz
    v = batch(array(velocities)).double()
    if v.shape != xyz.shape:
        raise ValueError("Velocity and coordinate shapes differ")
    return z.long(), xyz, v


def charge_check(args, selected):
    """Use a separate charge head. The composed predictor has a direct vector head."""
    from hippynn.experiment import load_model_from_active_directory
    from hippynn.graphs import GraphModule, excited, inputs
    from hippynn.tools import active_directory

    z, xyz = load_inputs(args, args.charge_coords or args.coords, args.charge_species or args.species)
    with active_directory(str(args.charge_model)):
        saved = load_model_from_active_directory(map_location="cpu")
    node, = (n for n in saved.forward_output_list if isinstance(n, excited.NACRMultiStateNode))
    species, = (n for n in saved.input_nodes if isinstance(n, inputs.SpeciesNode))
    charges, positions, energies = node.parents
    n = saved.get_module(node).n_target
    if n < 3:
        raise ValueError("Need three or more matching charge and energy columns")
    pairs = [(n - 2, n - 1), (0, 1)]
    if selected:
        node = excited.NACRMultiStateNode("Selected", (charges, positions, energies),
                                         module_kwargs=dict(n_target=n, pairs=pairs, create_graph=False))
    model = GraphModule([species, positions], [energies, node]).double().to(args.device).eval()
    energy, coupling = model(z, xyz.requires_grad_())
    if not selected:
        all_pairs = list(itertools.combinations(range(n), 2))
        coupling = coupling[:, [all_pairs.index(pair) for pair in pairs]]
    if coupling.shape != (args.count, len(pairs), xyz.shape[1] * 3):
        raise ValueError("Unexpected charge-based coupling shape")
    return dict(charge_energies=energy, charge_couplings=coupling)


def trial(args, selected):
    from seqm.api import Constants, Molecule
    from hippynn_fssh_composed import ComposedSurfaceHopping

    z, xyz, velocity = load_inputs(args, args.coords, args.species, args.velocities)
    dev = args.device
    torch.manual_seed(args.seed)
    mol = Molecule(Constants().to(dev), dict(method="AM1", scf_eps=1., scf_converger=[-1]), xyz, z).to(dev)
    mol.velocities = velocity.clone()
    output = {"molid": list(range(args.count)), "prefix": "trial", "print every": 0, "xyz": 0, "checkpoint every": 0}
    dyn = ComposedSurfaceHopping(str(args.model_a), str(args.model_b), (0, 1, 2, 3), 3, 0.1, 300., output, dev).to(dev)
    pred = dyn.predictor._cp.predA
    if pred._derive_forces != selected or pred.force_states != [1, 2, 3]:
        raise RuntimeError("Expected saved force nodes upstream and selected S1-S3 energy gradients on PR #3")
    print("Force path:", "selected S1-S3" if selected else "saved force nodes", flush=True)
    history = defaultdict(list)

    def record(**values):
        for key, value in values.items():
            history[key].append(value.detach().clone())

    predict = dyn.predictor.predict_tensor

    def observe_prediction(*a, **kw):
        data = predict(*a, **kw)
        if any(f.device != xyz.device or f.dtype != xyz.dtype for f in data["F"].values()):
            raise RuntimeError("Expected FP64 forces on the requested device")
        record(energies=torch.stack(list(data["sE"].values())),
               forces=torch.stack(list(data["F"].values())),
               signed_gaps=torch.stack(list(data["gap_pair"].values())),
               scaled_couplings=torch.stack(list(data["dENACR"].values())))
        return data

    step = dyn._do_integrator_step

    def observe_step(i, molecule, *a, **kw):
        result = step(i, molecule, *a, **kw)
        record(coordinates=mol.coordinates, velocities=mol.velocities, active_force=mol.force,
               states=dyn._active_states, amplitudes=dyn._coeffs_complex(), nac_dot=mol.nac_dot,
               phase_matched=torch.stack(list(mol.nac.values())))
        return result

    dyn.predictor.predict_tensor = observe_prediction
    dyn._do_integrator_step = observe_step
    dyn.run(mol, args.steps, reuse_P=False, remove_com=None, seed=args.seed)
    if len(history["states"]) != args.steps or len(history["forces"]) < args.steps + 1 or dyn._terminated_mask.any():
        raise RuntimeError("Incomplete trajectory or early termination. Inspect the private PySEQM log.")
    result = {key: torch.stack(values) for key, values in history.items()}
    events = [(e.step, e.mol_index, e.from_state, e.to_state, e.accepted) for e in dyn.hop_log]
    result["events"] = torch.tensor(events, dtype=torch.long).reshape(-1, 5)
    if args.charge_model:
        result.update(charge_check(args, selected))
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    options = arguments(sys.argv[2:])
    for field, value in vars(options).items():
        if isinstance(value, Path):
            setattr(options, field, value.resolve())
    os.chdir(root)
    import hippynn
    if Path(hippynn.__file__).resolve().parent != root / "hippynn":
        raise RuntimeError("Wrong HIPPYNN import")
    torch.set_num_threads(1)
    info = dict(torch=str(torch.__version__), device=options.device, precision="float64")
    if options.device == "cuda":
        from check_device import identify
        info.update(identify(torch), rocm=torch.version.hip, cuda=torch.version.cuda)
    Path("device.json").write_text(json.dumps(info))
    trace = trial(options, root.name == "selected")
    np.savez("trace.npz", **{key: value.detach().cpu().numpy() for key, value in trace.items()})
