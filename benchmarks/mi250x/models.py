"""Time synthetic ground and excited models on a checkout containing the selected-state API."""
import argparse
import json
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch
from hippynn import custom_kernels as ck, settings
from hippynn.custom_kernels import interaction_sums
from hippynn.custom_kernels.env.test_env import safe_synchronize
from hippynn.graphs import GraphModule, inputs, networks, targets, excited
from hippynn.layers.excited import multistate_forces


def make_model(kind, width, mode, device):
    torch.manual_seed(73)
    z, r = inputs.SpeciesNode("Z"), inputs.PositionsNode("R")
    r.requires_grad = True
    params = dict(n_features=width, n_interaction_layers=2, n_atom_layers=1, possible_species=[0, 1, 6, 8],
                  n_sensitivities=20, dist_soft_min=0.5, dist_soft_max=3., dist_hard_max=4.)
    net = getattr(networks, kind)("net", (z, r), module_kwargs=params)
    n = 1 if mode == "ground" else 4
    e = targets.HEnergyNode("E", net, module_kwargs=dict(n_target=n))
    outputs = [e.main_output]
    if mode in ("selected", "all"):
        q = targets.HChargeNode("Q", net, module_kwargs=dict(n_target=n))
        pairs = [(1, 3), (2, 3)] if mode == "selected" else None
        outputs.append(excited.NACRMultiStateNode("C", (q, r, e),
                       module_kwargs=dict(n_target=n, pairs=pairs, create_graph=False)))
    graph = GraphModule([z, r], outputs).float().to(device).eval()
    return graph, graph.get_module(net)


def make_case(kind, width, mode, spacing, batch, device, *, graph=None, grid_shape=(3, 2, 2)):
    if graph is None:
        graph, _ = make_model(kind, width, mode, device)
    grid = torch.cartesian_prod(*(torch.arange(n) for n in grid_shape)).float()
    species = torch.tensor([[6, 8, 1, 1] * (len(grid) // 4)]).repeat(batch, 1).to(device)
    xyz = spacing * grid + 0.02 * torch.randn(batch, len(grid), 3, generator=torch.Generator().manual_seed(900))
    dist = torch.cdist(xyz, xyz, compute_mode="donot_use_mm_for_euclid_dist")
    pairs = int(((dist < 4.) & (dist > 0.)).sum())
    xyz = xyz.to(device)

    def step(forward_only=False):
        if forward_only:
            with torch.no_grad():
                return graph(species, xyz.detach())
        coords = xyz.detach().requires_grad_()
        energy, *coupling = graph(species, coords)
        if mode == "ground":
            forces = -torch.autograd.grad(energy.sum(), coords)[0]
        else:
            states = None if mode == "all" else [3, 1]
            forces = multistate_forces(energy, coords, states=states, create_graph=False)
            if mode == "all":
                forces = forces[:, [3, 1]]
                coupling = [coupling[0][:, [4, 5]]]
        return tuple(t.detach() for t in (energy, forces, *coupling))

    return step, pairs


def run(a):
    torch.set_num_threads(1)
    settings.WARN_LOW_DISTANCES = False
    ck.set_custom_kernels("pytorch" if a.device == "cpu" else "auto")
    tensors = {}
    logs = []
    cases = [(k, w, 1.15) for k in ("Hipnn", "HipnnVec", "HipnnQuad", "HipHopnn") for w in (64, 150, 321)]
    cases += [("HipnnQuad", w, 3.0) for w in (64, 150, 321)]
    if a.quick:
        cases = [("HipnnQuad", 150, s) for s in (1.15, 3.0)]
    for kind, width, spacing in cases:
        modes = ["ground", "selected"]
        if kind == "HipnnQuad" and spacing == 1.15:
            modes.append("all")
        for mode in modes:
            key = f"{kind}_{width}_{spacing}_{mode}"
            step, pairs = make_case(kind, width, mode, spacing, a.batch, a.device)
            settings.INTERACTION_SCHEDULE = a.order
            ck.clear_caches()
            if a.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            samples = []
            for i in range(a.reps + 3):
                ck.utils.clear_pair_cache()
                safe_synchronize()
                start = time.perf_counter()
                outputs = step()
                safe_synchronize()
                samples.append(1000 * (time.perf_counter() - start))
            for i, t in enumerate(outputs):
                assert t.isfinite().all(), key
                tensors[key + "_" + str(i)] = t.cpu().numpy()
            timings = samples[3:]
            peak = torch.cuda.max_memory_allocated() if a.device == "cuda" else 0
            row = dict(case=key, pairs=pairs, atoms=12*a.batch, batch=a.batch, device=a.device,
                       order=a.order, chosen=[fn.__name__ for fn in interaction_sums._schedule_cache.values()],
                       first_ms=samples[0], median_ms=median(timings), samples_ms=timings, peak_allocated_bytes=peak)
            print(key, pairs, row["chosen"], round(row["median_ms"], 3), flush=True)
            logs.append(row)
            Path(a.output + ".json").write_text(json.dumps(logs, indent=2))
            np.savez(a.output + ".npz", **tensors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("device", choices=["cpu", "mps", "cuda"])
    parser.add_argument("output", help="Output prefix for JSON timings and NPZ results")
    parser.add_argument("--reps", type=int, default=7)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--order", default="auto")
    parser.add_argument("--quick", action="store_true")
    run(parser.parse_args())
