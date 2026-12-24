"""Fit one or four energy surfaces and their forces on a short synthetic bond scan."""

import argparse

import torch

from hippynn.experiment.assembly import assemble_for_training
from hippynn.graphs import inputs, loss, networks, physics, targets


NETWORKS = {"hipnn": networks.Hipnn, "vec": networks.HipnnVec, "quad": networks.HipnnQuad, "hop": networks.HipHopnn}


def dimers(n_states, dtype=torch.float32):
    """Each surface has a different equilibrium distance and spring constant."""
    distance = torch.tensor([1.1, 1.4, 1.8], dtype=dtype)
    positions = distance.new_zeros((len(distance), 3, 3))
    positions[:, 1, 0] = distance
    # Atomic number 0 marks a padding slot.
    data = {"Z": torch.tensor([[1, 8, 0]] * len(distance)), "R": positions}
    for i in range(n_states):
        stretch = distance - (1.2 + 0.1 * i)
        k = i + 1
        data[f"E{i}"] = (i + 0.5 * k * stretch.square())[:, None]
        forces = torch.zeros_like(positions)
        forces[:, 0, 0] = k * stretch
        forces[:, 1, 0] = -k * stretch
        data[f"F{i}"] = forces
    return data


def build_model(network, n_states, **network_options):
    species = inputs.SpeciesNode(db_name="Z")
    positions = inputs.PositionsNode(db_name="R")
    options = dict(possible_species=[0, 1, 8], n_features=8, n_sensitivities=6,
                   n_interaction_layers=2, n_atom_layers=2, dist_soft_min=0.7,
                   dist_soft_max=3.0, dist_hard_max=4.0)
    if network == "hop":
        options.update(l_max=3, n_max=4)
    options.update(network_options)
    shared = NETWORKS[network]("shared", (species, positions), module_kwargs=options)

    # Each head predicts one adiabatic energy. Differentiate it separately
    # so that the force for state i depends only on the energy of state i.
    total = 2e-5 * loss.l2reg(shared)
    for i in range(n_states):
        energy = targets.HEnergyNode(f"head{i}", shared).system_energy
        energy.db_name = f"E{i}"
        force = physics.GradientNode(f"force{i}", (energy, positions), sign=-1, db_name=f"F{i}")
        for node in (energy, force):
            total = total + loss.MSELoss.of_node(node) ** 0.5 + loss.MAELoss.of_node(node)
    return assemble_for_training(total, {"loss": total})


def train_step(modules, names, optimizer, data):
    """Update the shared network and all energy heads together."""
    optimizer.zero_grad(set_to_none=True)
    # Give the graph fresh coordinate leaves for every step, even when reusing a batch.
    predictions = modules.model(*(data[key].detach() for key in names["inputs"]))
    objective, = modules.loss(*predictions, *(data[key] for key in names["targets"]))
    objective.backward()  # Includes derivatives of the forces with respect to the parameters.
    optimizer.step()
    return objective.detach()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", choices=NETWORKS, default="hipnn")
    parser.add_argument("--states", type=int, choices=(1, 4), default=1)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("Use a positive number of steps.")

    torch.manual_seed(42)
    data = dimers(args.states)
    modules, names = build_model(args.network, args.states)
    optimizer = torch.optim.AdamW(modules.model.parameters(), lr=1e-3)
    for step in range(args.steps):
        value = train_step(modules, names, optimizer, data)
        print(f"Step {step + 1:3d}   loss {value.item():.6f}")


if __name__ == "__main__":
    main()
