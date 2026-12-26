"""
Train a model to the energies and forces of several electronic states,
then run molecular dynamics on one of these states.

The dataset used in this example can be found at https://doi.org/10.7910/DVN/HCL8EK:
Khanna, A. Replication Data for: Machine Learning for Non Adiabatic Excited State Molecular Dynamics (2026).

This script assumes that these arrays for the enol form of acetylacetone are placed in
../../datasets/acetylacetone_enol/ relative to this script:

- the training data acn_Z.npy, acn_R.npy, acn_sE0.npy, ..., acn_sE3.npy and acn_F0.npy, ..., acn_F3.npy
- the initial conditions enol1ps_Z.npy, enol1ps_R0.npy and enol1ps_V0.npy

The dynamics are adiabatic: they stay on the chosen state, without hops to other states.
"""

import ase
import numpy as np
import torch
from ase import units
from ase.md.verlet import VelocityVerlet as ASEVelocityVerlet

import hippynn
from hippynn.experiment import SetupParams, assemble_for_training, setup_and_train
from hippynn.experiment.checkpoints import load_model_from_active_directory
from hippynn.graphs import excited, inputs, loss, networks, physics, targets
from hippynn.graphs.predictor import Predictor
from hippynn.interfaces.ase_interface import HippynnCalculator
from hippynn.molecular_dynamics.md import MolecularDynamics, NullUpdater, Variable, VelocityVerlet
from hippynn.pretraining import hierarchical_energy_initialization

torch.set_default_dtype(torch.float32)

netname = "TEST_EXCITED_STATES_DYNAMICS"
data_dir = "../../datasets/acetylacetone_enol"
n_states = 4  # S0 to S3
state = 1  # Run the dynamics on S1
n_trajectories = 64
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

network_params = {
    "possible_species": [0, 1, 6, 8],
    "n_features": 32,
    "n_sensitivities": 20,
    "dist_soft_min": 0.7,
    "dist_soft_max": 5.5,
    "dist_hard_max": 6.5,
    "n_interaction_layers": 2,
    "n_atom_layers": 3,
}

# Define a model with one energy for each state
species = inputs.SpeciesNode(db_name="Z")
positions = inputs.PositionsNode(db_name="R")
network = networks.HipnnQuad("hipnn_model", (species, positions), module_kwargs=network_params)
energies = targets.HEnergyNode("energies", network, db_name="E", module_kwargs={"n_target": n_states})

energy_rmse = loss.MSELoss.of_node(energies) ** 0.5
energy_mae = loss.MAELoss.of_node(energies)
validation_losses = {"E-RMSE": energy_rmse, "E-MAE": energy_mae}
train_loss = energy_rmse + energy_mae

# The forces of each state are the derivatives of its own energy
for i in range(n_states):
    state_energy = excited.StateEnergyNode(f"energy_{i}", energies, state=i)
    force = physics.GradientNode(f"force_{i}", (state_energy, positions), sign=-1, db_name=f"F{i}")
    force_rmse = loss.MSELoss.of_node(force) ** 0.5
    force_mae = loss.MAELoss.of_node(force)
    validation_losses[f"F{i}-RMSE"] = force_rmse
    validation_losses[f"F{i}-MAE"] = force_mae
    train_loss = train_loss + force_rmse + force_mae
validation_losses["Loss"] = train_loss

training_modules, db_info = assemble_for_training(train_loss, validation_losses)

# Energies are in eV and distances in angstroms
arrays = {"Z": np.load(f"{data_dir}/acn_Z.npy"), "R": np.load(f"{data_dir}/acn_R.npy").astype(np.float32)}
for i in range(n_states):
    arrays[f"F{i}"] = np.load(f"{data_dir}/acn_F{i}.npy").astype(np.float32)
arrays["E"] = np.stack([np.load(f"{data_dir}/acn_sE{i}.npy") for i in range(n_states)], axis=1).astype(np.float32)

with hippynn.tools.active_directory(netname):
    with hippynn.tools.log_terminal("training_log.txt", "wt"):
        database = hippynn.databases.Database(arrays, seed=2001, test_size=0.1, valid_size=0.1, **db_info)
        hierarchical_energy_initialization(energies, database)
        setup_and_train(
            training_modules=training_modules,
            database=database,
            setup_params=SetupParams(
                device=device,
                stopping_key="Loss",
                batch_size=64,
                eval_batch_size=256,
                learning_rate=1e-3,
                max_epochs=100,  # use more epochs for production runs
            ),
        )
    model = load_model_from_active_directory(map_location="cpu")

# Select the energy of one state from the trained model
energies = model.unique_node_from_name("energies")
positions = model.unique_node_from_name("R")
energy = excited.StateEnergyNode("state_energy", energies, state=state)

# The initial conditions were sampled in the ground state. Convert the velocities from angstroms/fs to ASE units.
numbers = np.load(f"{data_dir}/enol1ps_Z.npy")
start_positions = np.load(f"{data_dir}/enol1ps_R0.npy")[:n_trajectories]
start_velocities = np.load(f"{data_dir}/enol1ps_V0.npy")[:n_trajectories] / units.fs

# Run one trajectory with ASE
atoms = ase.Atoms(numbers=numbers, positions=start_positions[0], velocities=start_velocities[0])
atoms.calc = HippynnCalculator(energy, en_unit=units.eV)
atoms.calc.to(torch.float64)
atoms.calc.to(device)
initial_energy = atoms.get_total_energy()
ASEVelocityVerlet(atoms, timestep=0.25 * units.fs).run(400)
print(f"ASE: the total energy changed by {atoms.get_total_energy() - initial_energy:.5f} eV in 100 fs")

# Run many trajectories at once with hippynn.
# The predictor also returns the energies of all the states, to compare them along the way.
force = physics.GradientNode("force", (energy, positions), sign=-1)
predictor = Predictor(inputs=model.input_nodes, outputs=[force, energies], return_device=device)
predictor.to(device)
predictor.to(torch.float64)

species = torch.as_tensor(np.tile(numbers, (n_trajectories, 1)))
position = torch.as_tensor(start_positions)
mass = torch.as_tensor(ase.data.atomic_masses[species]).unsqueeze(-1)
start_force = predictor(Z=species, R=position)["force"].cpu()

position_variable = Variable(
    name="position",
    data={
        "position": position,
        "velocity": torch.as_tensor(start_velocities),
        "acceleration": start_force / mass,
        "mass": mass,
    },
    model_input_map={"R": "position"},
    device=device,
    updater=VelocityVerlet(force_db_name="force", time_units=1),  # use the ASE time unit
)
species_variable = Variable(
    name="species",
    data={"species": species},
    model_input_map={"Z": "species"},
    device=device,
    updater=NullUpdater(),
)
emdee = MolecularDynamics(variables=[position_variable, species_variable], model=predictor)
emdee.run(dt=0.25 * units.fs, n_steps=400, record_every=4)

# The recorded arrays have shape (n_records, n_trajectories, ...)
data = emdee.get_data()
state_energies = data["output_E"]
kinetic_energy = 0.5 * (mass * data["position_velocity"] ** 2).sum(dim=(2, 3))
total_energy = state_energies[:, :, state] + kinetic_energy
change = (total_energy - total_energy[0]).abs().max()
print(f"hippynn: the total energy changed by at most {change:.5f} eV in 100 fs")

# Where two states cross, their energies have a kink. The model smooths it out, so its forces are less accurate
# there and its gap stays too large. A small gap in the model can therefore already be a crossing.
other_states = [i for i in range(n_states) if i != state]
gap = (state_energies[:, :, other_states] - state_energies[:, :, [state]]).abs().amin(dim=(0, 2))
print(f"{(gap < 0.5).sum()} of {n_trajectories} trajectories came within 0.5 eV of another state")
