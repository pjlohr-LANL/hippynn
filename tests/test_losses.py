import pytest

import hippynn


@pytest.fixture()
def energy_force_nodes(network_parameters):
    from hippynn.graphs import inputs, networks, targets, physics

    # model inputs
    species = inputs.SpeciesNode(db_name="Z")
    positions = inputs.PositionsNode(db_name="R")

    # Model computations
    network = networks.Hipnn("HIPNN", (species, positions), module_kwargs=network_parameters)
    henergy = targets.HEnergyNode("HEnergy", network)
    # molecule_energy = henergy.mol_energy
    # molecule_energy.db_name = "en"
    forces = physics.GradientNode("force", (henergy, positions), sign=-1, db_name="f")

    return henergy, forces


def test_build_loss(energy_force_nodes):
    from hippynn.graphs.nodes import loss

    henergy, forces = energy_force_nodes

    mae = loss.MAELoss.of_node(henergy)
    rmse = loss.MSELoss.of_node(henergy) ** (1 / 2)

    total = mae + rmse

    return


def test_loss_broadcast_guard():
    """
    Tests that inputs from a database will be wrapped with an unsqueeze.
    """
    import torch
    from hippynn.graphs.nodes import inputs, loss
    from hippynn.graphs import GraphModule

    a = inputs.InputNode(db_name="a")

    mae = loss.MAELoss.of_node(a)

    g = GraphModule([a.pred, a.true], [mae])

    true = torch.arange(5, dtype=torch.float)
    predicted = true.unsqueeze(1)

    out = g(predicted, true)
    out = out[0].item()
    assert out == 0.0, f"Should give zero, but gave {out}."

    # flipping the order (true has extra 1 in shape, but predicted does not) still gives a user warning.
    with pytest.warns(UserWarning) as recorder:
        out = g(true, predicted)

    message = recorder[0].message.args[0]

    assert "incorrect results due to broadcasting" in message

    return


def test_weighted_loss_from_input(energy_force_nodes):
    from hippynn.graphs import inputs, loss, IdxType

    henergy, forces = energy_force_nodes

    en_mask = inputs.InputNode(db_name="en_mask", index_state=IdxType.Systems)
    force_mask = inputs.InputNode(db_name="f_mask", index_state=IdxType.SysAtom)

    mse_energy_weighted = loss.WeightedMSELoss.of_node(henergy, en_mask)
    mse_force_weighted = loss.WeightedMSELoss.of_node(forces, force_mask)


def test_weighted_loss_string(energy_force_nodes):
    from hippynn.graphs import loss

    henergy, forces = energy_force_nodes
    mse_energy_weighted2 = loss.WeightedMSELoss.of_node(henergy, "en_mask")
    mse_force_weighted2 = loss.WeightedMSELoss.of_node(forces, "f_mask")


def test_joint_phase_loss():
    import torch
    from hippynn.graphs import excited

    n_states = 4
    i, j = torch.triu_indices(n_states, n_states, offset=1)
    torch.manual_seed(0)
    predicted = torch.randn(8, len(i), 9)
    noise = 0.01 * torch.randn_like(predicted)
    signs = 2 * torch.randint(2, (8, n_states)) - 1
    true = (signs[:, i] * signs[:, j]).unsqueeze(2) * (predicted + noise)

    mae, mse = excited.MAEJointPhaseLoss.torch_module, excited.MSEJointPhaseLoss.torch_module
    assert torch.allclose(mae(predicted, true), noise.abs().mean())
    assert torch.allclose(mse(predicted, true), noise.square().mean())

    # Flipping a single pair doesn't match any choice of signs for the states.
    true[:, 0] *= -1
    assert mae(predicted, true) > 0.1
    assert mse(predicted, true) > 0.1
