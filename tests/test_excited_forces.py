import pytest
import torch

from hippynn.layers.excited import multistate_forces


@pytest.mark.parametrize("chunk_size", [1, 2, 3])
@pytest.mark.parametrize("create_graph", [False, True])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_state_gradients(chunk_size, create_graph, device):
    positions = torch.randn(3, 5, 3, device=device, dtype=torch.float64, requires_grad=True)
    weights = torch.tensor([0.1, -0.2, 0.5, 1.3], requires_grad=True, device=device, dtype=positions.dtype)
    energies = positions.pow(3).sum((1, 2))[:, None] * weights
    states = [3, 1, 2]
    forces = multistate_forces(
        energies, positions, states=states, create_graph=create_graph, chunk_size=chunk_size
    )
    expected = -3 * positions[:, None].square() * weights[states, None, None]
    torch.testing.assert_close(forces, expected)
    assert forces.requires_grad == create_graph
    if create_graph:
        # A force loss needs mixed coordinate/parameter derivatives.
        actual = torch.autograd.grad(forces.square().sum(), (positions, weights))
        reference = torch.autograd.grad(expected.square().sum(), (positions, weights))
        torch.testing.assert_close(actual, reference)


def test_default_force_states():
    positions = torch.randn(1, 3, 3, requires_grad=True)
    energies = torch.stack([positions.sum((1, 2)), positions.square().sum((1, 2))], dim=1)
    forces = multistate_forces(energies, positions)
    torch.testing.assert_close(forces, torch.stack([-torch.ones_like(positions), -2 * positions], dim=1))


@pytest.mark.parametrize("options", [{"states": []}, {"states": [-1]}, {"states": [2]}, {"chunk_size": 0}])
def test_invalid_force_request(options):
    with pytest.raises(ValueError):
        multistate_forces(torch.ones(2, 2), torch.ones(2, 4, 3), **options)
