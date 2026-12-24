"""State-resolved forces and differentiation through a force loss."""

from unittest.mock import patch

import pytest
import torch

from hippynn.layers.excited import multistate_forces


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("states,chunk_size", [(None, 1), ([2], 1), ([3, 1, 3], 2), (None, 4)])
def test_multistate_forces(device, states, chunk_size):
    r = torch.linspace(-1, 1, 30, dtype=torch.float64, device=device).reshape(2, 5, 3).requires_grad_()
    weights = r.new_tensor([0.1, -0.2, 0.5, 1.3], requires_grad=True)
    energies = r.pow(3).sum((1, 2))[:, None] * weights
    forces = multistate_forces(energies, r, states=states, chunk_size=chunk_size)
    selected = weights if states is None else weights[states]
    expected = -3 * r[:, None].square() * selected[:, None, None]
    torch.testing.assert_close(forces, expected)

    # Training through the forces also needs mixed coordinate and parameter derivatives.
    actual = torch.autograd.grad(forces.square().sum(), (r, weights))
    reference = torch.autograd.grad(expected.square().sum(), (r, weights))
    torch.testing.assert_close(actual, reference)


def test_selected_force_inference():
    positions = torch.ones(2, 3, 3, requires_grad=True)
    shared = positions.square().sum((1, 2))
    energies = torch.stack((shared, 2 * shared, 3 * shared), dim=1)
    with patch("torch.autograd.grad", wraps=torch.autograd.grad) as grad:
        forces = multistate_forces(energies, positions, states=[2, 0], create_graph=False, chunk_size=2)
        assert grad.call_count == 1
    torch.testing.assert_close(forces, torch.stack((-6 * positions, -2 * positions), dim=1))
    assert not forces.requires_grad
    with pytest.raises(RuntimeError, match="backward through the graph a second time"):
        torch.autograd.grad(energies.sum(), positions)


@pytest.mark.parametrize("kwargs", [{"states": []}, {"states": [-1]}, {"states": [2]}, {"chunk_size": 0}])
def test_invalid_force_request(kwargs):
    with pytest.raises(ValueError):
        multistate_forces(torch.ones(1, 2), torch.ones(1, 2, 3), **kwargs)
