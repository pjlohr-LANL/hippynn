import pytest
import torch

from hippynn.layers.excited import multistate_forces


@pytest.mark.parametrize("states", [None, [2], [3, 1, 2], [1, 0, 1]])
@pytest.mark.parametrize("chunk_size", [1, 2, 4])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_multistate_force_loss(states, chunk_size, device):
    positions = torch.linspace(-1, 1, 30, dtype=torch.float64, device=device).reshape(2, 5, 3).requires_grad_()
    weights = positions.new_tensor([0.1, -0.2, 0.5, 1.3], requires_grad=True)
    energies = positions.pow(3).sum((1, 2))[:, None] * weights
    forces = multistate_forces(energies, positions, states=states, chunk_size=chunk_size)
    selected = weights if states is None else weights[states]
    expected = -3 * positions[:, None].square() * selected[:, None, None]
    torch.testing.assert_close(forces, expected)

    # A force loss needs both coordinate and mixed coordinate/parameter derivatives.
    actual = torch.autograd.grad(forces.square().sum(), (positions, weights))
    reference = torch.autograd.grad(expected.square().sum(), (positions, weights))
    torch.testing.assert_close(actual, reference)


def test_single_state_force():
    positions = torch.ones(1, 2, 3, requires_grad=True)
    energies = positions.square().sum((1, 2))[:, None]
    forces = multistate_forces(energies, positions)
    torch.testing.assert_close(forces, -2 * positions[:, None])
    # The same forward graph can also contribute to the energy loss.
    grad, = torch.autograd.grad(energies.sum() + forces.square().sum(), positions)
    torch.testing.assert_close(grad, 10 * positions)


@pytest.mark.parametrize("chunk_size", [1, 2, 4])
def test_force_inference_releases_graph(chunk_size):
    positions = torch.ones(2, 3, 3, requires_grad=True)
    shared = positions.square().sum((1, 2))
    energies = torch.stack((shared, 2 * shared, 3 * shared), dim=1)
    forces = multistate_forces(energies, positions, create_graph=False, chunk_size=chunk_size)
    torch.testing.assert_close(forces, torch.stack((-2 * positions, -4 * positions, -6 * positions), dim=1))
    assert not forces.requires_grad
    with pytest.raises(RuntimeError, match="backward through the graph a second time"):
        torch.autograd.grad(energies.sum(), positions)


def test_chunking_is_opt_in(monkeypatch):
    positions = torch.ones(2, 3, 3, requires_grad=True)
    shared = positions.square().sum((1, 2))
    energies = torch.stack((shared, 2 * shared, 3 * shared), dim=1)
    grad = torch.autograd.grad
    batched = []

    def record(*args, **kwargs):
        batched.append(kwargs.get("is_grads_batched", False))
        return grad(*args, **kwargs)

    monkeypatch.setattr(torch.autograd, "grad", record)
    multistate_forces(energies, positions)
    assert batched == [False, False, False]
    batched.clear()
    multistate_forces(energies, positions, chunk_size=2)
    assert batched == [True, False]


@pytest.mark.parametrize("chunk_size", [0, -1, True, 1.5])
def test_invalid_chunk_size(chunk_size):
    with pytest.raises(ValueError, match="chunk_size"):
        multistate_forces(torch.ones(2, 2), torch.ones(2, 4, 3), chunk_size=chunk_size)


@pytest.mark.parametrize("states", [[], [-1], [0, 2], [1.0], [True]])
def test_invalid_state_indices(states):
    with pytest.raises(ValueError, match="state indices"):
        multistate_forces(torch.ones(2, 2), torch.ones(2, 4, 3), states=states)


@pytest.mark.parametrize(
    "e_shape, r_shape",
    [((2,), (2, 4, 3)), ((2, 1), (2, 3)), ((2, 1), (2, 4, 2)), ((2, 1), (1, 4, 3))],
)
def test_invalid_force_shapes(e_shape, r_shape):
    with pytest.raises(ValueError, match="Expected energies"):
        multistate_forces(torch.ones(e_shape), torch.ones(r_shape))
