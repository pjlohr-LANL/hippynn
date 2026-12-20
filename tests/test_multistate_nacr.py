from math import ceil
from unittest.mock import patch

import pytest
import torch

from conftest import ignore_sensitivity_warning
from hippynn.graphs import GraphModule, excited, inputs, networks, targets
from hippynn.layers.excited import NACRMultiState


@pytest.mark.parametrize("pairs", [None, [(1, 3), (0, 2)]])
@pytest.mark.parametrize("chunk_size", [1, 5])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_multistate_nacr(pairs, chunk_size, device):
    positions = torch.randn(2, 5, 3, dtype=torch.double, device=device, requires_grad=True)
    weights = torch.randn(3, 4, dtype=torch.double, device=device, requires_grad=True)
    angles = positions @ weights
    charges = angles.sin()
    # Include negative and zero gaps, and an unused energy channel.
    energies = positions.new_tensor([[1, 4, 2, 0, 7], [2, 1, 2, 4, 9]], requires_grad=True)
    selected = pairs or [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    layer = NACRMultiState(4, pairs=pairs, chunk_size=chunk_size).to(device)
    with patch("torch.autograd.grad", wraps=torch.autograd.grad) as grad:
        result = layer(charges, positions, energies)
        assert grad.call_count == ceil(len(selected) / chunk_size)

    expected = []
    for i, j in selected:
        nacr = (charges[..., i] * angles[..., j].cos()).unsqueeze(-1) * weights[:, j]
        expected.append(nacr.flatten(1) * (energies[:, j] - energies[:, i]).unsqueeze(-1))
    expected = torch.stack(expected, dim=1)
    torch.testing.assert_close(result, expected)
    # Training through a coordinate derivative needs second derivatives.
    variables = positions, weights, energies
    actual_grad = torch.autograd.grad(result.square().sum(), variables, retain_graph=True)
    expected_grad = torch.autograd.grad(expected.square().sum(), variables)
    torch.testing.assert_close(actual_grad, expected_grad)


@pytest.mark.parametrize(
    "pairs",
    [[], [0, 1], [(0, 0)], [(1, 0)], [(0, 3)], [(-1, 0)], [(0, 1)] * 2, [(0, 1.5)], [(False, 1)], [(0, 1, 2)]],
)
def test_invalid_pairs(pairs):
    with pytest.raises(ValueError, match="pair"):
        NACRMultiState(3, pairs=pairs)


def test_legacy_nacr_module():
    # Older checkpoints have only n_target, without a pair buffer or other options.
    layer = NACRMultiState(3)
    del layer.pairs, layer._pair_indices, layer.create_graph, layer.chunk_size
    restored = NACRMultiState.__new__(NACRMultiState)
    restored.__setstate__(layer.__getstate__())
    restored.load_state_dict({}, strict=True)
    assert restored.pairs == ((0, 1), (0, 2), (1, 2))
    assert restored.create_graph
    assert restored.chunk_size == 1


@ignore_sensitivity_warning
def test_nacr_inference_node(network_parameters, example_box):
    z = inputs.SpeciesNode(db_name="Z")
    r = inputs.PositionsNode(db_name="R")
    network = networks.Hipnn("hipnn", (z, r), module_kwargs=network_parameters)
    energy = targets.HEnergyNode("E", network, module_kwargs={"n_target": 4})
    charge = targets.HChargeNode("Q", network, module_kwargs={"n_target": 3})
    parents = (charge, r, energy)
    pair = excited.NACRMultiStateNode(
        "Selected", parents, module_kwargs={"n_target": 3, "pairs": [[1, 2]], "create_graph": False}
    )
    all_pairs = excited.NACRMultiStateNode("All", parents, module_kwargs={"n_target": 3})
    model = GraphModule([z, r], [pair, all_pairs])
    result, reference = model(example_box["species"], example_box["coordinates"])
    assert not result.requires_grad
    assert reference.requires_grad
    torch.testing.assert_close(result, reference[:, 2:3])
