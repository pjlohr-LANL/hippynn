import pytest
import torch

from hippynn.layers.targets import HBondSymmetric


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("options", [{}, {"symmetric": True}, {"antisymmetric": True}, {"positive": True}])
def test_bond_premix(bond_parameters, device, options):
    torch.manual_seed(42)
    widths = (3, 7)
    layer = HBondSymmetric(widths, n_target=2, **options, **bond_parameters).to(device=device, dtype=torch.float64)
    features = [torch.randn(4, n, device=device, dtype=torch.float64, requires_grad=True) for n in widths]
    i, j = torch.tensor([[2, 0, 1, 0, 2], [0, 2, 2, 1, 1]], device=device)
    dist = torch.tensor([1.4, 1.4, 2.3, 1.6, 2.3], dtype=torch.float64, device=device, requires_grad=True)
    inputs = (*features, dist, *layer.parameters())

    def evaluate(**kwargs):
        values, hierarchy = layer(features, i, j, dist, **kwargs)
        first = torch.autograd.grad(values.square().sum(), inputs, create_graph=True)
        second = torch.autograd.grad(sum(g.square().sum() for g in first), inputs)
        return values, hierarchy, first, second

    expected = evaluate()
    actual = evaluate(contraction="premix")
    torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-10)
    values, hierarchy = layer(features, i, j, dist, contraction="premix", compute_hier=False)
    torch.testing.assert_close(values, expected[0])
    assert hierarchy is None


def test_bond_no_pairs(bond_parameters):
    layer = HBondSymmetric([2], **bond_parameters)
    empty = torch.empty(0, dtype=torch.long)
    inputs = [torch.randn(4, 2)], empty, empty, torch.empty(0)
    bonds, hierarchy = layer(*inputs, contraction="premix")
    assert bonds.shape == hierarchy.shape == (0, 1)
    with pytest.raises(ValueError, match="contraction"):
        layer(*inputs, contraction="unknown")


def test_bond_autocast(bond_parameters):
    layer = HBondSymmetric([4], **bond_parameters)
    i, j = torch.tensor([[1, 2], [0, 1]])
    args = [torch.randn(3, 4)], i, j, torch.tensor([1.2, 1.5])
    expected, _ = layer(*args)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual, _ = layer(*args, contraction="premix")
    torch.testing.assert_close(actual.float(), expected, atol=0.005, rtol=0.02)
