"""The direct v3 NACR head used by both training and surface hopping."""

import pickle
from pathlib import Path

import pytest
import torch


SCRIPTS = Path(__file__).resolve().parents[1] / "examples" / "ml_namd" / "scripts"
DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["gdv_local_gate", "gdv_pair_mixing", "geom_residual_only", "gdv_pair_mixing_residual"])
@pytest.mark.parametrize("n_target", [1, 2])
def test_gap_conditioned_couplings(monkeypatch, bond_parameters, device, mode, n_target):
    """Compare to separately scattered terms and a nontrivial, signed gap gate."""
    monkeypatch.syspath_prepend(str(SCRIPTS / "training"))
    from direct_nacr_head_v2 import DirectScaledNACRV2Layer
    from direct_nacr_head_v3 import DirectScaledNACRV3Layer

    layer = DirectScaledNACRV3Layer([4, 7], mode=mode, n_target=n_target, **bond_parameters).to(device, torch.float64)
    torch.nn.init.normal_(layer.gap_gate_net[-1].weight)
    xyz = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 2, 0]], device=device, dtype=torch.float64)
    coordinates = xyz.repeat(2, 1, 1).requires_grad_()
    systems = torch.arange(2, device=device).repeat_interleave(3)
    atoms = torch.arange(3, device=device).repeat(2)
    first, second = torch.where((systems[:, None] == systems) & (atoms[:, None] != atoms))
    flat = coordinates.flatten(0, 1)
    pairs = flat[second] - flat[first]
    features = [torch.randn(6, n, device=device, dtype=torch.float64, requires_grad=True) for n in (4, 7)]
    gdv = torch.randn(2, 9, device=device, dtype=torch.float64, requires_grad=True)
    gaps = torch.tensor([-0.07, 0.2], device=device, dtype=torch.float64, requires_grad=True)
    args = features, first, second, pairs.norm(dim=-1), pairs, coordinates, systems, atoms, gdv

    # v2 retains the original, independent scatters. Reuse the same weights and mode flags,
    # including geometry-only, which the v2 constructor itself does not expose.
    ungated = DirectScaledNACRV2Layer.forward(layer, *args)
    gate = 1 + layer.gap_gate_net(gaps[:, None])
    expected = (ungated.view(2, n_target, 9) * gate[..., None]).view_as(ungated)
    result = layer(*args, gaps)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(layer(*args, gaps, contraction="einsum"), expected)
    summed = result.view(2, n_target, 3, 3).sum(dim=2)
    torch.testing.assert_close(summed, torch.zeros_like(summed))

    # Geometry-only ignores GDVs, and the local gate only sees the last feature block.
    inputs = (*features, gdv, gaps, coordinates, *layer.parameters())
    grad = torch.randn_like(expected)
    ref = torch.autograd.grad(expected, inputs, grad, retain_graph=True, allow_unused=True)
    actual = torch.autograd.grad(result, inputs, grad, allow_unused=True)
    torch.testing.assert_close(actual, ref)


def test_legacy_predictor_imports(monkeypatch):
    """Exercise imports as the old predictor would when unpickling a joint checkpoint."""
    import sys

    pytest.importorskip("matplotlib")
    handoff = SCRIPTS / "fssh_mlip" / "enol_ef_nacr_developer_handoff" / "src"
    monkeypatch.syspath_prepend(str(handoff))
    for name in ("unified_training", "direct_nacr_head", "direct_nacr_head_v2", "direct_nacr_head_v3",
                 "joint_state_nacr_loss"):
        monkeypatch.delitem(sys.modules, name, raising=False)

    import unified_training

    monkeypatch.setattr(sys.modules["__main__"], "DataDumper", unified_training.DataDumper, raising=False)
    # Protocol 0 GLOBAL records model the top-level names in existing files.
    for module, name in [
        ("__main__", "DataDumper"),
        ("direct_nacr_head", "DirectScaledNACRNode"),
        ("direct_nacr_head_v2", "DirectScaledNACRV2Node"),
        ("direct_nacr_head_v3", "DirectScaledNACRV3Node"),
        ("joint_state_nacr_loss", "JointStatePhaseLoss"),
    ]:
        loaded = pickle.loads(f"c{module}\n{name}\n.".encode())
        assert loaded.__name__ == name
