"""Exercise the ML-NAMD predictors with tiny, deterministic HIPPYNN checkpoints."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hippynn.graphs import GraphModule, inputs, physics
from hippynn.graphs.nodes.base import InputNode, SingleNode

DRIVER = Path(__file__).resolve().parents[1] / "examples/ml_namd/scripts/fssh_mlip"
SRC = DRIVER / "enol_ef_nacr_developer_handoff/src"


class QuadraticEnergy(torch.nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, species, positions):
        return self.scale * positions.square().sum(dim=(1, 2))


class DirectCoupling(torch.nn.Module):
    def forward(self, species, positions, gdv, gap):
        return gdv + gap[:, None]


def save_checkpoint(directory, model):
    directory.mkdir()
    torch.save({"training_modules": SimpleNamespace(model=model)}, directory / "experiment_structure.pt")
    torch.save(model.state_dict(), directory / "best_model.pt")


@pytest.fixture
def predictors(monkeypatch):
    monkeypatch.syspath_prepend(str(SRC))
    monkeypatch.setenv("HIPPYNN_USE_CUSTOM_KERNELS", "False")
    import hiphop_predictor_v3 as predictor
    from modelb_composed_predictor import ModelBComposedPredictor

    return predictor, ModelBComposedPredictor


def make_graph(kind, sign=-1):
    z = inputs.SpeciesNode(db_name="Z")
    r = inputs.PositionsNode(db_name="R")
    nodes = [z, r]
    outputs = []
    if kind in ("A", "joint"):
        for s, scale in enumerate((0.5, 1.2, 0.1)):
            e = SingleNode(f"sE{s}", (z, r), db_name=f"sE{s}", module=QuadraticEnergy(scale))
            f = physics.GradientNode(f"F{s}", (e, r), sign=sign, db_name=f"F{s}")
            outputs.extend((e, f))
    if kind in ("B", "joint"):
        nodes.extend((InputNode(db_name="GDV12"), InputNode(db_name="GAP12")))
        outputs.append(SingleNode("dENACR12", tuple(nodes), db_name="dENACR12", module=DirectCoupling()))
    return GraphModule(nodes, outputs)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_composed_tensor(predictors, tmp_path, device, dtype):
    mod, composed = predictors
    for kind in ("A", "B"):
        save_checkpoint(tmp_path / kind, make_graph(kind))
    model = composed(tmp_path / "A", tmp_path / "B", SRC, pairs=("12",), device=device,
                     dtype=dtype, ground_state_force=False)
    z = torch.tensor(mod.EXPECTED_SPECIES, device=device).repeat(2, 1)
    r = torch.linspace(0.1, 1.7, 90, device=device, dtype=getattr(torch, dtype)).reshape(2, 15, 3)

    with torch.no_grad():
        out = model.predict_tensor(z, r)
    assert not r.requires_grad
    assert model.predA._derive_forces
    assert set(out["F"]) == {1, 2}
    assert set(out["sE"]) == {0, 1, 2}
    assert not out["dENACR"]["12"].requires_grad
    assert out["dENACR"]["12"].device == r.device
    torch.testing.assert_close(out["F"][1], -2.4 * r)
    torch.testing.assert_close(out["F"][2], -0.2 * r)
    gap = out["sE"][2].double() - out["sE"][1].double()
    torch.testing.assert_close(out["gap_pair"]["12"], gap)
    assert (gap < 0).all()
    gdv = (out["F"][1].double() - out["F"][2].double()).flatten(1).float()
    torch.testing.assert_close(out["gdv"]["12"], gdv, atol=0, rtol=0)
    expected = (gdv.to(r) + gap[:, None].to(r)).double() / gap[:, None]
    torch.testing.assert_close(model.derivative_coupling(out, "12"), expected)

    host = model.predict(z.cpu().numpy(), r.cpu().numpy())
    np.testing.assert_array_equal(host["gdv"]["12"], mod.build_gdv_from_forces(["12"], host["F"])["12"])
    np.testing.assert_allclose(model.derivative_coupling(host, "12"), expected.cpu().numpy())
    with pytest.raises(ValueError, match="species order"):
        model.predict_tensor(z.flip(1), r)


@pytest.mark.parametrize("kind, sign", [("A", 1), ("joint", -1)])
def test_checkpoint_force_convention(predictors, tmp_path, kind, sign):
    mod, _ = predictors
    save_checkpoint(tmp_path / kind, make_graph(kind, sign))
    model = mod.HiphopPredictorV3(tmp_path / kind, SRC, states=(0, 1, 2), pairs=("12",),
                                  nacr=kind == "joint", device="cpu")
    assert not model._derive_forces
    r = torch.ones((15, 3), dtype=torch.float64)
    out = model.predict_tensor(mod.EXPECTED_SPECIES, r)
    torch.testing.assert_close(out["F"][0], sign * r[None])
    if kind == "joint":
        expected = (out["F"][1] - out["F"][2]).flatten(1).float() + out["gap_input"]["12"][:, None]
        torch.testing.assert_close(out["dENACR"]["12"], expected)


def test_fssh_signed_gap(monkeypatch, predictors, tmp_path):
    """The PySEQM hook must divide by the raw signed gap, including near a crossing."""
    import importlib.util
    import sys
    import types

    mod, composed = predictors
    # Stub the external integrator and pickle-only imports. Run the real hook,
    # phase matcher and predictors without requiring the PySEQM package.
    monkeypatch.setitem(sys.modules, "seqm.api", SimpleNamespace(
        Constants=None, Molecule=None, SurfaceHoppingDynamics=object, read_xyz=None
    ))
    monkeypatch.setitem(sys.modules, "unified_training", types.ModuleType("unified_training"))
    spec = importlib.util.spec_from_file_location("hippynn_fssh", DRIVER / "hippynn_fssh.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    surface = driver.HiphopSurfaceHopping.__new__(driver.HiphopSurfaceHopping)
    surface.labels = (1, 2)
    surface.model_states = (0, 1, 2)
    surface.previous_nac = None
    surface.esdriver = SimpleNamespace()
    surface._ensure_active_states = lambda n, dev: torch.arange(n, device=dev)
    surface._get_arange = torch.arange
    surface._nac_dot_from_vectors = lambda mol, nac: (nac[0, 1] * mol.velocities).sum(dim=(1, 2))
    for kind in ("A", "B"):
        save_checkpoint(tmp_path / kind, make_graph(kind))
    surface.predictor = composed(tmp_path / "A", tmp_path / "B", SRC, pairs=("12",),
                                 device="cpu", ground_state_force=False)
    r = torch.full((2, 15, 3), 1e-7, dtype=torch.float64)
    z = torch.tensor(mod.EXPECTED_SPECIES).repeat(2, 1)
    mol = SimpleNamespace(species=z, coordinates=r, velocities=torch.ones_like(r))
    out = surface.predictor.predict_tensor(z, r)
    gap = out["gap_pair"]["12"]
    assert ((gap < 0) & (gap > -1e-8)).all()
    expected = (out["dENACR"]["12"] / gap[:, None]).reshape_as(r)
    for _ in range(2):
        surface._compute_electronic_structure(mol, {})
        torch.testing.assert_close(mol.nac[0, 1], expected)
        torch.testing.assert_close(mol.nac_dot, expected.sum(dim=(1, 2)))
        torch.testing.assert_close(mol.force, torch.stack((out["F"][1][0], out["F"][2][1])))
    mol.species = z.flip(1)
    with pytest.raises(ValueError, match="species order"):
        surface._compute_electronic_structure(mol, {})
