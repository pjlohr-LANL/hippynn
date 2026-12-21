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
@pytest.mark.parametrize("cpp9", [False, True])
def test_composed_tensor(predictors, tmp_path, device, dtype, cpp9):
    mod, composed = predictors
    for kind in ("A", "B"):
        save_checkpoint(tmp_path / kind, make_graph(kind))
    species = (6,) * 54 + (1,) * 36 if cpp9 else mod.EXPECTED_SPECIES
    kwargs = {"expected_species": species} if cpp9 else {}
    model = composed(tmp_path / "A", tmp_path / "B", SRC, pairs=("12",), device=device,
                     dtype=dtype, ground_state_force=False, **kwargs)
    z = torch.tensor(species, device=device).repeat(2, 1)
    r = torch.linspace(0.1, 1.7, 6 * len(species), device=device, dtype=getattr(torch, dtype)).reshape(2, -1, 3)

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


@pytest.mark.filterwarnings("ignore:.*HIP-HOP-NN is still in a beta state.*")
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_hiphop_checkpoints(monkeypatch, predictors, tmp_path, device):
    """Load the example's actual graph nodes and rotate an entire A+B prediction."""
    pytest.importorskip("matplotlib")
    monkeypatch.syspath_prepend(str(DRIVER.parent / "training"))
    import unified_training as training

    predictor, composed = predictors
    torch.manual_seed(214)
    pairs = [(1, 2), (1, 3), (2, 3)]
    for kind in ("A", "B"):
        cfg = training.TrainingConfig(
            n_features=8, n_sensitivities=5, n_interaction_layers=1, n_atom_layers=1,
            train_energies=kind == "A", train_forces=kind == "A", train_scaled_nacrs=kind == "B",
            scaled_nacr_head="direct_vector_v3", targeted_scaled_nacr_pairs=pairs if kind == "B" else None,
        )
        z, r = inputs.SpeciesNode(db_name="Z"), inputs.PositionsNode(db_name="R")
        network = training.build_network(z, r, cfg.network_params)
        _, states, selected = training.determine_states(cfg)
        nodes = training.build_graph_nodes(cfg, network, z, r, states, selected)
        outputs = nodes["energy_outputs"] + nodes["force_outputs"] + nodes["nacr_nodes"]
        graph = GraphModule([z, r] + [p for node in nodes["nacr_nodes"] for p in node.parents[-2:]], outputs)
        save_checkpoint(tmp_path / kind, graph.double())

    model = composed(tmp_path / "A", tmp_path / "B", SRC, pairs=("12", "13", "23"),
                     device=device, dtype="float64", ground_state_force=False)
    assert model.predA._derive_forces
    species = torch.tensor(predictor.EXPECTED_SPECIES, device=device).repeat(2, 1)
    grid = torch.cartesian_prod(torch.arange(5), torch.arange(3), torch.arange(1))
    coords = (grid + 0.025 * torch.randn(2, 15, 3)).to(device, torch.float64)
    # Cyclic axis permutation is a proper rotation and introduces no input rounding.
    out = model.predict_tensor(species, coords)
    rotated = model.predict_tensor(species, coords.roll(1, dims=-1))
    # TensorExtractor's projection matrices are constructed in FP32. Compare
    # each molecular vector as a whole so the error is independent of the axes.
    torch.testing.assert_close(rotated["sE"], out["sE"], rtol=1e-5, atol=1e-5)
    assert set(out["F"]) == {1, 2, 3}
    assert set(out["dENACR"]) == {"12", "13", "23"}
    for key in ("F", "dENACR"):
        for state, value in out[key].items():
            expected = value.reshape_as(coords).roll(1, dims=-1)
            delta = rotated[key][state].reshape_as(coords) - expected
            relative_error = delta.flatten(1).norm(dim=1) / expected.flatten(1).norm(dim=1)
            assert (relative_error < 1e-5).all(), (key, state, relative_error)

    # Directly compare each selected force against the serialized GradientNode
    # at the same coordinates, including the original graph's S0 energy.
    original = model.predA._model.to(device, torch.float64)
    results = original(species, coords.detach().clone().requires_grad_(True))
    ref = {node.db_name: value for node, value in zip(original.nodes_to_compute, results, strict=True)}
    for state, energy in out["sE"].items():
        torch.testing.assert_close(energy, ref[f"sE{state}"].reshape(-1))
    for state, force in out["F"].items():
        torch.testing.assert_close(force, ref[f"F{state}"])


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
    # Only the second trajectory reaches an exact degeneracy.
    r[1].zero_()
    surface._compute_electronic_structure(mol, {})
    assert mol.cis_converged.tolist() == [True, False]
    assert not surface.esdriver.notconverged.any()  # No SCF or density matrix in the ML path.
    torch.testing.assert_close(mol.nac[0, 1][0], expected[0])
    assert mol.nac_dot[1] == 0
    torch.testing.assert_close(surface.previous_nac[0, 1], expected)
    r[1].fill_(1e-7)
    surface._compute_electronic_structure(mol, {})
    assert mol.cis_converged.tolist() == [True, False]
    assert mol.nac_dot[1] == 0
    mol.species = z.flip(1)
    with pytest.raises(ValueError, match="species order"):
        surface._compute_electronic_structure(mol, {})
