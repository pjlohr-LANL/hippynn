"""
Tests of the LAMMPS ML-IAP Unified interface.

Most tests feed the interface a stand-in for the ``MLIAPData`` that LAMMPS passes it, so they need the ``lammps``
python package but not a LAMMPS build with ML-IAP. One test runs a real LAMMPS instance when the installed library
has the ``mliap`` pair style.
"""
import io

import numpy as np
import pytest
import torch

pytest.importorskip("lammps.mliap.mliap_unified_abc")

from hippynn.graphs import GraphModule, inputs, networks, physics, targets
from hippynn.interfaces.lammps_interface import MLIAPInterface

from conftest import ignore_sensitivity_warning

# Oxygen first: element_types follow possible_species, not atomic number.
SPECIES = [0, 8, 1]
ELEMENTS = ["O", "H"]
WATER_Z = [8, 1, 1]
WATER_R = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
WATER_ELEMS = [ELEMENTS.index("O"), ELEMENTS.index("H"), ELEMENTS.index("H")]


def energy_node(seed=0):
    return charge_model(seed)[0]


def charge_model(seed=0, n_interaction_layers=2):
    """An energy target and a charge target on one network."""
    torch.manual_seed(seed)
    species = inputs.SpeciesNode(db_name="Z")
    positions = inputs.PositionsNode(db_name="R")
    network = networks.Hipnn(
        "HIPNN",
        (species, positions),
        module_kwargs=dict(
            possible_species=SPECIES,
            n_features=8,
            n_sensitivities=8,
            dist_soft_min=0.5,
            dist_soft_max=2.5,
            dist_hard_max=3.0,
            n_interaction_layers=n_interaction_layers,
            n_atom_layers=1,
            sensitivity_type="inverse",
            resnet=True,
        ),
    )
    return targets.HEnergyNode("E", network), targets.HChargeNode("Q", network)


def predict(energy):
    """Energy and forces of the water molecule from the model itself."""
    species = energy.find_unique_relative(inputs.SpeciesNode)
    positions = energy.find_unique_relative(inputs.PositionsNode)
    forces = physics.GradientNode("F", (energy, positions), sign=-1)
    model = GraphModule([species, positions], [energy.system_energy, forces])
    coordinates = torch.tensor(WATER_R[None], dtype=torch.float32, requires_grad=True)
    total, force = model(torch.tensor([WATER_Z]), coordinates)
    return total.item(), force.detach().numpy()[0]


def water_pairs():
    """A full neighbor list of the isolated water molecule, with LAMMPS' displacement x[j] - x[i]."""
    pairs = [(i, j) for i in range(3) for j in range(3) if i != j]
    pair_i = np.array([i for i, _ in pairs], dtype=np.int32)
    pair_j = np.array([j for _, j in pairs], dtype=np.int32)
    return pair_i, pair_j, WATER_R[pair_j] - WATER_R[pair_i]


class StandInData:
    """What the CPU ``MLIAPData`` gives the interface for an isolated molecule: a full neighbor list, no ghosts."""

    def __init__(self):
        self.ntotal = self.nlistatoms = 3
        self.elems = np.asarray(WATER_ELEMS, dtype=np.int32)
        self.pair_i, self.pair_j, self.rij = water_pairs()
        self.npairs = len(self.pair_i)
        self.f = np.zeros((3, 3))
        self.energy = None
        self.eatoms = None
        self.not_picklable = lambda: None  # As LAMMPS' own data object isn't.

    def update_pair_forces(self, fij):
        # As LAMMPS' update_pair_forces does for local atoms.
        np.add.at(self.f, self.pair_i, fij)
        np.subtract.at(self.f, self.pair_j, fij)


class KokkosStandInData:
    """What the KOKKOS ``MLIAPData`` gives the interface when LAMMPS keeps its data on the CPU (e.g. KOKKOS OpenMP)."""

    def __init__(self):
        pair_i, pair_j, rij = water_pairs()
        self.ntotal = self.nlistatoms = 3
        self.elems = torch.tensor(WATER_ELEMS, dtype=torch.int32)
        self.pair_i, self.pair_j, self.rij = torch.tensor(pair_i), torch.tensor(pair_j), torch.tensor(rij)
        self.npairs = len(pair_i)
        self.eatoms = torch.zeros(3, dtype=torch.float64)
        self.f = torch.zeros(3, 3, dtype=torch.float64)
        self.energy = None
        self.pair_forces = []

    def update_pair_forces_cpu(self, fij):
        self.pair_forces.append(("cpu", fij.device.type))

    def update_pair_forces_gpu(self, fij):
        self.pair_forces.append(("gpu", fij.device.type))


KokkosStandInData.__module__ = "mliap_unified_couple_kokkos"


def unpickled(unified):
    """The interface as LAMMPS loads it, from a pickle."""
    buffer = io.BytesIO()
    torch.save(unified, buffer)
    buffer.seek(0)
    return torch.load(buffer, weights_only=False)


@ignore_sensitivity_warning
def test_mliap_matches_the_model_with_species_in_model_order():
    energy = energy_node()
    data = StandInData()
    MLIAPInterface(energy, ELEMENTS).compute_forces(data)
    expected_energy, expected_forces = predict(energy)
    assert data.energy == pytest.approx(expected_energy, abs=1e-5)
    assert data.eatoms.sum() == pytest.approx(expected_energy, abs=1e-5)
    np.testing.assert_allclose(data.f, expected_forces, atol=1e-5)


@ignore_sensitivity_warning
@pytest.mark.parametrize("has_list_counts", [True, False])
def test_mliap_refuses_interacting_ghosts_without_their_neighbors(has_list_counts):
    data = StandInData()
    data.nlocal = data.nlistatoms = 2
    if has_list_counts:
        data.natomneigh = data.nlistatoms
    owned_centers = data.pair_i < data.nlocal
    data.pair_i = data.pair_i[owned_centers]
    data.pair_j = data.pair_j[owned_centers]
    data.rij = data.rij[owned_centers]
    data.npairs = len(data.pair_i)

    multilayer = unpickled(MLIAPInterface(energy_node(), ELEMENTS))
    with pytest.raises(RuntimeError, match="interacting ghost atoms without ghost-centered neighbors"):
        multilayer.compute_forces(data)
    assert data.energy is None
    assert multilayer.mliap_data is None

    single_layer, _ = charge_model(n_interaction_layers=1)
    MLIAPInterface(single_layer, ELEMENTS).compute_forces(data)
    assert np.isfinite(data.energy)


@ignore_sensitivity_warning
def test_mliap_releases_the_lammps_data_after_an_error():
    unified = MLIAPInterface(energy_node(), ELEMENTS)

    def broken_graph(*inputs):
        raise RuntimeError("the model failed")

    unified.graph = broken_graph
    with pytest.raises(RuntimeError, match="the model failed"):
        unified.compute_forces(StandInData())
    assert unified.mliap_data is None
    unified.graph = MLIAPInterface(energy_node(), ELEMENTS).graph
    unpickled(unified)  # The LAMMPS data would make this fail.


@ignore_sensitivity_warning
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device for the model")
def test_mliap_writes_kokkos_results_to_the_device_of_the_lammps_data():
    energy = energy_node()
    unified = unpickled(MLIAPInterface(energy, ELEMENTS, model_device=torch.device("cuda")))
    data = KokkosStandInData()
    unified.compute_forces(data)
    expected_energy, _ = predict(energy)
    assert data.energy == pytest.approx(expected_energy, abs=1e-4)
    assert float(data.eatoms.sum()) == pytest.approx(expected_energy, abs=1e-4)
    assert data.pair_forces == [("cpu", "cpu")]



def model_charges(charges):
    species = charges.find_unique_relative(inputs.SpeciesNode)
    positions = charges.find_unique_relative(inputs.PositionsNode)
    model = GraphModule([species, positions], [charges.atom_charges])
    (values,) = model(torch.tensor([WATER_Z]), torch.tensor(WATER_R[None], dtype=torch.float32))
    return values.detach().numpy().reshape(-1)


@ignore_sensitivity_warning
def test_mliap_reports_atom_properties_of_the_local_atoms():
    energy, charges = charge_model()
    unified = MLIAPInterface(energy, ELEMENTS, atom_properties={"charges": charges.atom_charges})
    received = []
    unified.atom_property_callback = lambda values, data: received.append(values)
    unified.compute_forces(StandInData())
    np.testing.assert_allclose(unified.atom_property_values["charges"].numpy().reshape(-1), model_charges(charges),
                               atol=1e-6)
    assert received == [unified.atom_property_values]


@ignore_sensitivity_warning
def test_mliap_reports_multiple_channels_in_local_atom_order():
    energy, charges = charge_model()
    network = energy.find_unique_relative(networks.Hipnn)
    scores = network.feature_nodes[-1]
    prop = {"charges": charges.atom_charges, "scores": scores}
    plain, with_outputs = StandInData(), StandInData()
    # The last atom is a ghost. Preserve the input order of the two owned atoms.
    plain.nlistatoms = with_outputs.nlistatoms = 2
    MLIAPInterface(energy, ELEMENTS).compute_forces(plain)
    unified = MLIAPInterface(energy, ELEMENTS, atom_properties=prop)
    received = []
    unified.atom_property_callback = lambda values, data: received.append((values, data))
    unified.compute_forces(with_outputs)

    direct = GraphModule([energy.find_unique_relative(inputs.SpeciesNode),
                          energy.find_unique_relative(inputs.PositionsNode)], [charges.atom_charges, scores])
    expected = direct(torch.tensor([WATER_Z]), torch.tensor(WATER_R[None], dtype=torch.float32))
    assert len(received) == 1 and received[0][1] is with_outputs
    values = received[0][0]
    assert tuple(values) == tuple(prop)
    assert values["scores"].shape == (2, 8)
    for name, prediction in zip(prop, expected):
        torch.testing.assert_close(values[name], prediction[:2].detach())
    assert with_outputs.energy == pytest.approx(plain.energy)
    np.testing.assert_allclose(with_outputs.eatoms, plain.eatoms)
    np.testing.assert_allclose(with_outputs.f, plain.f)


@ignore_sensitivity_warning
def test_mliap_pickles_without_its_atom_property_callback():
    energy, charges = charge_model()
    unified = MLIAPInterface(energy, ELEMENTS, atom_properties={"charges": charges.atom_charges})
    unified.atom_property_callback = lambda values, data: None  # A lambda can't be pickled.
    loaded = unpickled(unified)
    assert loaded.atom_property_callback is None
    loaded.compute_forces(StandInData())
    np.testing.assert_allclose(loaded.atom_property_values["charges"].numpy().reshape(-1), model_charges(charges),
                               atol=1e-6)

@ignore_sensitivity_warning
def test_mliap_runs_in_lammps():
    from lammps import lammps

    lmp = lammps(cmdargs=["-log", "none", "-screen", "none", "-nocite"])
    try:
        if not lmp.has_style("pair", "mliap"):
            pytest.skip("this LAMMPS library has no mliap pair style")
        from lammps import mliap

        energy = energy_node()
        mliap.activate_mliappy(lmp)
        mliap.load_unified(MLIAPInterface(energy, ELEMENTS))
        lmp.commands_list(
            [
                "units metal",
                "atom_style atomic",
                "atom_modify map array",
                "boundary m m m",
                "region box block -5 5 -5 5 -5 5",
                "create_box 2 box",
                *(f"create_atoms {1 if z == 8 else 2} single {x} {y} {w}" for z, (x, y, w) in zip(WATER_Z, WATER_R)),
                "mass 1 15.999",
                "mass 2 1.008",
                "pair_style mliap unified EXISTS 0",
                "pair_coeff * * O H",
                "run 0",
            ]
        )
        expected_energy, expected_forces = predict(energy)
        assert lmp.get_thermo("pe") == pytest.approx(expected_energy, abs=1e-5)
        forces = np.array(lmp.gather_atoms("f", 1, 3)).reshape(-1, 3)
        np.testing.assert_allclose(forces, expected_forces, atol=1e-5)
    finally:
        lmp.close()
