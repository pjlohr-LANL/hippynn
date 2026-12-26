"""
Nodes for excited state modeling.
"""
from typing import Tuple
import torch

from ...layers import excited as excited_layers
from .. import IdxType, find_unique_relative
from .base import AutoModule, SingleNode, ExpandParents, MultiNode
from .loss import _BaseCompareLoss
from .tags import Energies, HAtomRegressor, Network, AtomIndexer


class NACRNode(AutoModule, SingleNode):
    """
    Compute the non-adiabatic coupling vector multiplied by the energy difference
    between two states.
    """

    input_names = "charges i", "charges j", "coordinates", "energy i", "energy j"
    auto_module_class = excited_layers.NACR

    def __init__(self, name: str, parents: Tuple, module="auto", module_kwargs=None, **kwargs):
        """Automatically build the node for calculating NACR * ΔE between two states i
        and j.

        :param name: name of the node
        :type name: str
        :param parents: parents of the NACR node in the sequence of (charges i, \
                charges j, positions, energy i, energy j)
        :type parents: Tuple
        :param module: _description_, defaults to "auto"
        :type module: str, optional
        :param module_kwargs: keyword arguments passed to the corresponding layer,
            defaults to None
        :type module_kwargs: dict, optional
        """

        self.module_kwargs = {}
        if module_kwargs is not None:
            self.module_kwargs.update(module_kwargs)
        charges1, charges2, positions, energy1, energy2 = parents
        positions.requires_grad = True
        self.index_state = IdxType.Systems
        # self.index_state = positions.index_state
        parents = (
            charges1.main_output,
            charges2.main_output,
            positions,
            energy1.main_output,
            energy2.main_output,
        )
        super().__init__(name, parents, module=module, **kwargs)


class NACRMultiStateNode(AutoModule, SingleNode):
    """
    Compute the non-adiabatic coupling vector multiplied by the energy difference
    between all pairs of states.
    """

    input_names = "charges", "coordinates", "energies"
    auto_module_class = excited_layers.NACRMultiState

    def __init__(self, name, parents, module="auto", module_kwargs=None, **kwargs):
        """Automatically build the node for calculating NACR * ΔE between all pairs of
        states.

        :param name: name of the node
        :type name: str
        :param parents: parents of the NACR node in the sequence of (charges, \
                positions, energies)
        :type parents: Tuple
        :param module: _description_, defaults to "auto"
        :type module: str, optional
        :param module_kwargs: keyword arguments passed to the corresponding layer,
            defaults to None
        :type module_kwargs: dict, optional
        """

        self.module_kwargs = {}
        if module_kwargs is not None:
            self.module_kwargs.update(module_kwargs)
        charges, positions, energies = parents
        positions.requires_grad = True
        self.index_state = IdxType.Systems
        # self.index_state = positions.index_state
        parents = (
            charges.main_output,
            positions,
            energies.main_output,
        )
        super().__init__(name, parents, module=module, **kwargs)


class LocalEnergyNode(Energies, ExpandParents, HAtomRegressor, MultiNode):
    """
    Predict a localized energy, with contributions from implicitly computed atoms.
    """

    input_names = "hier_features", "system_index", "atom index", "n_systems", "n_atoms_max"
    output_names = "mol_energy", "atom_energy", "atom_preenergy", "atom_probabilities", "atom_propensities"
    main_output_name = "mol_energy"
    output_index_states = IdxType.Systems, IdxType.Atoms, IdxType.Atoms, IdxType.Atoms, IdxType.Atoms
    auto_module_class = excited_layers.LocalEnergy

    @parent_expander.match(Network)
    def expansion0(self, net, *, purpose, **kwargs):
        pdindexer = find_unique_relative(net, AtomIndexer, why_desc=purpose)
        return net, pdindexer

    @parent_expander.match(Network, AtomIndexer)
    def expansion1(self, net, pdindexer, **kwargs):
        return net, pdindexer.system_index, pdindexer.atom_index, pdindexer.n_systems, pdindexer.n_atoms_max

    parent_expander.assertlen(5)

    def __init__(self, name, parents, first_is_interacting=False, module="auto", **kwargs):
        parents = self.expand_parents(parents)
        self.module_kwargs = {"first_is_interacting": first_is_interacting}
        super().__init__(name, parents, module=module, **kwargs)

    def auto_module(self):
        network = find_unique_relative(self, Network).torch_module
        return self.auto_module_class(network.feature_sizes, **self.module_kwargs)


def _mae_with_phases(predict: torch.Tensor, true: torch.Tensor):
    """MAE with phases

    :param predict: predicted values
    :type predict: torch.Tensor
    :param true: true values
    :type true: torch.Tensor
    :return: MAE with phases
    :rtype: torch.Tensor
    """

    errors = torch.minimum(
        torch.linalg.norm(true - predict, ord=1, dim=-1),
        torch.linalg.norm(true + predict, ord=1, dim=-1),
    )
    # errors = absolute_errors(predict, true)
    return torch.sum(errors) / predict.numel()


def _mse_with_phases(predict: torch.Tensor, true: torch.Tensor):
    """MSE with phases

    :param predict: predicted values
    :type predict: torch.Tensor
    :param true: true values
    :type true: torch.Tensor
    :return: MSE with phases
    :rtype: torch.Tensor
    """

    errors = torch.minimum(
        torch.linalg.norm(true - predict, dim=-1),
        torch.linalg.norm(true + predict, dim=-1),
    )
    # errors = absolute_errors(predict, true) ** 2
    return torch.sum(errors**2) / predict.numel()


def _minimum_over_state_phases(errors_plus: torch.Tensor, errors_minus: torch.Tensor):
    """Choose one sign for each state, to minimize the error of each molecule summed over
    all pairs of states. The sign of a pair is the product of the signs of its states.

    :param errors_plus: errors if the sign of the pair is +1, shape (n_molecules, n_pairs)
    :type errors_plus: torch.Tensor
    :param errors_minus: errors if the sign of the pair is -1, shape (n_molecules, n_pairs)
    :type errors_minus: torch.Tensor
    :return: errors, shape (n_molecules,)
    :rtype: torch.Tensor
    """

    n_pairs = errors_plus.shape[1]
    n_states = round((1 + (1 + 8 * n_pairs) ** 0.5) / 2)
    i, j = torch.triu_indices(n_states, n_states, offset=1, device=errors_plus.device)
    if len(i) != n_pairs:
        raise ValueError(f"Expected the couplings between all pairs of states, but got {n_pairs} pairs.")
    # flipping all the states changes nothing, so the last state is never flipped
    choices = torch.arange(2 ** (n_states - 1), device=errors_plus.device)
    flipped = (choices[:, None] >> torch.arange(n_states, device=errors_plus.device)) % 2
    # errors shape: n_molecules, n_choices, n_pairs
    errors = torch.where(flipped[:, i] == flipped[:, j], errors_plus[:, None], errors_minus[:, None])
    return errors.sum(dim=2).min(dim=1).values


def _mae_with_joint_phases(predict: torch.Tensor, true: torch.Tensor):
    """MAE with one phase for each state

    :param predict: predicted values, shape (n_molecules, n_pairs, n_components)
    :type predict: torch.Tensor
    :param true: true values
    :type true: torch.Tensor
    :return: MAE with one phase for each state
    :rtype: torch.Tensor
    """

    errors = _minimum_over_state_phases(
        torch.abs(true - predict).sum(dim=2),
        torch.abs(true + predict).sum(dim=2),
    )
    return torch.sum(errors) / predict.numel()


def _mse_with_joint_phases(predict: torch.Tensor, true: torch.Tensor):
    """MSE with one phase for each state

    :param predict: predicted values, shape (n_molecules, n_pairs, n_components)
    :type predict: torch.Tensor
    :param true: true values
    :type true: torch.Tensor
    :return: MSE with one phase for each state
    :rtype: torch.Tensor
    """

    errors = _minimum_over_state_phases(
        torch.square(true - predict).sum(dim=2),
        torch.square(true + predict).sum(dim=2),
    )
    return torch.sum(errors) / predict.numel()


class MAEPhaseLoss(_BaseCompareLoss, op=_mae_with_phases):
    pass


class MSEPhaseLoss(_BaseCompareLoss, op=_mse_with_phases):
    pass


class MAEJointPhaseLoss(_BaseCompareLoss, op=_mae_with_joint_phases):
    pass


class MSEJointPhaseLoss(_BaseCompareLoss, op=_mse_with_joint_phases):
    pass
