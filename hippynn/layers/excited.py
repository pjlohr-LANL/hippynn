from itertools import combinations

import torch
from . import indexers
from torch import Tensor


def multistate_forces(energies: Tensor, positions: Tensor, *, states=None, create_graph=True, chunk_size=1):
    """Return negative energy gradients in the requested state order.

    The systems in a batch must be independent. Sum over systems before
    differentiating to avoid forming a full batch-by-batch Jacobian.

    :param energies: (systems, states) computed with coordinate gradients enabled
    :param positions: (systems, atoms, 3) input to the energy calculation
    :param states: zero-based energy columns, by default all columns
    :param create_graph: keep derivatives for force training. False releases the
        shared graph after the last state, for use at the end of inference.
    :param chunk_size: states per reverse pass. Values above one require
        batching support in the model's backward operations and use more memory.
    :return: forces of shape (systems, selected states, atoms, 3)
    """
    if energies.ndim != 2 or positions.ndim != 3 or positions.shape[-1] != 3 or positions.shape[0] != energies.shape[0]:
        raise ValueError("Expected energies (systems, states) and positions (systems, atoms, 3)")
    if type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer")
    states = tuple(range(energies.shape[1])) if states is None else tuple(states)
    if not states or any(type(s) is not int or not 0 <= s < energies.shape[1] for s in states):
        raise ValueError("Expected one or more zero-based state indices in range")

    totals = energies.sum(dim=0)
    gradients = []
    for start in range(0, len(states), chunk_size):
        chunk = states[start : start + chunk_size]
        retain = create_graph or start + len(chunk) < len(states)
        if len(chunk) == 1:
            grad, = torch.autograd.grad(totals[chunk[0]], positions, create_graph=create_graph, retain_graph=retain)
            gradients.append(grad.unsqueeze(1))
        else:
            # Seed only the selected outputs, one vector-Jacobian product per state.
            selected = torch.stack([totals[s] for s in chunk])
            grad, = torch.autograd.grad(
                selected, positions, grad_outputs=torch.eye(len(chunk), device=totals.device, dtype=totals.dtype),
                is_grads_batched=True, create_graph=create_graph, retain_graph=retain,
            )
            gradients.append(grad.transpose(0, 1))
    return -torch.cat(gradients, dim=1)


class NACR(torch.nn.Module):
    """
    Compute NAC vector * ΔE. Originally in hippynn.layers.physics.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        charges1: Tensor,
        charges2: Tensor,
        positions: Tensor,
        energy1: Tensor,
        energy2: Tensor,
    ):
        dE = energy2 - energy1
        nacr = torch.autograd.grad(
            charges2, [positions], grad_outputs=[charges1], create_graph=True
        )[0].reshape(len(dE), -1)
        return nacr * dE


class NACRMultiState(torch.nn.Module):
    """
    Compute (E_j - E_i) q_i · ∂q_j/∂R for selected state pairs.

    :param n_target: number of charge and energy channels to consider.
    :param pairs: ordered sequence of distinct zero-based pairs (i, j) with
        i < j. By default use all pairs in upper-triangular order.
    :param create_graph: keep derivatives for training. Set False for inference,
        still computing charges with coordinate gradients enabled.
    :param chunk_size: pairs per reverse pass. Values above one require
        batching support in the model's backward operations and use more memory.
    :return: tensor of shape (n_systems, n_pairs, 3 * n_atoms).
    """

    def __init__(self, n_target=1, *, pairs=None, create_graph=True, chunk_size=1):
        super().__init__()
        if type(n_target) is not int or n_target < 1:
            raise ValueError("n_target must be a positive integer")
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        self.n_target = n_target
        self.chunk_size = chunk_size
        self.create_graph = create_graph
        self._set_pairs(pairs)

    def _set_pairs(self, pairs):
        if pairs is None:
            pairs = combinations(range(self.n_target), 2)
        else:
            try:
                pairs = tuple(tuple(pair) for pair in pairs)
            except TypeError as exc:
                raise ValueError("Expected a sequence of state pairs") from exc
            if not pairs:
                raise ValueError("pairs must be nonempty")
            for pair in pairs:
                if (
                    len(pair) != 2
                    or any(type(i) is not int for i in pair)
                    or not 0 <= pair[0] < pair[1] < self.n_target
                ):
                    raise ValueError(f"Expected a pair of integers 0 <= i < j < {self.n_target}, got {pair}")
            if len(set(pairs)) != len(pairs):
                raise ValueError("pairs must be distinct")

        # Python integers avoid device synchronizations when indexing charges.
        self.pairs = tuple(pairs)
        indices = torch.tensor(self.pairs, dtype=torch.long).reshape(-1, 2).T.contiguous()
        self.register_buffer("_pair_indices", indices, persistent=False)

    def __setstate__(self, state):
        super().__setstate__(state)
        if not hasattr(self, "pairs"):  # Models saved before pair selection.
            self.create_graph = True
            self.chunk_size = 1
            self._set_pairs(None)

    def forward(self, charges: Tensor, positions: Tensor, energies: Tensor):
        if not self.pairs:
            return positions.new_empty((positions.shape[0], 0, positions.shape[1] * positions.shape[2]))
        if not self.create_graph:
            energies = energies.detach()
        first, second = self._pair_indices.to(energies.device)
        dE = energies.index_select(-1, second) - energies.index_select(-1, first)
        nacr_ij = []
        for start in range(0, len(self.pairs), self.chunk_size):
            chunk = self.pairs[start : start + self.chunk_size]
            batched = len(chunk) > 1
            if batched:
                # Each seed contains q_i in just the column for q_j.
                outputs = charges
                seeds = charges.new_zeros((len(chunk), *charges.shape))
                for k, (i, j) in enumerate(chunk):
                    seeds[k, ..., j] = charges[..., i]
            else:
                i, j = chunk[0]
                outputs, seeds = charges[..., j], charges[..., i]
            nacr = torch.autograd.grad(
                outputs,
                positions,
                grad_outputs=seeds,
                is_grads_batched=batched,
                create_graph=self.create_graph,
                retain_graph=True,  # Other graph nodes may still need the shared network.
            )[0]
            nacr_ij.append(nacr.transpose(0, 1) if batched else nacr.unsqueeze(1))
        return torch.cat(nacr_ij, dim=1).flatten(2) * dE.unsqueeze(-1)


class LocalEnergy(torch.nn.Module):
    def __init__(self, feature_sizes, first_is_interacting=False):

        super().__init__()
        self.first_is_interacting = first_is_interacting
        if first_is_interacting:
            feature_sizes = feature_sizes[1:]

        self.feature_sizes = feature_sizes

        self.summer = indexers.MolSummer()
        self.n_terms = len(feature_sizes)
        biases = (first_is_interacting, *(True for _ in range(self.n_terms - 1)))

        self.layers = torch.nn.ModuleList(torch.nn.Linear(nf, 1, bias=bias) for nf, bias in zip(feature_sizes, biases, strict=True))
        self.players = torch.nn.ModuleList(torch.nn.Linear(nf, 1, bias=False) for nf in feature_sizes)
        self.ninf = float("-inf")

    def forward(self, all_features, system_index, atom_index, n_molecules, n_atoms_max):
        """
        :param all_features: list of feature tensors
        :param system_index: which molecule is the atom
        :param atom_index: which atom in the molecule is that atom
        :param n_molecules: total number of molecules in the batch
        :param n_atoms_max: maximum number of atoms in the batch
        :return: contributed_energy, atom_energy, atom_preenergy, prob, propensity
        """

        if self.first_is_interacting:
            all_features = all_features[1:]

        partial_preenergy = [lay(x) for x, lay in zip(all_features, self.layers, strict=True)]
        atom_preenergy = sum(partial_preenergy)
        partial_potentials = [lay(x) for x, lay in zip(all_features, self.players, strict=True)]
        propensity = sum(partial_potentials)  # Keep in mind that this has shape (natoms,1)

        # This segment does not need gradients, we are constructing the subtraction parameters for softmax
        # which results in a calculation that does not under or overflow; the result is most accurate this way
        # But actually invariant to the subtraction used, so it does not require a grad.
        # It's a standard SoftMax technique, however, the implementation is not built into pytorch for
        # the molecule/atom framework.
        with torch.autograd.no_grad():
            propensity_sysatom = all_features[0].new_full((n_molecules, n_atoms_max, 1), self.ninf)
            propensity_sysatom[system_index, atom_index] = propensity
            propensity_norms = propensity_sysatom.max(dim=1)[0]  # first element is max vals, 2nd is max position
            propensity_norm_atoms = propensity_norms[system_index]

        propensity_normed = propensity - propensity_norm_atoms

        # Calculate probabilities with molecule version of softmax
        relative_prob = torch.exp(propensity_normed)
        z_factor_permol = self.summer(relative_prob, system_index, n_molecules)
        atom_zfactor = z_factor_permol[system_index]
        prob = relative_prob / atom_zfactor

        # Find molecular sum
        atom_energy = prob * atom_preenergy
        contributed_energy = self.summer(atom_energy, system_index, n_molecules)

        return contributed_energy, atom_energy, atom_preenergy, prob, propensity
