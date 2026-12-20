#!/usr/bin/env python3
"""
HiphopPredictorV3 -- v3-capable extension of HiphopPredictor.

Adds support for GAP-GATED scaled-NACR heads (`direct_vector_v3`): the v3 head
carries a SECOND per-pair InputNode `GAP{ij}` (= sE_j - sE_i, eV) alongside the
`GDV{ij}` input. The v2 predictor's `_graph_full` wires only [Z, R, GDV{p}...],
so building it against a v3 model raises ("output needs an unspecified input").
This class detects the GAP inputs and wires them, and supplies their values by
one of:

  gap_source="self"  : gap_ij = sE_j - sE_i from the model's OWN predicted
                        energies (self-consistent; the JOINT OOD path).
  gap_source="file"  : you pass gap={pair: (N,)} (e.g. frozen Model A's gaps ->
                        the DECOUPLED Model B composition path, or oracle gaps).

Backward compatible: a v2 model (no GAP inputs) behaves EXACTLY as the original
HiphopPredictor -- gap_source is ignored and no GAP graph is built.

Everything else (GDV file/forces, energy/force/dENACR outputs, conventions) is
inherited verbatim from the v2 design; see hiphop_predictor.py.

Developer: Ajay Khanna
LANL / Triad National Security, LLC.
"""

from __future__ import annotations

# Developer Information
# ---------------------
__developer__ = "Ajay Khanna"
__place__ = "LANL/Sergei Lab"
__date__ = "Sep-01-2026"
__project__ = "ml_namd"

import os
from pathlib import Path

import numpy as np
import torch

DEFAULT_OFFSET = -1391.422970121047  # eV, enol AcAc
ALL_PAIRS = ("12", "13", "14", "15", "23", "24", "25", "34", "35", "45")
EXPECTED_SPECIES = (8, 8, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1, 1, 1)
N_ATOMS = 15
MAX_STATE = 5


def build_gdv_from_forces(pairs, forces):
    """GDV_ij = F_i - F_j for 1-indexed excited-state pairs.

    forces: {state -> (N, N_ATOMS, 3) or (N, 3*N_ATOMS)} for the needed states.
    Subtracts in float64 then casts to float32 -- BITWISE-identical to
    `generate_gdv_data.py`. Returns {pair: (N, 3*n_atoms) float32}.
    """
    need = sorted({int(c) for p in pairs for c in p})
    if need and need[0] < 1:
        raise ValueError("GDV pairs are 1-indexed excited states; state 0 is never used")
    F = {s: np.asarray(forces[s], np.float64).reshape(len(forces[s]), -1) for s in need}
    return {p: (F[int(p[0])] - F[int(p[1])]).astype(np.float32, copy=False) for p in pairs}


def as_numpy(result):
    """Copy tensor outputs to the host only at the public NumPy boundary."""
    if isinstance(result, dict):
        return {key: as_numpy(value) for key, value in result.items()}
    return result.detach().cpu().numpy() if torch.is_tensor(result) else result


def pair_differences(pairs, values, *, forces=False):
    """Compute E_j - E_i or F_i - F_j on device using the training precision."""
    left = torch.stack([values[int(p[0])] for p in pairs]).double()
    right = torch.stack([values[int(p[1])] for p in pairs]).double()
    # genA rounds GDV to float32 *after* subtracting, even for float64 inference.
    diff = (left - right).flatten(2).float() if forces else right - left
    return dict(zip(pairs, diff.unbind(), strict=True))


class HiphopPredictorV3:
    def __init__(self, model_dir, head_module_dir, *, states=range(MAX_STATE + 1),
                 pairs=ALL_PAIRS, energies=True, forces=True, nacr=True,
                 allow_forces_gdv=True, energy_offset=DEFAULT_OFFSET,
                 device="auto", dtype="float64", force_states=None, expected_species=EXPECTED_SPECIES):
        self.expected_species = tuple(int(z) for z in expected_species)
        self.n_atoms = len(self.expected_species)
        self.states = sorted({int(s) for s in states})
        self.pairs = list(pairs)
        self.energies, self.forces, self.nacr = bool(energies), bool(forces), bool(nacr)
        self.offset = float(energy_offset)
        self.force_states = self.states if force_states is None else sorted(set(force_states))
        if not set(self.force_states).issubset(self.states):
            raise ValueError("force_states must be a subset of states")
        if not self.forces:
            self.force_states = []
        for s in self.states:
            if not 0 <= s <= MAX_STATE:
                raise ValueError(f"state {s} out of range 0..{MAX_STATE}")
        for p in self.pairs:
            if p not in ALL_PAIRS:
                raise ValueError(f"unknown pair {p!r}; valid: {ALL_PAIRS}")

        # Keep the reference FP64 backend unless the user selected another.
        if dtype == "float64":
            os.environ.setdefault("HIPPYNN_USE_CUSTOM_KERNELS", "False")

        # The custom head classes must be importable as TOP-LEVEL modules BEFORE
        # the unpickle (experiment_structure.pt references them by module path).
        # v3 pickles reference direct_nacr_head_v3 (which itself uses v2); import
        # all three that exist so both v2 and v3 checkpoints load.
        import sys
        sys.path.insert(0, str(Path(head_module_dir).resolve()))
        for _mod in ("direct_nacr_head", "direct_nacr_head_v2", "direct_nacr_head_v3"):
            try:
                __import__(_mod)
            except Exception:
                pass  # v1/v3 may be absent for pure-v2 checkpoints; that's fine

        try:
            from hippynn.experiment import load_model_from_active_directory
        except ImportError:  # Original ML-NAMD environment
            from hippynn.experiment import load_model_from_cwd as load_model_from_active_directory
        from hippynn.graphs import GraphModule
        from hippynn.tools import active_directory
        self._dtype = torch.float64 if dtype == "float64" else torch.float32
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        with active_directory(str(model_dir)):
            self._model = load_model_from_active_directory(map_location="cpu")
        self._model.eval()

        self._in = self._model.input_nodes
        self._out = self._model.nodes_to_compute

        gdv_needed = self.nacr and len(self.pairs) > 0

        # ---- detect GAP inputs (v3 gap-gated head) ----
        # A v3 model exposes one GAP{ij} InputNode per NACR pair. If present, the
        # dENACR outputs depend on it and it MUST be wired into _graph_full.
        gap_hits = [p for p in self.pairs if self._find(self._in, f"GAP{p}") is not None]
        if gap_needed := (gdv_needed and len(gap_hits) > 0):
            if len(gap_hits) != len(self.pairs):
                missing = [p for p in self.pairs if p not in gap_hits]
                raise ValueError(
                    f"model has GAP inputs for {gap_hits} but not {missing}; "
                    "inconsistent v3 head (expected a GAP input per NACR pair)")
        self._has_gap = bool(gap_needed)

        # ---- build the full graph ----
        outs, self._full_keys = [], []
        for s in self.states:
            if self.energies:
                outs.append(self._node(self._out, f"sE{s}")); self._full_keys.append(f"sE{s}")
        positions = self._node(self._in, "R")
        full_inputs = [self._node(self._in, "Z"), positions]

        # For a conventional Model A, differentiate only the requested states
        # and avoid building higher derivatives during propagation. Keep the
        # checkpoint's graph for other definitions of force (including sign).
        from hippynn.graphs.nodes.physics import GradientNode
        from hippynn.layers import excited

        self._multistate_forces = getattr(excited, "multistate_forces", None)
        force_nodes = [self._node(self._out, f"F{s}") for s in self.force_states]
        self._derive_forces = (
            self._multistate_forces is not None
            and self.energies
            and bool(force_nodes)
            and not gdv_needed
            and all(
                isinstance(node, GradientNode) and getattr(node, "sign", None) == -1
                and node.parents == (outs[self.states.index(s)], positions)
                for s, node in zip(self.force_states, force_nodes, strict=True)
            )
        )
        if self._derive_forces:
            self._force_indices = [self.states.index(s) for s in self.force_states]
        else:
            outs.extend(force_nodes)
            self._full_keys.extend(f"F{s}" for s in self.force_states)
        self._full_in_names = ["Z", "R"]
        if gdv_needed:
            for p in self.pairs:
                full_inputs.append(self._node(self._in, f"GDV{p}"))
                self._full_in_names.append(f"GDV{p}")
            if self._has_gap:
                for p in self.pairs:
                    full_inputs.append(self._node(self._in, f"GAP{p}"))
                    self._full_in_names.append(f"GAP{p}")
            for p in self.pairs:
                outs.append(self._node(self._out, f"dENACR{p}")); self._full_keys.append(f"dENACR{p}")
        if not outs:
            raise ValueError("nothing to compute (energies, forces and nacr all off)")

        # GraphModule raises if an output needs an unspecified input -> the prune
        # is self-validating (this is what caught the missing GAP input for v3).
        self._graph_full = GraphModule(full_inputs, outs).to(self.device, self._dtype)
        self._graph_full.eval()

        # ---- pair states (used by both forces-GDV and self-gap subgraphs) ----
        self._pair_states = sorted({int(c) for p in self.pairs for c in p}) if gdv_needed else []

        # Forces-only graph for self-consistent GDV (F for the states GDV needs).
        self._graph_force = None
        if gdv_needed and allow_forces_gdv:
            fouts = [self._node(self._out, f"F{s}") for s in self._pair_states]
            self._graph_force = GraphModule(
                [self._node(self._in, "Z"), self._node(self._in, "R")], fouts
            ).to(self.device, self._dtype)
            self._graph_force.eval()

        # Energy-only graph for self-consistent GAP (sE for the pair states). Only
        # buildable when the model HAS energy heads (joint); Model B (NACR-only)
        # has no sE -> gap_source="self" is unavailable there (use "file").
        self._graph_energy = None
        if self._has_gap and self.energies:
            eouts = [self._node(self._out, f"sE{s}") for s in self._pair_states]
            self._graph_energy = GraphModule(
                [self._node(self._in, "Z"), self._node(self._in, "R")], eouts
            ).to(self.device, self._dtype)
            self._graph_energy.eval()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _find(nodes, db_name):
        hits = [n for n in nodes if getattr(n, "db_name", None) == db_name]
        if len(hits) > 1:
            raise ValueError(f"expected <=1 node db_name={db_name!r}, found {len(hits)}")
        return hits[0] if hits else None

    def _node(self, nodes, db_name):
        n = self._find(nodes, db_name)
        if n is None:
            raise ValueError(f"expected 1 node db_name={db_name!r}, found 0")
        return n

    def predict(self, Z, R, **kwargs):
        """Return NumPy results. See predict_tensor for prediction options."""
        return as_numpy(self.predict_tensor(Z, R, **kwargs))

    def predict_tensor(self, Z, R, *, gdv_source="forces", gdv=None,
                gap_source="self", gap=None, check_species=True):
        """Predict for one or more geometries.

        gdv_source : "forces" (self-consistent) or "file" (gdv={pair:(N,3*n_atoms)}).
        gap_source : (v3 models only) "self" (gap from own predicted energies;
                     needs energy heads) or "file" (gap={pair:(N,)}). Ignored for
                     v2 models.

        Returns dict: out["sE"][s], out["E_abs"][s], out["gap"][s], out["F"][s],
        out["dENACR"][pair]. All arrays are detached tensors on the model device.
        """
        Zt = torch.as_tensor(Z, dtype=torch.long, device=self.device)
        if Zt.ndim not in (1, 2) or Zt.shape[-1] != self.n_atoms:
            raise ValueError(f"expected one or more systems of {self.n_atoms} atoms")
        Zt = Zt.reshape(-1, self.n_atoms)
        nframes = Zt.shape[0]
        # GraphModule.forward sets requires_grad in place. Keep the caller's
        # coordinates detached from this inference graph, including during MD.
        Rt = torch.as_tensor(R, dtype=self._dtype, device=self.device).detach().reshape(nframes, self.n_atoms, 3)
        if check_species:
            expected = Zt.new_tensor(self.expected_species).expand_as(Zt)
            if not torch.equal(Zt, expected):
                raise ValueError(f"species order differs from training order {list(self.expected_species)}")

        # ---- GDV ----
        gdv_arrays = {}
        if self.nacr and self.pairs:
            if gdv_source == "file":
                if gdv is None:
                    raise ValueError('gdv_source="file" needs gdv={pair:(N,3*n_atoms)}')
                gdv_arrays = {p: torch.as_tensor(gdv[p], device=self.device, dtype=self._dtype)
                              .detach().reshape(nframes, 3 * self.n_atoms) for p in self.pairs}
            elif gdv_source == "forces":  # every pair needs both forces
                if self._graph_force is None:
                    raise ValueError("this predictor was built with allow_forces_gdv=False")
                with torch.enable_grad():
                    fouts = self._graph_force(Zt, Rt)
                fdict = {s: o.detach() for s, o in zip(self._pair_states, fouts, strict=True)}
                gdv_arrays = pair_differences(self.pairs, fdict, forces=True)
            else:
                raise ValueError(f"gdv_source must be 'file' or 'forces', got {gdv_source!r}")

        # ---- GAP (v3 only) ----
        gap_arrays = {}
        if self._has_gap:
            if gap_source == "file":
                if gap is None:
                    raise ValueError('gap_source="file" needs gap={pair:(N,)}')
                gap_arrays = {p: torch.as_tensor(gap[p], dtype=torch.float64, device=self.device)
                              .detach().reshape(nframes) for p in self.pairs}
            elif gap_source == "self":
                if self._graph_energy is None:
                    raise ValueError(
                        'gap_source="self" needs energy heads; this model has none '
                        '(e.g. decoupled Model B) -> supply gap_source="file"')
                with torch.no_grad():
                    eouts = self._graph_energy(Zt, Rt)
                seg = {s: o.reshape(nframes) for s, o in zip(self._pair_states, eouts, strict=True)}
                gap_arrays = pair_differences(self.pairs, seg)
            else:
                raise ValueError(f"gap_source must be 'self' or 'file', got {gap_source!r}")

        # ---- full graph ----
        pool = {"Z": Zt, "R": Rt}
        pool.update({f"GDV{p}": v.to(self._dtype) for p, v in gdv_arrays.items()})
        pool.update({f"GAP{p}": v.to(self._dtype) for p, v in gap_arrays.items()})
        # Model B is a direct vector head. Only force graphs need autograd.
        with torch.set_grad_enabled(bool(self.force_states)):
            if self._derive_forces:
                Rt.requires_grad_()
            outs = self._graph_full(*(pool[n] for n in self._full_in_names))
            raw = {k: o.detach() for k, o in zip(self._full_keys, outs, strict=True)}
            if self._derive_forces:
                energies = torch.stack([value.reshape(nframes) for value in outs], dim=1)
                forces = self._multistate_forces(energies, Rt, states=self._force_indices, create_graph=False)
                for state, value in zip(self.force_states, forces.unbind(1), strict=True):
                    raw[f"F{state}"] = value.detach()

        # ---- assemble ----
        out = {"sE": {}, "E_abs": {}, "gap": {}, "F": {}, "dENACR": {}}
        if self.energies:
            for s in self.states:
                se = raw[f"sE{s}"].reshape(nframes)
                out["sE"][s] = se
                out["E_abs"][s] = se.double() + self.offset
            if 0 in self.states:
                for s in self.states:
                    out["gap"][s] = out["sE"][s].double() - out["sE"][0].double()
        for s in self.force_states:
            out["F"][s] = raw[f"F{s}"].reshape(nframes, self.n_atoms, 3)
        if self.nacr:
            for p in self.pairs:
                out["dENACR"][p] = raw[f"dENACR{p}"].reshape(nframes, 3 * self.n_atoms)
            if gap_arrays:
                out["gap_input"] = gap_arrays
        out["nframes"] = nframes
        out["gdv_source"] = gdv_source if (self.nacr and self.pairs) else None
        out["gap_source"] = (gap_source if self._has_gap else None)
        out["has_gap"] = self._has_gap
        return out

    def derivative_coupling(self, out, pair):
        """Recover d_ij = dENACR_ij / (E_j - E_i) using the model's own gap."""
        i, j = int(pair[0]), int(pair[1])
        if i not in self.states or j not in self.states:
            raise ValueError(f"need states {i} and {j} in self.states={self.states}")
        if torch.is_tensor(out["sE"][j]):
            gap = out["sE"][j].double() - out["sE"][i].double()
            return out["dENACR"][pair].double() / gap[:, None]
        gap = (out["sE"][j].astype(np.float64) - out["sE"][i].astype(np.float64))[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            return out["dENACR"][pair].astype(np.float64) / gap
