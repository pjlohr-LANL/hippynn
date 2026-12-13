"""MLIAPInterface on a non-CPU model_device: direct Python construction vs a pickle round trip.

Hardware validation for the fork's integration/mliap-upstream branch only; not part of any upstream PR. It evaluates
the interface on the stand-in CPU MLIAPData from tests/test_lammps_interface.py (isolated water, no ghosts) and
compares the energy with the model's.

Usage (with the python of an environment that has the lammps package and torch with CUDA):

    python probe_device.py <hippynn checkout> cuda [<tests dir>]

<hippynn checkout> is the tree to test. <tests dir> defaults to <checkout>/tests; pass another tree's tests directory
for a checkout without tests/test_lammps_interface.py, such as upstream development. If lammps.mliap can't find
libpython, set DYLD_FALLBACK_LIBRARY_PATH (macOS) or LD_LIBRARY_PATH to the python's lib directory. On a device other
than CUDA, set HIPPYNN_USE_CUSTOM_KERNELS=pytorch: HIPPYNN's custom kernels assume that a non-CPU tensor is on CUDA.

Observed on Apple MPS with the PyTorch kernels (2026-12-13): upstream development and f1b1707 fail direct
construction with "indices should be either on cpu or on the same device as the indexed tensor", because __init__
left the graph and species_set on the CPU. Saving such an interface also moved it back to the CPU. From 30bb0db
(integration/mliap-upstream), direct construction, reuse after a save, and the pickle round trip all match the model.
Expected on CUDA and ROCm: the same.
"""
import io
import sys

checkout, device = sys.argv[1], sys.argv[2]
sys.path[:0] = [checkout, sys.argv[3] if len(sys.argv) > 3 else f"{checkout}/tests"]

import numpy as np
import torch

import test_lammps_interface as t
from hippynn.interfaces.lammps_interface import MLIAPInterface

energy = t.energy_node()
model_energy, _ = t.predict(energy)


def run(label, unified, data):
    if torch.device(device).type == "mps":  # MPS has no float64; CUDA takes LAMMPS' float64 arrays as they are.
        data.f = np.zeros((3, 3), dtype=np.float32)
        data.rij = data.rij.astype(np.float32)
    try:
        unified.compute_forces(data)
        print(f"  {label}: OK, |dE| = {abs(float(data.energy) - model_energy):.1e}")
    except Exception as error:
        print(f"  {label}: {type(error).__name__}: {str(error).splitlines()[0][:110]}")


direct = MLIAPInterface(energy, t.ELEMENTS, model_device=torch.device(device))
print(f"{checkout}: after direct construction, graph on {next(direct.graph.parameters()).device}, "
      f"species_set on {direct.species_set.device}")
run("direct construction", direct, t.StandInData())

buffer = io.BytesIO()
torch.save(MLIAPInterface(t.energy_node(), t.ELEMENTS, model_device=torch.device(device)), buffer)
buffer.seek(0)
run("after pickle round trip", torch.load(buffer, weights_only=False), t.StandInData())
