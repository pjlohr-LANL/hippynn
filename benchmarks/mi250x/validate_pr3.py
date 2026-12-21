"""Compare saved forces with selected forces in short PySEQM trajectories."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

import numpy as np


KIT = Path(__file__).resolve().parent
VERSIONS = {
    "reference": "8edb99ad204ca77da11b9f601db7b7e19b022c18",
    "selected": "6a11238fd2083fa8b2d1d19b45d3c8a66d3905ad",
}
ADAPTER = "25ca5855abbbc748ba4edaa074db21c7618a8cd7"


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model-a", "model-b", "coords", "velocities", "species"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--charge-model", type=Path, help="Optional checkpoint with an all-pairs NACRMultiStateNode")
    p.add_argument("--charge-coords", type=Path)
    p.add_argument("--charge-species", type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=3)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--seed", type=int, default=422)
    p.add_argument("--output", type=Path, required=True, help="New aggregate JSON file")
    a = p.parse_args(argv)
    if a.start < 0 or min(a.count, a.steps) < 1:
        p.error("Require nonnegative start and positive count and steps")
    if (a.charge_coords or a.charge_species) and not (a.charge_model and a.charge_coords and a.charge_species):
        p.error("Supply both charge input arrays with --charge-model")
    return a


def export(root, rev, *paths):
    # Extract only the requested source, independently of the local working tree.
    with tempfile.TemporaryFile() as archive:
        subprocess.run(["git", "archive", rev, *paths], cwd=KIT.parents[1], stdout=archive, check=True)
        archive.seek(0)
        with tarfile.open(fileobj=archive) as source:
            source.extractall(root, filter="data")


def compare(reference, selected):
    if set(reference) != set(selected):
        raise ValueError("Different trajectory outputs")
    errors = {}
    for key in reference:
        x, y = reference[key], selected[key]
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(f"{key}: shape or dtype changed")
        if x.dtype.kind in "biu":
            if not np.array_equal(x, y):
                raise ValueError(f"{key}: discrete events or states changed")
            continue
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError(f"{key}: nonfinite data")
        if key == "signed_gaps" and (np.any(x == 0) or not np.array_equal(np.sign(x), np.sign(y))):
            raise ValueError("Zero or sign change in an excited-state gap")
        errors[key] = float(np.abs(x - y).max())
        if not np.allclose(x, y, atol=1e-8, rtol=1e-6):
            raise ValueError(f"{key}: maximum absolute difference {errors[key]:.4g}")
    return errors


def main():
    args = arguments(sys.argv[1:])
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        scripts = "examples/ml_namd/scripts"
        export(root, ADAPTER, scripts + "/fssh_mlip", scripts + "/training")
        for name, rev in VERSIONS.items():
            export(root / name, rev, "hippynn")
            paths = [str(root / name), str(root / scripts / "fssh_mlip"), os.getenv("PYTHONPATH", "")]
            env = dict(
                os.environ, PYTHONPATH=os.pathsep.join(filter(None, paths)), PYTHONDONTWRITEBYTECODE="1",
                HIPPYNN_USE_CUSTOM_KERNELS="False", HIPPYNN_USE_ENV_KERNELS="pytorch_raw",
                HIPPYNN_USE_TENSOR_ENV_KERNELS="auto", HIPPYNN_USE_INDEXMUL_KERNELS="auto",
                HIPPYNN_USE_POLYNOMIAL_KERNELS="auto", HIPPYNN_INTERACTION_SCHEDULE="auto",
            )
            subprocess.run([sys.executable, str(KIT / "pyseqm_trial.py"), str(root / name), *sys.argv[1:]],
                           env=env, check=True)
        with np.load(root / "reference/trace.npz") as ref, np.load(root / "selected/trace.npz") as sel:
            errors = compare(ref, sel)
            events = sel["events"]
        info = json.loads((root / "selected/device.json").read_text())
        if info != json.loads((root / "reference/device.json").read_text()):
            raise RuntimeError("Different execution environments")
    summary = dict(status="pass", versions=VERSIONS, adapter=ADAPTER, device=info,
                   start=args.start, trajectories=args.count, steps=args.steps, timestep_fs=0.1, seed=args.seed,
                   hop_events=len(events), accepted_hops=int(events[:, 4].sum()),
                   charge_pairs="checked" if args.charge_model else "not tested",
                   max_abs_error=errors, atol=1e-8, rtol=1e-6)
    with args.output.open("x") as out:
        json.dump(summary, out, indent=2)
        out.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
