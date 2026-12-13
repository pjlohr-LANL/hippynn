"""Summarize run_benchmarks.sh's results and check that the variants of each setting computed the same thing.

    python compare_benchmarks.py bench-cuda-<time>.jsonl

Hardware validation for the fork's integration/mliap-upstream branch only; not part of any upstream PR. Groups the
cases by requested kernels, LAMMPS mode and atom count. Within a group, every variant must have the same model weights
(model_hash), active kernels, precision and LAMMPS version, potential energies that agree to --rtol, and one force
evaluation per step. Prints, per case: the median ms per step, its ratio to upstream's (or the first variant's), the
median HIPPYNN ms per step, and the torch synchronizations of one step. Exits 1 if a check fails.
"""
import argparse
import json
import math
import sys

parser = argparse.ArgumentParser()
parser.add_argument("results")
parser.add_argument("--rtol", type=float, default=1e-5, help="relative tolerance on the potential energies")
args = parser.parse_args()

with open(args.results) as handle:
    rows = [json.loads(line) for line in handle if line.startswith("{")]
cases = [row for row in rows if "median_ms_per_step" in row]
problems = [f"crashed: {row['case']} (log {row['log']})" for row in rows if row.get("status") == "CRASH"]

groups = {}
for row in cases:
    key = (row.get("kernels_requested"), row["case"]["lammps"], row["case"]["atoms"])
    groups.setdefault(key, []).append(row)


def close(a, b):
    return math.isclose(a, b, rel_tol=args.rtol, abs_tol=args.rtol)


def syncs(row):
    counts = row["torch_syncs"]
    return ", ".join(f"{k} {v}" for k, v in counts.items() if not k.endswith("to device")) or "none"


print(f"{'kernels':8} {'lammps':6} {'atoms':>6}  {'variant':12} {'ms/step':>8} {'ratio':>6} {'hippynn':>8}  syncs")
for (kernels, mode, atoms), group in groups.items():
    reference = next((row for row in group if row["label"] == "upstream"), group[0])
    for field in ("model_hash", "kernels", "dtype", "lammps"):
        values = {str(row[field]) for row in group}
        if len(values) > 1:
            problems.append(f"{kernels} {mode} {atoms}: {field} differs between variants: {sorted(values)}")
    for row in group:
        name = f"{row['label']}+{row['case']['outputs']}"
        for field in ("pe_start", "pe_end"):
            if not close(row[field], reference[field]):
                problems.append(f"{kernels} {mode} {atoms} {name}: {field} {row[field]!r}, "
                                f"not {reference[field]!r} as in {reference['label']}")
        if row["evaluations_per_step"] != 1:
            problems.append(f"{kernels} {mode} {atoms} {name}: {row['evaluations_per_step']} evaluations per step")
        ratio = row["median_ms_per_step"] / reference["median_ms_per_step"]
        print(f"{kernels:8} {mode:6} {atoms:>6}  {name:12} {row['median_ms_per_step']:8.3f} {ratio:6.3f} "
              f"{row['median_hippynn_ms_per_step']:8.3f}  {syncs(row)}")

if problems:
    print("\n".join(["", "Problems:", *problems]))
    sys.exit(1)
print(f"\n{len(cases)} cases; the variants of each setting computed the same thing.")
