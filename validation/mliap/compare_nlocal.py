"""Compare PR 2 (baseline) and PR 3 (optimized) from run_nlocal_benchmark.sh's results.

    python compare_nlocal.py nlocal-cuda-<time>.jsonl [more results files] [--csv summary.csv]

Several results files, such as separate jobs for plain and KOKKOS LAMMPS, are compared together; each setting's two
variants must come from the same file, so that they ran back to back on the same node.

Hardware validation for the fork's validation/mliap-nlocal branch only; not part of any upstream PR. Groups the
cases by requested kernels, LAMMPS mode, atom count and number of per-atom outputs, and checks, within each group:
- the setup is the same for both variants: model weights (model_hash), active kernels, precision, LAMMPS and torch
  versions and GPU; each variant comes from a single commit, and the two commits differ;
- one force evaluation per step;
- numerical agreement, per round: the potential energy, forces and per-atom outputs of the --check-file evaluation,
  and the potential energies after warm-up and after the timed steps, agree between the variants to --rtol relative
  to the largest magnitude of each quantity. The same differences between rounds of one variant are printed as the
  run-to-run floor (nonzero where GPU reductions are nondeterministic).

Then it prints, for each group:
- reads: the interface's scalar reads of one step (the host waits PR 3 targets), baseline -> optimized;
- waits: every torch operation that makes the host wait in that step (scalar reads, data-dependent shapes, copies to
  the host, interface and model), baseline -> optimized; and, on CUDA and ROCm, PyTorch's own count of synchronizing
  calls (cuda_sync_warnings);
- each variant's ms per step: the median over rounds of each process's median block, with the lowest and highest;
- change: the optimized time over the baseline time of the same round, as a percentage, median and range over rounds,
  and in how many rounds the optimized variant was faster; the same for the time inside HIPPYNN's compute_forces.
A "!" marks a group where the optimized variant was slower in every round and its median change is above +1%.
Exits 1 if a check fails or a case crashed.
"""
import argparse
import csv
import json
import math
import os
import statistics
import sys

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("results", nargs="+")
parser.add_argument("--rtol", type=float, default=1e-5,
                    help="tolerance on differences between the variants, relative to each quantity's largest magnitude")
parser.add_argument("--csv", help="write one summary row per group to this file")
args = parser.parse_args()

rows = []
for results in args.results:
    with open(results) as handle:
        rows += [dict(json.loads(line), source=results) for line in handle if line.startswith("{")]
cases = [row for row in rows if "median_ms_per_step" in row]
problems = [f"crashed: {row['case']} (log {row['log']})" for row in rows if row.get("status") == "CRASH"]
notes = []
LABELS = ("baseline", "optimized")

commits = {label: {row["hippynn_commit"] for row in cases if row["label"] == label} for label in LABELS}
for label, found in commits.items():
    if len(found) != 1:
        problems.append(f"{label}: {len(found)} commits ({sorted(map(str, found))}), not one")
if commits["baseline"] and commits["baseline"] == commits["optimized"]:
    problems.append(f"baseline and optimized are the same commit, {commits['baseline']}")

groups = {}
for row in cases:
    key = (row["kernels_requested"], row["case"]["lammps"], row["case"]["atoms"], row["case"]["outputs"])
    rounds_of = groups.setdefault(key, {}).setdefault(row["label"], {})
    if row["round"] in rounds_of:
        problems.append(f"{key} {row['label']}: round {row['round']} appears twice; give each job its own rounds")
    rounds_of[row["round"]] = row


def check_path(row):
    path = row["check_file"]
    if not os.path.exists(path):  # Relative to where the benchmark ran; try next to the results.
        path = os.path.join(os.path.dirname(os.path.abspath(row["source"])), path)
    return path


def differences(a, b):
    """Largest difference of each quantity between two check files, relative to its largest magnitude in ``a``."""
    with np.load(check_path(a)) as first, np.load(check_path(b)) as second:
        if sorted(first.files) != sorted(second.files):
            return {"files": math.inf}
        result = {}
        for name in first.files:
            x, y = first[name].astype(np.float64), second[name].astype(np.float64)
            if x.shape != y.shape:
                result[name] = math.inf
                continue
            scale = max(float(np.max(np.abs(x))), 1e-30)
            result[name] = float(np.max(np.abs(x - y))) / scale
        return result


def relative(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-30)


def waits(counts):
    return sum(v for k, v in counts.items() if not k.endswith("to device"))


def interface_reads(counts):
    return counts.get("interface: scalar read", 0)


def single(values, what, where):
    found = {json.dumps(v, sort_keys=True) for v in values}
    if len(found) > 1:
        notes.append(f"{where}: {what} varies between rounds: {sorted(found)}")
    return values[0]


def spread(values):
    return statistics.median(values), min(values), max(values)


summary = []
for key in sorted(groups, key=lambda k: (k[0], k[1], k[2], k[3])):
    kernels, mode, atoms, outputs = key
    where = f"{kernels} {mode} {atoms} atoms {outputs} outputs"
    by_label = groups[key]
    if set(by_label) != set(LABELS):
        problems.append(f"{where}: only {sorted(by_label)}")
        continue
    rounds = sorted(set(by_label["baseline"]) & set(by_label["optimized"]))
    for r in rounds:
        if by_label["baseline"][r]["source"] != by_label["optimized"][r]["source"]:
            problems.append(f"{where} round {r}: the variants come from different results files")
    every = [row for label in LABELS for row in by_label[label].values()]
    for field in ("model_hash", "kernels", "dtype", "lammps", "torch", "hip", "gpu"):
        values = {str(row.get(field)) for row in every}
        if len(values) > 1:
            problems.append(f"{where}: {field} differs: {sorted(values)}")
    for row in every:
        if row["evaluations_per_step"] != 1:
            problems.append(f"{where} {row['label']} round {row['round']}: "
                            f"{row['evaluations_per_step']} evaluations per step")

    # Numerical agreement between the variants, round by round, and the run-to-run floor within each variant.
    worst = {}
    for r in rounds:
        base, opt = by_label["baseline"][r], by_label["optimized"][r]
        for name, d in differences(base, opt).items():
            worst[name] = max(worst.get(name, 0.0), d)
        for field in ("pe_start", "pe_end"):
            worst[field] = max(worst.get(field, 0.0), relative(base[field], opt[field]))
    for name, d in worst.items():
        if not d <= args.rtol:
            problems.append(f"{where}: {name} differs between the variants by {d:.2e} relative (> {args.rtol:g})")
    floor = 0.0
    for label in LABELS:
        first, *others = [by_label[label][r] for r in sorted(by_label[label])]
        for other in others:
            floor = max(floor, *differences(first, other).values())

    # Synchronizations: deterministic, so the same in every round.
    syncs = {label: single([by_label[label][r]["torch_syncs"] for r in sorted(by_label[label])],
                           "torch_syncs", f"{where} {label}") for label in LABELS}
    warnings = {label: single([by_label[label][r]["cuda_sync_warnings"] for r in sorted(by_label[label])],
                              "cuda_sync_warnings", f"{where} {label}") for label in LABELS}

    # Times: each process's median block; across rounds the median, lowest and highest; paired change per round.
    ms = {label: [by_label[label][r]["median_ms_per_step"] for r in rounds] for label in LABELS}
    hippynn_ms = {label: [by_label[label][r]["median_hippynn_ms_per_step"] for r in rounds] for label in LABELS}
    change = [100 * (o / b - 1) for b, o in zip(ms["baseline"], ms["optimized"])]
    hippynn_change = [100 * (o / b - 1) for b, o in zip(hippynn_ms["baseline"], hippynn_ms["optimized"])]
    block_spread = max(100 * (max(row["ms_per_step"]) / min(row["ms_per_step"]) - 1) for row in every)
    faster = sum(c < 0 for c in change)
    flag = "!" if faster == 0 and statistics.median(change) > 1 else ""
    summary.append({
        "kernels": kernels, "lammps": mode, "atoms": atoms, "outputs": outputs, "rounds": len(rounds),
        "interface_reads_baseline": interface_reads(syncs["baseline"]),
        "interface_reads_optimized": interface_reads(syncs["optimized"]),
        "waits_baseline": waits(syncs["baseline"]), "waits_optimized": waits(syncs["optimized"]),
        "cuda_sync_warnings_baseline": None if warnings["baseline"] is None else sum(warnings["baseline"].values()),
        "cuda_sync_warnings_optimized": None if warnings["optimized"] is None else sum(warnings["optimized"].values()),
        "ms_baseline": spread(ms["baseline"]), "ms_optimized": spread(ms["optimized"]),
        "change_pct": spread(change), "faster_rounds": faster,
        "hippynn_ms_baseline": spread(hippynn_ms["baseline"]), "hippynn_ms_optimized": spread(hippynn_ms["optimized"]),
        "hippynn_change_pct": spread(hippynn_change),
        "largest_block_spread_pct": block_spread,
        "max_difference": max(worst.values()) if worst else None, "run_to_run_floor": floor, "flag": flag,
        "syncs_baseline": syncs["baseline"], "syncs_optimized": syncs["optimized"],
    })


def fmt(triple, digits=3):
    median, low, high = triple
    return f"{median:.{digits}f} [{low:.{digits}f}-{high:.{digits}f}]"


def pct(triple):
    median, low, high = triple
    return f"{median:+.1f}% [{low:+.1f}, {high:+.1f}]"


print(f"{'kernels':8} {'lammps':6} {'atoms':>6} {'out':>3}  {'reads':>6} {'waits':>7} {'cuda':>7}  "
      f"{'baseline ms/step':>24} {'optimized ms/step':>24}  {'change':>22} {'faster':>6}  {'hippynn change':>22}")
for s in summary:
    cuda = "-" if s["cuda_sync_warnings_baseline"] is None else \
        f"{s['cuda_sync_warnings_baseline']}->{s['cuda_sync_warnings_optimized']}"
    print(f"{s['kernels']:8} {s['lammps']:6} {s['atoms']:>6} {s['outputs']:>3}  "
          f"{s['interface_reads_baseline']}->{s['interface_reads_optimized']:<3} "
          f"{s['waits_baseline']:>3}->{s['waits_optimized']:<3} {cuda:>7}  "
          f"{fmt(s['ms_baseline']):>24} {fmt(s['ms_optimized']):>24}  {pct(s['change_pct']):>22} "
          f"{s['faster_rounds']:>2}/{s['rounds']:<3}  {pct(s['hippynn_change_pct']):>22} {s['flag']}")

print("\nWith more per-atom outputs: interface scalar reads removed, and median change in time per step")
settings = sorted({(s["kernels"], s["lammps"], s["atoms"]) for s in summary})
counts = sorted({s["outputs"] for s in summary})
print(f"{'kernels':8} {'lammps':6} {'atoms':>6}  " + "  ".join(f"{f'{n} outputs':>18}" for n in counts))
for setting in settings:
    cells = []
    for n in counts:
        s = next((s for s in summary if (s["kernels"], s["lammps"], s["atoms"], s["outputs"]) == (*setting, n)), None)
        if s is None:
            cells.append(f"{'-':>18}")
        else:
            removed = s["interface_reads_baseline"] - s["interface_reads_optimized"]
            cells.append(f"{removed:>3} reads {s['change_pct'][0]:+6.1f}% ")
    print(f"{setting[0]:8} {setting[1]:6} {setting[2]:>6}  " + "  ".join(cells))

if summary:
    print(f"\nLargest difference between the variants: {max(s['max_difference'] for s in summary):.2e} relative "
          f"(tolerance {args.rtol:g}); largest run-to-run difference within a variant: "
          f"{max(s['run_to_run_floor'] for s in summary):.2e}. Largest spread between one process's timing blocks: "
          f"{max(s['largest_block_spread_pct'] for s in summary):.1f}%.")

if args.csv:
    with open(args.csv, "w", newline="") as handle:
        writer = csv.writer(handle)
        header = ["kernels", "lammps", "atoms", "outputs", "rounds", "interface_reads_baseline",
                  "interface_reads_optimized", "waits_baseline", "waits_optimized", "cuda_sync_warnings_baseline",
                  "cuda_sync_warnings_optimized"]
        triples = ["ms_baseline", "ms_optimized", "change_pct", "hippynn_ms_baseline", "hippynn_ms_optimized",
                   "hippynn_change_pct"]
        tail = ["faster_rounds", "largest_block_spread_pct", "max_difference", "run_to_run_floor", "flag",
                "syncs_baseline", "syncs_optimized"]
        writer.writerow(header + [f"{t}_{p}" for t in triples for p in ("median", "min", "max")] + tail)
        for s in summary:
            writer.writerow([s[h] for h in header] + [v for t in triples for v in s[t]]
                            + [json.dumps(s[t]) if isinstance(s[t], dict) else s[t] for t in tail])
    print(f"Summary: {args.csv}")

if notes:
    print("\n".join(["", "Notes:", *notes]))
if problems:
    print("\n".join(["", "Problems:", *problems]))
    sys.exit(1)
print(f"\n{len(cases)} cases in {len(summary)} groups; the variants computed the same thing.")
