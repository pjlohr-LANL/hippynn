"""Compare matching MI250X GCD and A100 benchmark results, including the original MI250X CSVs."""
import argparse
import csv
import json
import math
from pathlib import Path

# A case must have the same inputs on both devices. The chosen implementation can differ.
SHAPES = ("layer", "width", "atoms", "degree", "option")
TABLES = {
    "wide.csv": (SHAPES, ("median_ms", "cold_ms")),
    "orders.csv": (SHAPES, ("median_ms", "cold_ms")),
    "first.csv": (("batch", "pairs", "features", "mode"), ("postmix_ms", "premix_ms")),
    "summary.csv": (("batch", "model", "variant"), ("median_ms", "first_ms")),
}


def read_cases(path, keys, timings):
    cases = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in keys)
            if key in cases:
                raise ValueError(f"{path} has duplicate case {key}")
            if row.get("finite", "True") != "True" or not 0 <= float(row["max_rel_l2"]) < 1e-4:
                raise ValueError(f"{path} failed numerical checks for {key}")
            for column in timings:
                ms = float(row[column])
                if not math.isfinite(ms) or ms <= 0:
                    raise ValueError(f"{path} has invalid {column} for {key}")
            cases[key] = row
    if not cases:
        raise ValueError(f"No cases in {path}")
    return cases


def compare(mi250x, a100, output):
    if mi250x.resolve() == a100.resolve():
        raise ValueError("Supply two different result directories")
    for root, expected in ((mi250x, "mi250x"), (a100, "a100")):
        metadata = root / "device.json"
        if metadata.exists():
            if json.loads(metadata.read_text())["target"] != expected:
                raise ValueError(f"Expected {expected} results in {root}")
        else:
            print(f"No device.json in {root}. Confirm {expected} hardware and precision from the run log.")

    tables = {}
    for filename, (keys, timings) in TABLES.items():
        amd = read_cases(mi250x / filename, keys, timings)
        nv = read_cases(a100 / filename, keys, timings)
        if amd.keys() != nv.keys():
            raise ValueError(f"Unmatched {filename} cases: {sorted(amd.keys() ^ nv.keys())[:5]}")
        rows = []
        for key, left in amd.items():
            right = nv[key]
            row = dict(zip(keys, key))
            for column in timings:
                row["mi250x_" + column] = left[column]
                row["a100_" + column] = right[column]
                row[column + "_mi250x_over_a100"] = float(left[column]) / float(right[column])
            for column in ("choice", "automatic", "peak_bytes", "vs_base", "all_over_selected", "max_rel_l2"):
                if column in left:
                    row["mi250x_" + column] = left[column]
                    row["a100_" + column] = right[column]
            rows.append(row)
        tables[filename] = rows

    output.mkdir(parents=True, exist_ok=False)
    for filename, rows in tables.items():
        with (output / filename).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(filename, len(rows), "matched cases")
    print("Timing ratios above 1 favor the A100. Ratios below 1 favor one MI250X GCD.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mi250x", type=Path)
    parser.add_argument("a100", type=Path)
    parser.add_argument("output", type=Path, help="New directory for the four side-by-side CSVs")
    compare(**vars(parser.parse_args()))
