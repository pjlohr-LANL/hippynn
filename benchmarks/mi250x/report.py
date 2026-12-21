"""Compare whole-model outputs and timings with the common baseline."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

root = Path(sys.argv[1])
rows = []
for base in sorted(root.glob("base3-*.json")):
    batch = base.stem.split("-")[-1]
    reference = {r["case"]: r for r in json.loads(base.read_text())}
    with np.load(base.with_suffix(".npz")) as ref:
        for variant in ("base3", "kernel3", "species3", "both3"):
            stem = root / (variant + "-" + batch)
            records = {r["case"]: r for r in json.loads(stem.with_suffix(".json").read_text())}
            assert records.keys() == reference.keys()
            with np.load(stem.with_suffix(".npz")) as values:
                assert set(values.files) == set(ref.files)
                for name,r in records.items():
                    assert r["pairs"] == reference[name]["pairs"]
                    def error(actual, expected):
                        x, y = actual.astype(float), expected.astype(float)
                        return float(np.linalg.norm(x-y)/max(1e-12, np.linalg.norm(y)))
                    keys = [k for k in ref.files if k.startswith(name + "_")]
                    errors = [error(values[k], ref[k]) for k in keys]
                    assert len(keys) == (2 if name.endswith("_ground") else 3)
                    selected_speed = ""
                    if name.endswith("_all"):
                        errors += [error(values[k], values[k.replace("_all_", "_selected_")]) for k in keys]
                        selected_speed = r["median_ms"]/records[name.replace("_all", "_selected")]["median_ms"]
                    rows.append(dict(batch=batch, model=name, variant=variant, first_ms=r["first_ms"],
                                     median_ms=r["median_ms"], peak_bytes=r["peak_allocated_bytes"],
                                     vs_base=reference[name]["median_ms"]/r["median_ms"],
                                     all_over_selected=selected_speed, max_rel_l2=max(errors),
                                     finite=bool(np.isfinite(errors).all())))
assert rows, "Missing model results"
with (root/"summary.csv").open("w",newline="") as f:
    w=csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("Model comparisons",len(rows),"maximum relative L2",max(r["max_rel_l2"] for r in rows))
if not all(r["finite"] and r["max_rel_l2"] < 1e-4 for r in rows):
    raise SystemExit("Investigate numerical differences in summary.csv before interpreting timings")
