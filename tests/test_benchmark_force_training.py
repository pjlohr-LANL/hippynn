"""Exercise the benchmark without imposing a performance threshold."""

import argparse
import json
from pathlib import Path

import torch

from hippynn import custom_kernels, settings


def test_force_benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import benchmark_force_training as benchmark

    data = benchmark.make_batch(2, 5, 4)
    for i in range(4):
        torch.testing.assert_close(data[f"F{i}"].sum(dim=1), torch.zeros(2, 3))

    args = argparse.Namespace(network="vec", states=4, device="cpu", batch=2, atoms=5,
                              width=8, warmups=1, steps=2, seed=42)
    monkeypatch.setattr(settings, "INTERACTION_SCHEDULE", "heuristic")
    with torch.random.fork_rng(devices=[]):
        result = benchmark.measure(args)
    custom_kernels.clear_caches()
    json.dumps(result, allow_nan=False)
    assert len(result["samples_ms"]) == args.steps
    assert result["q1_ms"] <= result["median_ms"] <= result["q3_ms"]
    assert result["frames_s"] == 1000 * args.batch / result["median_ms"]
    assert len(result["layers"]) == 2
    assert all(layer["order"] in {"postmix", "premix"} for layer in result["layers"])
    assert "allocated_bytes" not in result
