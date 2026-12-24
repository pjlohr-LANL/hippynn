"""Check the force training example against separate coordinate derivatives."""

from pathlib import Path

import pytest
import torch

from hippynn import custom_kernels, settings


@pytest.fixture
def example(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import force_training
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        custom_kernels.clear_caches()
        yield force_training
        custom_kernels.clear_caches()


@pytest.mark.parametrize("network", ["hipnn", "vec", "quad", "hop"])
@pytest.mark.parametrize("states", [1, 4])
@pytest.mark.parametrize("schedule", ["postmix", "premix", "heuristic", "auto"])
def test_force_step(example, monkeypatch, network, states, schedule):
    monkeypatch.setattr(settings, "INTERACTION_SCHEDULE", schedule)
    modules, names = example.build_model(network, states)
    model = modules.model.double()
    data = example.dimers(states, dtype=torch.float64)
    result = model(*(data[key] for key in names["inputs"]))
    values = {node.db_name: value for node, value in zip(model.nodes_to_compute, result, strict=True)}

    shared = model.get_module(model.unique_node_from_name("shared"))
    heads = [model.get_module(model.unique_node_from_name(f"head{i}")) for i in range(states)]
    real = data["Z"] != 0
    expected = 2e-5 * sum(p.square().sum() for p in shared.regularization_params())
    force_terms = []
    for i in range(states):
        energy = values[f"E{i}"]
        grad, = torch.autograd.grad(energy.sum(), data["R"], create_graph=True)
        torch.testing.assert_close(values[f"F{i}"], -grad)
        residual = (-grad - data[f"F{i}"])[real]
        for error in (energy - data[f"E{i}"], residual):
            expected = expected + error.square().mean().sqrt() + error.abs().mean()
        force_terms.append((values[f"F{i}"] - data[f"F{i}"])[real].square().mean())
        # A fictitious target at the padding atom must have no effect on the actual step.
        data[f"F{i}"][~real] = 1000

    # Energy fitting can mask a disconnected force graph. Check each block independently.
    for block in (shared, *heads):
        params = [p for p in block.parameters() if p.requires_grad]
        grads = torch.autograd.grad(sum(force_terms), params, allow_unused=True, retain_graph=True)
        assert any(g is not None and g.abs().max() > 0 for g in grads)

    before = {p: p.detach().clone() for p in model.parameters() if p.requires_grad}
    reference = torch.autograd.grad(expected, tuple(before))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    objective = example.train_step(modules, names, optimizer, data)
    torch.testing.assert_close(objective, expected.detach(), rtol=1e-10, atol=1e-11)
    for p, gradient in zip(before, reference, strict=True):
        torch.testing.assert_close(p.grad, gradient, rtol=1e-9, atol=1e-10)
    for block in (shared, *heads):
        assert any(p in before and not torch.equal(p, before[p]) for p in block.parameters())
    assert data["R"].grad is None
