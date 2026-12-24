"""Test high‑level training utilities."""

import os
from contextlib import nullcontext

import torch
import pytest

from conftest import ignore_sensitivity_warning, ignore_pin_memory_mps_warning

from hippynn.experiment.routines import (
    train_model,
    setup_and_profile,
    setup_and_train,
    setup_training,
    training_loop,
)
from hippynn.experiment.step_functions import standard_step_fn


@ignore_sensitivity_warning
@ignore_pin_memory_mps_warning
def test_train_model(example_training_setup, temporary_directory):
    training_modules, database, setup_params = example_training_setup
    training_modules, controller, metric_tracker = setup_training(training_modules=training_modules, setup_params=setup_params)
    result_tracker = train_model(
        training_modules=training_modules,
        database=database,
        controller=controller,
        metric_tracker=metric_tracker,
        callbacks=None,
        batch_callbacks=None,
        store_all_better=False,
        store_best=False,
        store_every=0,
        quiet=True,
    )
    assert result_tracker is not None


@pytest.mark.parametrize("parameter_gradients_only", [False, True])
def test_force_step(parameter_gradients_only):
    class Harmonic(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.k = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, x):
            energy = self.k * x.square()
            return (-torch.autograd.grad(energy, x, create_graph=True)[0],)

    class ForceLoss(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, force):
            return (self.weight * force.square(),)

    model, loss = Harmonic(), ForceLoss()
    optimizer = torch.optim.SGD([{"params": model.parameters()}, {"params": loss.parameters()}], lr=0.125)
    position = torch.tensor(2.0, requires_grad=True)
    options = {"parameter_gradients_only": True} if parameter_gradients_only else {}
    standard_step_fn(optimizer, model, loss, [position], [], **options)

    # The loss is 4 weight k^2 x^2. Updating k requires differentiating the force.
    assert model.k.grad == 32
    assert model.k == -3
    assert loss.weight.grad == 16
    assert loss.weight == -1
    if parameter_gradients_only:
        assert position.grad is None
    else:
        assert position.grad == 16


@ignore_sensitivity_warning
@ignore_pin_memory_mps_warning
@pytest.mark.parametrize("fallback", [None, "batch callbacks", "optimizer"])
def test_parameter_gradients_only(example_training_setup, input_nodes, fallback):
    modules, database, params = example_training_setup
    input_nodes[1].requires_grad = True
    params.device = "cpu"
    params.batch_size = params.eval_batch_size = 32
    modules, controller, tracker = setup_training(modules, params)
    if fallback == "optimizer":
        controller.optimizer.param_groups[0]["params"].pop()

    positions = []

    def record_inputs(model, inputs, outputs):
        if model.training:
            positions.append(inputs[database.inputs.index("coordinates")])

    def check_callback(inputs, outputs, targets):
        assert inputs[database.inputs.index("coordinates")].grad is not None

    callbacks = [check_callback] if fallback == "batch callbacks" else None
    warning = pytest.warns(UserWarning, match=fallback) if fallback else nullcontext()
    with modules.model.register_forward_hook(record_inputs), warning:
        training_loop(
            modules, database, controller, tracker, callbacks=None, batch_callbacks=callbacks,
            store_all_better=False, store_best=False, store_every=0, quiet=True, parameter_gradients_only=True,
        )
    assert positions
    for position in positions:
        assert position.requires_grad
        assert (position.grad is not None) == bool(fallback)


@ignore_sensitivity_warning
@ignore_pin_memory_mps_warning
def test_setup_and_profile(example_training_setup, temporary_directory):
    training_modules, database, setup_params = example_training_setup
    trace_file = setup_and_profile(
        training_modules=training_modules, database=database, setup_params=setup_params, profile_epochs=1, batches_per_epoch=1
    )
    assert os.path.isfile(trace_file)


@ignore_sensitivity_warning
@ignore_pin_memory_mps_warning
def test_setup_and_train(example_training_setup, temporary_directory):
    training_modules, database, setup_params = example_training_setup
    metric_tracker = setup_and_train(training_modules=training_modules, database=database, setup_params=setup_params)
    assert metric_tracker is not None


@ignore_sensitivity_warning
@ignore_pin_memory_mps_warning
def test_test_model(example_training_setup, temporary_directory):
    # this function needs to be imported in an inner scope to avoid pytest automatically running it.
    from hippynn.experiment.routines import test_model

    training_modules, database, setup_params = example_training_setup
    evaluator = training_modules.evaluator
    # The evaluator defaults to device_fallback() (e.g. cuda), but the untrained model is still on CPU.
    evaluator.model_device = next(evaluator.model.parameters()).device
    metric_tracker = test_model(database, evaluator, when="example", batch_size=20)
    assert metric_tracker is not None
