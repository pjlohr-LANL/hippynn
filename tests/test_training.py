"""Test high‑level training utilities."""

import copy
import os
import torch
import pytest

from conftest import ignore_sensitivity_warning, ignore_pin_memory_mps_warning

from hippynn.experiment.routines import (
    train_model,
    setup_and_profile,
    setup_and_train,
)


@ignore_sensitivity_warning
@ignore_pin_memory_mps_warning
def test_train_model(example_training_setup, temporary_directory):
    training_modules, database, setup_params = example_training_setup
    from hippynn.experiment.routines import setup_training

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


@ignore_sensitivity_warning
@ignore_pin_memory_mps_warning
def test_parameter_gradients_only(example_training_setup, input_nodes, temporary_directory):
    """The model trains as usual, but without the gradient of the loss with respect to positions."""
    from hippynn.experiment.routines import setup_training

    training_modules, database, setup_params = example_training_setup
    setup_params.device = "cpu"
    input_nodes[1].requires_grad = True
    initial_state = copy.deepcopy(training_modules.model.state_dict())
    results = []

    for parameter_gradients_only in [False, True]:

        def check_positions(batch_inputs, batch_model_outputs, batch_targets):
            positions = batch_inputs[database.inputs.index("coordinates")]
            assert (positions.grad is None) == parameter_gradients_only

        torch.manual_seed(0)
        training_modules.model.load_state_dict(initial_state)
        training_modules, controller, metric_tracker = setup_training(training_modules, setup_params)
        train_model(
            training_modules,
            database,
            controller,
            metric_tracker,
            callbacks=None,
            batch_callbacks=[check_positions],
            parameter_gradients_only=parameter_gradients_only,
        )
        results.append(copy.deepcopy(training_modules.model.state_dict()))

    for name, value in results[0].items():
        assert torch.equal(value, results[1][name])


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
