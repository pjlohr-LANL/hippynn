"""Check triton dispatch and tile selection without launching a GPU kernel."""

from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def premix(monkeypatch):
    pytest.importorskip("triton")
    from hippynn.custom_kernels.registry import PremixKernels

    # On a CPU host this import would otherwise register an unavailable GPU backend.
    monkeypatch.setattr(PremixKernels, "_registered_implementations", PremixKernels._registered_implementations.copy())
    from hippynn.custom_kernels.tensor_env import premix_triton

    return premix_triton


def test_invalid_premix_operands(premix):
    """Malformed inputs must fail before the custom op infers shapes from the index and table."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        x = torch.empty(7, 4, device="cuda")
        y = torch.empty(7, 8, device="cuda")
        table = torch.empty(5, 4, 8, device="cuda")
        rows = torch.empty(7, dtype=torch.int32, device="cuda")
        with pytest.raises(ValueError, match="n_dist"):
            premix.mixmsg(x, table[:, :3], rows)
        with pytest.raises(ValueError, match="n_dist"):
            premix.mixmsg(x, table[0], rows)
        with pytest.raises(ValueError, match="n_pairs"):
            premix.angsum(x, y[:-1], rows, 5)
        with pytest.raises(ValueError, match="n_pairs"):
            premix.angsum(x, y.unsqueeze(1), rows, 5)
        for invalid in (rows[:-1], rows[:, None], rows.float(), rows.cpu()):
            with pytest.raises(ValueError, match="index|indices"):
                premix.mixmsg(x, table, invalid)
            with pytest.raises(ValueError, match="index|indices"):
                premix.angsum(x, y, invalid, 5)
        for invalid in (y.double(), y.cpu()):
            with pytest.raises(TypeError, match="dtype and device"):
                premix.angsum(x, invalid, rows, 5)
        for n_atoms in (-1, 0):
            with pytest.raises(ValueError, match="atom count"):
                premix.angsum(x, y, rows, n_atoms)
        with pytest.raises(TypeError, match="integer"):
            premix.angsum(x, y, rows, 1.5)


def test_compiled_premix_validation(premix):
    """A valid compiled call must not let a subsequent invalid batch bypass validation."""
    torch.compiler.reset()
    x = torch.randn(7, 4)
    table = torch.randn(5, 4, 8)
    rows = torch.arange(7) % 5
    mixmsg = torch.compile(premix.mixmsg, backend="eager", dynamic=True)
    angsum = torch.compile(premix.angsum, backend="eager", dynamic=True)
    y = mixmsg(x, table, rows)
    assert angsum(x, y, rows, 5).shape == table.shape
    with pytest.raises(ValueError, match="n_dist"):
        mixmsg(x, table[:, :3], rows)
    with pytest.raises(ValueError, match="n_pairs"):
        angsum(x, y[:-1], rows, 5)


def test_row_dot_widths(premix, monkeypatch):
    monkeypatch.setattr(premix, "_MIN_DOT_K", 16)
    assert premix._row_blocks(5, 3, False, False) == (8, 4)
    assert premix._row_blocks(5, 3, True, False) == (8, 16)
    assert premix._row_blocks(5, 3, False, True) == (16, 4)
    assert premix._row_blocks(5, 3, True, True) == (16, 16)
    assert premix._supported(4, 256)
    assert not premix._supported(4, 257)
    assert not premix._supported(257, 4)

    monkeypatch.setattr(premix, "_MIN_DOT_K", 1)
    assert premix._row_blocks(5, 3, True, True) == (8, 4)
    assert premix._supported(4, 257)
    assert premix._supported(257, 4)


def test_wide_features(premix, monkeypatch):
    """Time only wide tables, once per operation and size bucket, with no GPU launches."""
    widths = []

    def record(table, left, right, compute, rows, n_rows):
        widths.append((table if right is None else right).shape[-1])
        return premix._empty_products(table, left, right, compute, rows, n_rows, True)

    # Use CPU tensors and keep the same table size limit as the GPU kernels.
    supported = premix._supported

    def cpu_supported(n_left, n_right, *operands):
        return supported(n_left, n_right) and all(t.dtype == torch.float32 for t in operands)

    monkeypatch.setattr(premix, "_supported", cpu_supported)
    timer = Mock(return_value=premix._tiled_products)
    stream = Mock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(premix, "_time_schedules", timer)
    monkeypatch.setattr(premix, "_wide_cache", {})
    monkeypatch.setattr(premix, "pair_products", premix._wide_products)
    monkeypatch.setattr(premix, "_grouped_products", record)
    monkeypatch.setattr(premix.indexmul_operations, "mixmsg", lambda *_: None)
    monkeypatch.setattr(premix.settings, "USE_PREMIX_KERNELS", "auto")
    monkeypatch.setattr(premix.settings, "TRITON_AUTOTUNE", "fast")
    rows = torch.arange(7) % 5
    sense = torch.empty(7, 20, dtype=torch.float32)
    table = torch.empty(5, 20, 321, dtype=torch.float32)
    assert premix.mixmsg(sense.double(), table.double(), rows) is None
    stream.is_capturing.return_value = True
    assert premix.mixmsg(sense, table, rows) is None
    timer.assert_not_called()
    stream.is_capturing.return_value = False
    messages = premix.mixmsg(sense, table, rows)
    assert messages.shape == (7, 321)
    assert widths == [128, 128, 65]
    premix.mixmsg(sense[:-1], table, rows[:-1])
    assert timer.call_count == 1

    timer.return_value = premix._indexmul_products
    assert premix.mixmsg(sense, table[..., :150], rows) is None
    assert timer.call_count == 2
    premix.settings.TRITON_AUTOTUNE = "off"
    assert premix.mixmsg(sense, table, rows) is None
    angular = torch.empty(7, 16, dtype=torch.float32)
    result = premix.triton_tiled_premix_kernels.angsum(angular, messages, rows, 5)
    assert result.shape == (5, 16, 321)
    assert widths[-2:] == [256, 65]
    assert timer.call_count == 2


@pytest.mark.parametrize("level", ["off", "fast", "moderate", "full"])
def test_table_dot_tiles(premix, monkeypatch, level):
    monkeypatch.setattr(premix, "_MIN_DOT_K", 16)
    monkeypatch.setattr(premix, "tuning_parameters", lambda _: (level, 32, False))
    args = dict(LEFT=True, RIGHT_BLOCK=256)
    configs = premix._prune_row_products(premix._CONFIGS, args, COMPUTE_TABLE=True)
    assert configs and all(c.kwargs["PAIR_BLOCK"] >= 16 for c in configs)
    # Neither the explicit pair kernel nor a row calculation without a table
    # output reduces over pairs. They can still use smaller blocks.
    assert any(c.kwargs["PAIR_BLOCK"] < 16 for c in premix._prune_pair_products(premix._CONFIGS, args))
    assert any(c.kwargs["PAIR_BLOCK"] < 16 for c in premix._prune_row_products(premix._CONFIGS, args, COMPUTE_TABLE=False))

    monkeypatch.setattr(premix, "_MIN_DOT_K", 1)
    monkeypatch.setattr(premix, "tuning_parameters", lambda _: (level, 64, False))
    configs = premix._prune_row_products(premix._CONFIGS, args, COMPUTE_TABLE=True)
    assert any(c.kwargs["PAIR_BLOCK"] == 8 for c in configs)
