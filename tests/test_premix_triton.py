"""Check triton dispatch and tile selection without launching a GPU kernel."""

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


def test_default_premix_uses_active_indexmul(monkeypatch):
    """The global backend can be Triton while the default premix still uses indexmul."""
    from hippynn import settings
    from hippynn._settings_setup import INITIAL_SETTINGS
    from hippynn.custom_kernels import indexmul_operations
    from hippynn.custom_kernels.registry import PremixKernels

    monkeypatch.setattr(settings, "USE_PREMIX_KERNELS", INITIAL_SETTINGS["USE_PREMIX_KERNELS"])
    choice = PremixKernels.select_implementation("triton")
    assert choice.mixmsg is indexmul_operations.mixmsg
    assert choice.angsum is indexmul_operations.angsum


def test_grouped_dispatch(premix, monkeypatch):
    """Only float32 GPU tables within the padded size limit use the grouped kernels."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    missing = object()
    monkeypatch.setattr(premix.indexmul_operations, "mixmsg", lambda *_: missing)
    monkeypatch.setattr(premix.indexmul_operations, "angsum", lambda *_: missing)
    with FakeTensorMode():
        rows = torch.empty(7, dtype=torch.long, device="cuda")
        x = torch.empty(7, 20, device="cuda")
        q = torch.empty(5, 20, 128, device="cuda")
        y = premix.mixmsg(x, q, rows)
        assert y.shape == (7, 128)
        assert premix.angsum(x, y, rows, 5).shape == q.shape
        assert premix.mixmsg(x.double(), q.double(), rows) is missing
        assert premix.angsum(x.double(), y.double(), rows, 5) is missing
        assert premix.mixmsg(x, q.new_empty((5, 20, 129)), rows) is missing
        assert premix.angsum(x, y.new_empty((7, 129)), rows, 5) is missing
        assert premix.mixmsg(x.cpu(), q.cpu(), rows.cpu()) is missing
        assert premix.angsum(x.cpu(), y.cpu(), rows.cpu(), 5) is missing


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
