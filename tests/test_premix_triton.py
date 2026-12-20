"""Check Triton premix dispatch, tile selection and wide-table derivatives."""

import pytest
import torch

from conftest import requires_cuda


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


def test_tiled_mixmsg_dispatch(premix, monkeypatch):
    """Only opt-in, supported float32 tables should use two launches."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    def record(sense, table, rows):
        widths.append(table.shape[2])
        return sense.new_empty((len(rows), table.shape[2]))

    widths = []
    monkeypatch.setattr(premix, "_mixmsg_tile", record)
    monkeypatch.setattr(premix.indexmul_operations, "mixmsg", lambda *_: None)
    with FakeTensorMode():
        sense = torch.empty(7, 20, device="cuda")
        table = torch.empty(5, 20, 145, device="cuda")
        wider = torch.empty(5, 20, 257, device="cuda")
        rows = torch.empty(7, dtype=torch.int32, device="cuda")
        assert premix.mixmsg(sense, table, rows) is None
        assert premix.tiled_mixmsg(sense, wider, rows) is None
        assert premix.tiled_mixmsg(sense.double(), table.double(), rows) is None
        assert premix.tiled_mixmsg(sense, table, rows).shape == (7, 145)
        assert widths == [128, 17]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
def test_wide_mixmsg_derivatives(device, monkeypatch):
    """Exercise the same split on CPU and, when available, the registered grouped GPU kernel."""
    from hippynn.custom_kernels import indexmul_operations
    from hippynn.custom_kernels.registry import PremixKernels

    gen = torch.Generator().manual_seed(0)
    rows = torch.arange(67) % 4  # repeated indices and an empty atom
    data = [torch.randint(-1, 2, shape, generator=gen) for shape in ((67, 20), (5, 145, 20), (67, 145))]

    def derivatives(fn, device):
        x, table, weights = (t.to(device, torch.float32).requires_grad_() for t in data)
        result = fn(x, table.transpose(1, 2), rows.to(device))
        grads = torch.autograd.grad(result, (x, table), weights, create_graph=True)
        second = torch.autograd.grad(sum(g.square().sum() for g in grads), (x, table, weights))
        return [t.cpu() for t in (result, *grads, *second)]

    def reference(x, table, rows):
        return torch.einsum("pk,pka->pa", x, table[rows])

    if device == "cpu":
        def tiled(x, table, rows):
            return indexmul_operations._mixmsg_by_feature(x, table, rows, width=128, kernel=reference)
    else:
        pytest.importorskip("triton")
        monkeypatch.setattr(indexmul_operations, "mixmsg", lambda *_: pytest.fail("Unexpected indexmul fallback"))
        tiled = PremixKernels.get_implementation("triton_tiled").mixmsg
    torch.testing.assert_close(derivatives(tiled, device), derivatives(reference, "cpu"), atol=0, rtol=0)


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
