"""
triton implementation of mixmsg and angsum for GPU.

Both operations and all of their derivatives are sums over the same product. Let X
denote a quantity with a few components k for each pair p, e.g. the sensitivities,
and M a quantity with many components a for each pair, e.g. the messages. Let Q be
a table with both indices for each atom, and let r = rows[p] be the atom whose
table we use for pair p. Then we have::

    0: Q[r,k,a] = sum_{p: rows[p]=r} X[p,k] M[p,a]    (angsum)
    1: X[p,k]   = sum_a Q[rows[p],k,a] M[p,a]         (angdot)
    2: M[p,a]   = sum_k Q[rows[p],k,a] X[p,k]         (mixmsg)

In the backwards pass we put the gradient of the loss in place of the output and
compute the other two sums. Both need the same table and one of the same pair
quantities, so we compute them together rather than calling indexmul twice.

An atom usually has many neighbors. In row_products_kernel, each program loads the
table of one atom and multiplies it by blocks of pairs, so we don't have to load it
again for every pair. This also gives us the sum over the pairs of an atom without
atomic adds. If k takes only a few values, there is less to gain from sharing the table.
Then we can use pair_products_kernel, which doesn't need the pairs sorted by atom.

The table and its gradient have to fit in the registers of one program. For larger
tables we time splitting the feature dimension against the active indexmul.
Other floating point types use indexmul.
"""

from functools import partial
from itertools import product

import torch
from torch import Tensor
import triton
import triton.language as tl

from ... import custom_kernels, settings
from .. import indexmul_operations
from ..interaction_sums import _time_schedules, _wide_cache
from ..registry import PremixKernels
from ..utils import _lock_device, csr_pointers_cached, register_autotuner, register_product_sums_autograd, tuning_parameters

# Largest table for each atom, after rounding up both sides to a power of two.
_MAX_TABLE = 32 * 128

# Up to this many components k, use pair_products_kernel when we don't need the sum over pairs.
_MAX_UNSORTED = 4

# NVIDIA triton requires a minimum reduction dimension for float32 tl.dot
# (16 in triton 3.6, 8 in 3.9). On ROCm even a single element is supported.
_MIN_DOT_K = 1 if torch.version.hip is not None else 16


def _row_blocks(n_left, n_right, compute_left, compute_right):
    """Computing left reduces over right, and vice versa. Pad only the reduction axes."""
    left = triton.next_power_of_2(n_left)
    right = triton.next_power_of_2(n_right)
    return (max(left, _MIN_DOT_K) if compute_right else left, max(right, _MIN_DOT_K) if compute_left else right)


def _prune_pair_blocks(configs, named_args, *, fast, smallest, **kwargs):
    """Keep the first of ``fast`` for "off", all of them for "fast", and any reasonable tile size for the rest."""
    args = {**named_args, **kwargs}
    level, warp_size, _ = tuning_parameters(args["LEFT"] if args["LEFT"] is not None else args["RIGHT"])
    width = args["RIGHT_BLOCK"]
    # The table sum reduces over pairs. Even one invalid candidate can stop autotuning.
    min_pairs = _MIN_DOT_K if args.get("COMPUTE_TABLE") else 1
    # Give the tile sizes in elements of M, so that narrow layers use more pairs in each block.
    fast = [(min(64, max(smallest, min_pairs, volume // width)), warps) for volume, warps in fast]
    if level == "off":
        fast = fast[:1]
    choices = []
    for config in configs:
        pairs, warps = config.kwargs["PAIR_BLOCK"], config.num_warps
        if pairs < min_pairs:
            continue
        if (pairs, warps) in fast:
            choices.append(config)
        elif level in ("moderate", "full") and 2 * warp_size * warps <= pairs * width <= 64 * warp_size * warps:
            choices.append(config)
    return choices


def _prune_row_products(configs, named_args, **kwargs):
    return _prune_pair_blocks(configs, named_args, fast=[(16 * 128, 2), (32 * 128, 2)], smallest=8, **kwargs)


def _prune_pair_products(configs, named_args, **kwargs):
    return _prune_pair_blocks(configs, named_args, fast=[(4 * 128, 2), (8 * 128, 2)], smallest=2, **kwargs)


_CONFIGS = [triton.Config(dict(PAIR_BLOCK=b), num_warps=w, num_stages=1) for b, w in product((2, 4, 8, 16, 32, 64), (1, 2, 4))]


@register_autotuner
@triton.autotune(
    configs=_CONFIGS,
    key=("N_LEFT", "N_RIGHT", "COMPUTE_TABLE", "COMPUTE_LEFT", "COMPUTE_RIGHT", "COUNT_BUCKET", "DEGREE_BITS"),
    prune_configs_by={"early_config_prune": _prune_row_products},
    cache_results=True,
)
@triton.jit(do_not_specialize=["COUNT_BUCKET", "DEGREE_BITS"])
def row_products_kernel(
    TABLE,
    LEFT,
    RIGHT,
    ORDER,
    STARTS,
    OUT_TABLE,
    OUT_LEFT,
    OUT_RIGHT,
    COUNT_BUCKET,
    DEGREE_BITS,
    N_LEFT: tl.constexpr,
    N_RIGHT: tl.constexpr,
    LEFT_BLOCK: tl.constexpr,
    RIGHT_BLOCK: tl.constexpr,
    COMPUTE_TABLE: tl.constexpr,
    COMPUTE_LEFT: tl.constexpr,
    COMPUTE_RIGHT: tl.constexpr,
    PAIR_BLOCK: tl.constexpr,
):
    """Computes any of the three sums for all of the pairs of one atom, a block of pairs at a time."""
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, LEFT_BLOCK)
    a = tl.arange(0, RIGHT_BLOCK)
    table_ids = row * (N_LEFT * N_RIGHT) + k[:, None] * N_RIGHT + a[None, :]
    valid_table = (k[:, None] < N_LEFT) & (a[None, :] < N_RIGHT)
    if COMPUTE_LEFT or COMPUTE_RIGHT:
        table = tl.load(TABLE + table_ids, mask=valid_table, other=0.0)
    if COMPUTE_TABLE:
        table_sum = tl.zeros((LEFT_BLOCK, RIGHT_BLOCK), dtype=tl.float32)

    # If the atom has no neighbors, start == stop and we store zeros.
    start = tl.load(STARTS + row)
    stop = tl.load(STARTS + row + 1)
    for first in tl.range(start, stop, PAIR_BLOCK):
        edge = first + tl.arange(0, PAIR_BLOCK)
        valid_pair = edge < stop
        # Look up the original pair number rather than sorting X and M as well.
        pair = tl.load(ORDER + edge, mask=valid_pair, other=0).to(tl.int64)
        left_ids = pair[:, None] * N_LEFT + k[None, :]
        right_ids = pair[:, None] * N_RIGHT + a[None, :]
        valid_left = valid_pair[:, None] & (k[None, :] < N_LEFT)
        valid_right = valid_pair[:, None] & (a[None, :] < N_RIGHT)
        if COMPUTE_TABLE or COMPUTE_RIGHT:
            left = tl.load(LEFT + left_ids, mask=valid_left, other=0.0)
        if COMPUTE_TABLE or COMPUTE_LEFT:
            right = tl.load(RIGHT + right_ids, mask=valid_right, other=0.0)
        # Use "ieee" to keep full single precision. Otherwise some GPUs round the factors first.
        if COMPUTE_LEFT:
            tl.store(OUT_LEFT + left_ids, tl.dot(right, tl.trans(table), input_precision="ieee"), mask=valid_left)
        if COMPUTE_RIGHT:
            tl.store(OUT_RIGHT + right_ids, tl.dot(left, table, input_precision="ieee"), mask=valid_right)
        if COMPUTE_TABLE:
            table_sum = tl.dot(tl.trans(left), right, acc=table_sum, input_precision="ieee")

    if COMPUTE_TABLE:
        tl.store(OUT_TABLE + table_ids, table_sum, mask=valid_table)


@register_autotuner
@triton.autotune(
    configs=_CONFIGS,
    key=("N_LEFT", "N_RIGHT", "COMPUTE_LEFT", "COMPUTE_RIGHT", "COUNT_BUCKET"),
    prune_configs_by={"early_config_prune": _prune_pair_products},
    cache_results=True,
)
@triton.jit(do_not_specialize=["N_PAIRS", "COUNT_BUCKET"])
def pair_products_kernel(
    TABLE,
    LEFT,
    RIGHT,
    ROWS,
    OUT_LEFT,
    OUT_RIGHT,
    N_PAIRS,
    COUNT_BUCKET,
    N_LEFT: tl.constexpr,
    N_RIGHT: tl.constexpr,
    LEFT_BLOCK: tl.constexpr,
    RIGHT_BLOCK: tl.constexpr,
    COMPUTE_LEFT: tl.constexpr,
    COMPUTE_RIGHT: tl.constexpr,
    PAIR_BLOCK: tl.constexpr,
):
    """Computes the two sums which give a result for each pair, for a block of pairs in any order."""
    pair = tl.program_id(0).to(tl.int64) * PAIR_BLOCK + tl.arange(0, PAIR_BLOCK)
    valid_pair = pair < N_PAIRS
    k = tl.arange(0, LEFT_BLOCK)
    a = tl.arange(0, RIGHT_BLOCK)
    valid_right = valid_pair[:, None] & (a[None, :] < N_RIGHT)
    row = tl.load(ROWS + pair, mask=valid_pair, other=0).to(tl.int64)
    if COMPUTE_LEFT:
        right = tl.load(RIGHT + pair[:, None] * N_RIGHT + a[None, :], mask=valid_right, other=0.0)
        left_sum = tl.zeros((PAIR_BLOCK, LEFT_BLOCK), dtype=tl.float32)
    if COMPUTE_RIGHT:
        right_sum = tl.zeros((PAIR_BLOCK, RIGHT_BLOCK), dtype=tl.float32)

    # Triton unrolls this loop. Store the results only at the end, since a store
    # in between would keep the compiler from loading the whole table up front.
    for n in tl.static_range(N_LEFT):
        table = tl.load(TABLE + (row[:, None] * N_LEFT + n) * N_RIGHT + a[None, :], mask=valid_right, other=0.0)
        if COMPUTE_LEFT:
            left_sum = tl.where(k[None, :] == n, tl.sum(table * right, axis=1)[:, None], left_sum)
        if COMPUTE_RIGHT:
            left = tl.load(LEFT + pair * N_LEFT + n, mask=valid_pair, other=0.0)
            right_sum += table * left[:, None]

    if COMPUTE_LEFT:
        valid_left = valid_pair[:, None] & (k[None, :] < N_LEFT)
        tl.store(OUT_LEFT + pair[:, None] * N_LEFT + k[None, :], left_sum, mask=valid_left)
    if COMPUTE_RIGHT:
        tl.store(OUT_RIGHT + pair[:, None] * N_RIGHT + a[None, :], right_sum, mask=valid_right)


def _output_shapes(table, left, right, rows, n_rows):
    n_left = table.shape[1] if left is None else left.shape[1]
    n_right = table.shape[2] if right is None else right.shape[1]
    n_pairs = rows.shape[0]
    return (n_rows, n_left, n_right), (n_pairs, n_left), (n_pairs, n_right)


@torch.library.custom_op("hippynn::pair_products_triton", mutates_args=(), device_types="cuda")
def pair_products(
    table: Tensor | None,
    left: Tensor | None,
    right: Tensor | None,
    compute: list[bool],
    rows: Tensor,
    n_rows: int,
    tiled: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Compute the sums indicated by ``compute``, in the order given above.

    We pass None for unused inputs and return empty tensors for unused outputs.

    :param table: (n_rows, n_left, n_right) tensor Q, or None
    :param left: (n_pairs, n_left) tensor X, or None
    :param right: (n_pairs, n_right) tensor M, or None
    :param compute: whether to compute Q, X and M
    :param rows: (n_pairs,) index tensor indicating the row of the table for each pair
    :param n_rows: number of rows of the table, including those with no pairs
    :param tiled: force tiling for wide tables instead of timing both implementations
    """
    _, n_left, n_right = _output_shapes(table, left, right, rows, n_rows)[0]
    if not rows.numel() or not n_left or not n_right or _supported(n_left, n_right):
        return _grouped_products(table, left, right, compute, rows, n_rows)
    return _wide_products(table, left, right, compute, rows, n_rows, tiled)


def _wide_products(table, left, right, compute, rows, n_rows, tiled):
    # Time at execution, never while tracing. A new pair count can select
    # another cached implementation without recompiling the graph.
    args = table, left, right, compute, rows, n_rows
    if tiled:
        return _tiled_products(*args)
    _, n_left, n_right = _output_shapes(table, left, right, rows, n_rows)[0]
    degree = (rows.shape[0] + n_rows - 1) // n_rows
    key = (
        rows.device, rows.dtype, n_left, n_right, tuple(compute), n_rows.bit_length() // 4,
        degree.bit_length(), custom_kernels.indexmul, settings.TRITON_AUTOTUNE,
    )
    kernel = _wide_cache.get(key)
    if kernel is None:
        if torch.cuda.current_stream(rows.device).is_capturing():
            return _indexmul_products(*args)
        kernel = _time_schedules(args, rows.device, _indexmul_products, _tiled_products)
        _wide_cache[key] = kernel
    return kernel(*args)


def _grouped_products(table, left, right, compute, rows, n_rows):
    ref = left if right is None else right
    shapes = _output_shapes(table, left, right, rows, n_rows)
    outputs = [ref.new_empty(shape if c else (0,)) for c, shape in zip(compute, shapes, strict=True)]
    _, n_left, n_right = shapes[0]
    n_pairs = rows.shape[0]
    if not n_pairs or not n_left or not n_right:
        return tuple(out.zero_() for out in outputs)

    table, left, right, rows = (None if t is None else t.contiguous() for t in (table, left, right, rows))
    sizes = dict(N_LEFT=n_left, N_RIGHT=n_right)
    sizes.update(COMPUTE_LEFT=compute[1], COMPUTE_RIGHT=compute[2])
    with _lock_device(ref):
        if n_left <= _MAX_UNSORTED and not compute[0]:
            sizes.update(LEFT_BLOCK=triton.next_power_of_2(n_left), RIGHT_BLOCK=triton.next_power_of_2(n_right))
            grid = lambda meta: (triton.cdiv(n_pairs, meta["PAIR_BLOCK"]),)
            count_bucket = n_pairs.bit_length() // 4
            pair_products_kernel[grid](table, left, right, rows, *outputs[1:], n_pairs, COUNT_BUCKET=count_bucket, **sizes)
        else:
            order, _, starts = csr_pointers_cached(rows, n_rows)
            sizes["LEFT_BLOCK"], sizes["RIGHT_BLOCK"] = _row_blocks(n_left, n_right, compute[1], compute[2])
            sizes.update(COMPUTE_TABLE=compute[0], DEGREE_BITS=triton.cdiv(n_pairs, n_rows).bit_length())
            count_bucket = n_rows.bit_length() // 4
            row_products_kernel[(n_rows,)](table, left, right, order, starts, *outputs, COUNT_BUCKET=count_bucket, **sizes)
    return tuple(outputs)


@pair_products.register_fake
def _empty_products(table, left, right, compute, rows, n_rows, tiled):
    ref = left if right is None else right
    shapes = _output_shapes(table, left, right, rows, n_rows)
    return tuple(ref.new_empty(shape if c else (0,)) for c, shape in zip(compute, shapes, strict=True))


register_product_sums_autograd(pair_products, n_operands=3)


def _supported(n_left, n_right, *operands):
    """Whether we can use these kernels. This depends only on the layer, so a compiled network works for any batch."""
    # The backward and double backward can need both reductions, even for a table-only forward pass.
    left, right = _row_blocks(n_left, n_right, True, True)
    return left * right <= _MAX_TABLE and all(t.is_cuda and t.dtype == torch.float32 for t in operands)


def _indexmul_products(table, left, right, compute, rows, n_rows):
    """The same products as the grouped kernel, including the two sums needed in backward."""
    ref = left if right is None else right
    return (
        indexmul_operations.angsum(left, right, rows, n_rows) if compute[0] else ref.new_empty(0),
        indexmul_operations.angdot(table, right, rows) if compute[1] else ref.new_empty(0),
        indexmul_operations.mixmsg(left, table, rows) if compute[2] else ref.new_empty(0),
    )


def _tiled_products(table, left, right, compute, rows, n_rows):
    _, n_left, n_right = _output_shapes(table, left, right, rows, n_rows)[0]
    left_block, _ = _row_blocks(n_left, 1, True, True)
    width = _MAX_TABLE // left_block
    parts = []
    for start in range(0, n_right, width):
        q = None if table is None else table[..., start:start + width]
        m = None if right is None else right[..., start:start + width]
        parts.append(_grouped_products(q, left, m, compute, rows, n_rows))
    # Q and M have independent feature columns. X sums over those columns.
    tables, lefts, rights = zip(*parts, strict=True)
    return (
        torch.cat(tables, dim=-1) if compute[0] else tables[0],
        sum(lefts[1:], lefts[0]) if compute[1] else lefts[0],
        torch.cat(rights, dim=-1) if compute[2] else rights[0],
    )


def _use_grouped(left, features, tiled):
    auto = settings.USE_PREMIX_KERNELS in ("auto", True) and settings.TRITON_AUTOTUNE != "off"
    width = 1 if tiled or auto else features.shape[-1]
    return _supported(left.shape[1], width, left, features)


def mixmsg(sense, premixed, pair_second, *, tiled=False):
    """See :func:`hippynn.custom_kernels.indexmul_operations.mixmsg`."""
    indexmul_operations._check_mixmsg(sense, premixed, pair_second)
    if not _use_grouped(sense, premixed, tiled):
        return indexmul_operations.mixmsg(sense, premixed, pair_second)
    return pair_products(premixed, sense, None, [False, False, True], pair_second, premixed.shape[0], tiled)[2]


def angsum(angular, messages, pair_first, n_atoms, *, tiled=False):
    """See :func:`hippynn.custom_kernels.indexmul_operations.angsum`."""
    indexmul_operations._check_angsum(angular, messages, pair_first, n_atoms)
    if not _use_grouped(angular, messages, tiled):
        return indexmul_operations.angsum(angular, messages, pair_first, n_atoms)
    return pair_products(None, angular, messages, [True, False, False], pair_first, n_atoms, tiled)[0]


triton_premix_kernels = PremixKernels("triton", mixmsg, angsum)
triton_tiled_premix_kernels = PremixKernels("triton_tiled", partial(mixmsg, tiled=True), partial(angsum, tiled=True))
