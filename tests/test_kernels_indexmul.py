"""Indexed bilinear contractions and the two orders of the interaction sum."""

import contextlib
import itertools
from unittest.mock import patch

import pytest
import torch

from hippynn import custom_kernels, settings
from hippynn.graphs import GraphModule
from hippynn.graphs.nodes import inputs, networks
from hippynn.custom_kernels import interaction_sums
from hippynn.custom_kernels.registry import IndexMulKernels, PremixKernels
from hippynn.layers.hiplayers.interactions import HOPInteractionLayer, InteractLayer, InteractLayerQuad, InteractLayerVec
from hippynn.layers.hiplayers.sensitivity import GaussianSensitivityModule
from hippynn.layers.hiplayers.tensors import TensorExtractor

from conftest import requires_cuda

INDEXMUL_DEVICES = ["cpu"]
if torch.cuda.is_available():
    INDEXMUL_DEVICES.append("cuda")
if torch.backends.mps.is_available():
    INDEXMUL_DEVICES.append("mps")


@pytest.mark.parametrize("implementation", IndexMulKernels.get_available_implementations())
@pytest.mark.parametrize("device", INDEXMUL_DEVICES)
@pytest.mark.parametrize("empty", [False, True])
def test_indexmul(implementation, device, empty):
    # Exercise each implementation's device fallback through double backward too.
    indexmul = IndexMulKernels.get_implementation(implementation).indexmul
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(3, 2, 2, 3, generator=gen, dtype=torch.float64)
    z = torch.randn(2, 3, 2, 3, generator=gen, dtype=torch.float64)
    # Repeated pairs and both interior and trailing empty output rows.
    indices = torch.tensor([[0, 2, 1, 0], [1, 0, 1, 1], [2, 0, 0, 2]])[:, : 0 if empty else 4]

    if device == "mps":
        # Metal has no double precision, so compare with the CPU instead of using gradcheck.
        def derivatives(device):
            a, b = (t.to(device, torch.float32).requires_grad_() for t in (x, z))
            alpha, beta, gamma = indices.to(device)
            result = indexmul(a, b, alpha, beta, gamma, 4)
            weights = torch.linspace(-1, 1, result.numel(), device=device).view_as(result)
            grads = torch.autograd.grad((result * weights).sum(), (a, b), create_graph=True)
            second = torch.autograd.grad(sum(g.square().sum() for g in grads), (a, b))
            return [t.cpu() for t in (result, *grads, *second)]

        torch.testing.assert_close(derivatives("mps"), derivatives("cpu"))
        return

    x, z = x.to(device).requires_grad_(), z.to(device).requires_grad_()
    alpha, beta, gamma = indices.to(device)
    expected = torch.einsum("puck,pvck->puvc", x[alpha], z[beta])
    fn = lambda a, b: indexmul(a, b, alpha, beta, gamma, 4)
    with torch.sparse.check_sparse_tensor_invariants():
        torch.testing.assert_close(fn(x, z), x.new_zeros(4, 2, 3, 2).index_add_(0, gamma, expected))
        assert torch.autograd.gradcheck(fn, (x, z), fast_mode=True)
        assert torch.autograd.gradgradcheck(fn, (x, z), fast_mode=True)


# Check every mps kernel, since the choice between them depends on the sizes.
MPS_KERNEL_CHOICES = [*(("split_k", s) for s in (2, 4, 8, 16, 32)), *(("lanes", bu) for bu in (1, 2, 4, 8, 16))]

SHAPE_CASES = []
for backend, dtypes, choices in (
    ("triton", (torch.float32, torch.float64), [None]),
    ("mps", (torch.float32, torch.float16, torch.bfloat16), MPS_KERNEL_CHOICES),
):
    skip = backend not in IndexMulKernels.get_available_implementations()
    marks = pytest.mark.skipif(skip, reason=f"{backend} indexmul unavailable")
    for dtype, choice in itertools.product(dtypes, choices):
        name = backend if choice is None else "{}-{}-{}".format(backend, *choice)
        SHAPE_CASES.append(pytest.param(backend, dtype, choice, marks=marks, id=f"{name}-{dtype}"))


@pytest.mark.parametrize("k", [1, 20, 64, 100, 512])
@pytest.mark.parametrize("u,w", [(1, 1), (5, 1), (1, 20), (100, 1), (20, 80), (320, 512)])
@pytest.mark.parametrize("contiguous", [True, False])
def test_mps_kernel_choice(u, w, k, contiguous):
    """The mps kernel is chosen from those we compile, for any sizes and layout."""
    from hippynn.custom_kernels.indexed_bilinear import indexmul_mps

    x = torch.empty(2, u, 1, k)
    # As in featsum, k need not vary fastest.
    z = torch.empty(2, w, 1, k) if contiguous else torch.empty(2, k, 1, w).transpose(1, 3)
    assert indexmul_mps._choose_kernel(x, z, u, w) in MPS_KERNEL_CHOICES


@pytest.mark.parametrize("u,v,c,k", [(17, 11, 13, 37), (11, 37, 17, 13), (13, 11, 17, 131)])
@pytest.mark.parametrize("owner", ["atom", "pair"])
@pytest.mark.parametrize("backend,dtype,choice", SHAPE_CASES)
def test_indexmul_shapes(kernel_settings, u, v, c, k, owner, backend, dtype, choice):
    """Check partial tiles in the forward calculation and both input gradients."""
    if backend == "triton":
        kernel_settings.TRITON_AUTOTUNE = "off"
        custom_kernels.clear_caches()
        device, launches = "cuda", contextlib.nullcontext()
    else:
        from hippynn.custom_kernels.indexed_bilinear import indexmul_mps

        # Use a number of rows per launch that does not divide the output.
        device, launches = "mps", patch.multiple(indexmul_mps, _MAX_ROWS=2, _choose_kernel=lambda *args: choice)
    indexmul = IndexMulKernels.get_implementation(backend).indexmul
    # Small integers keep the sums exact regardless of reduction order.
    gen = torch.Generator().manual_seed(0)
    x = torch.randint(-1, 2, (3, u, c, k), generator=gen).to(device, dtype).requires_grad_()
    z = torch.randint(-1, 2, (2, v, c, k), generator=gen).to(device, dtype).requires_grad_()
    # Use distinct primes for all independent axes so a misplaced axis can't broadcast.
    alpha, beta, gamma = torch.tensor(
        [[0, 2, 1, 0, 2, 1, 0], [1, 0, 1, 1, 1, 0, 0], [2, 0, 0, 2, 3, 2, 0]], device=device, dtype=torch.int32
    )
    output_size = 5
    if owner == "pair":
        gamma = output_size = None
    with launches:
        result = indexmul(x, z, alpha, beta, gamma, output_size)
        # Summing supplies an expanded (zero-stride) gradient to indexmul.
        grads = torch.autograd.grad(result.sum(), (x, z))
    # Compute the reference in double precision on the CPU, since mps supports neither.
    xx, zz = (t.detach().cpu().double().requires_grad_() for t in (x, z))
    pairs = torch.einsum("puck,pvck->puvc", xx[alpha.cpu()], zz[beta.cpu()])
    expected = pairs if gamma is None else xx.new_zeros(5, u, v, c).index_add_(0, gamma.cpu(), pairs)
    expected_grads = torch.autograd.grad(expected.sum(), (xx, zz))
    torch.testing.assert_close(result.cpu(), expected.to(dtype))
    torch.testing.assert_close([g.cpu() for g in grads], [g.to(dtype) for g in expected_grads])


PREMIX_CASES = PremixKernels.get_available_implementations()


# The 33 by 130 table needs several feature tiles in single precision. Double precision uses indexmul.
@pytest.mark.parametrize(
    "n_left,n_right,dtype",
    [
        (1, 5, torch.float32),
        (4, 120, torch.float32),
        (9, 37, torch.float32),
        (20, 120, torch.float32),
        (33, 130, torch.float32),
        (33, 130, torch.float64),
    ],
)
@pytest.mark.parametrize("implementation", PREMIX_CASES)
def test_premix_kernels(kernel_settings, implementation, dtype, n_left, n_right):
    """Check mixmsg and angsum with their first and second derivatives, which compute several sums at once."""
    kernel_settings.TRITON_AUTOTUNE = "off"
    custom_kernels.clear_caches()
    gen = torch.Generator().manual_seed(0)
    # More pairs than fit in one block for the first atom, a repeated pair and none for the last two atoms.
    rows = torch.cat([torch.zeros(40, dtype=torch.int64), torch.randint(1, 4, (27,), generator=gen)])[torch.randperm(67, generator=gen)]
    # Small integers keep the sums exact regardless of reduction order. Transposing gives noncontiguous inputs.
    shapes = (n_left, 67), (n_right, 67), (n_right, n_left, 6)
    values = [torch.randint(-1, 2, shape, generator=gen).movedim(-1, 0) for shape in shapes]
    values[2] = values[2].transpose(1, 2)

    def evaluate(kernels, op, device, dtype):
        left, right, table = (t.to(device, dtype).requires_grad_() for t in values)
        pairs = rows.to(device)
        if op == "mixmsg":
            args, weights = (left, table), right
            result = kernels.mixmsg(left, table, pairs)
        else:
            args, weights = (left, right), table
            result = kernels.angsum(left, right, pairs, len(table))
        first_only = torch.autograd.grad(result, args[:1], weights, retain_graph=True)
        grads = torch.autograd.grad(result, args, weights, create_graph=True)
        second = torch.autograd.grad(sum(g.square().sum() for g in grads), (*args, weights))
        return [t.cpu().double() for t in (result, *first_only, *grads, *second)]

    device = "cpu" if implementation == "pytorch" else "cuda"
    reference = PremixKernels.get_implementation("pytorch")
    for op in ("mixmsg", "angsum"):
        actual = evaluate(PremixKernels.get_implementation(implementation), op, device, dtype)
        torch.testing.assert_close(actual, evaluate(reference, op, "cpu", torch.float64), rtol=0, atol=0)


@pytest.mark.parametrize("implementation", PREMIX_CASES)
def test_premix_kernels_without_pairs(implementation):
    kernels = PremixKernels.get_implementation(implementation)
    device = "cpu" if implementation == "pytorch" else "cuda"
    left, right, table = (torch.ones(shape, device=device, requires_grad=True) for shape in ((0, 4), (0, 8), (3, 4, 8)))
    rows = torch.zeros(0, dtype=torch.int64, device=device)
    assert kernels.mixmsg(left, table, rows).shape == (0, 8)
    result = kernels.angsum(left, right, rows, 3)
    torch.testing.assert_close(result, torch.zeros(3, 4, 8, device=device))
    assert [g.shape for g in torch.autograd.grad(result, (left, right), table)] == [(0, 4), (0, 8)]


@pytest.mark.slow
@requires_cuda
@pytest.mark.parametrize("implementation", PREMIX_CASES)
def test_compiled_premix(implementation):
    """Compile premix and its derivatives without graph breaks, using the same graph for another batch size."""
    kernels = PremixKernels.get_implementation(implementation)
    weights = torch.randn(3, 5, 2, device="cuda")

    compiled = torch.compile(interaction_sums.premix, fullgraph=True, dynamic=True)

    def check(n_atoms):
        i = torch.arange(n_atoms, device="cuda").repeat(2)
        j = torch.cat([i[:n_atoms].roll(1), i[:n_atoms].roll(-1)])
        sense, tensors, features = (torch.randn(n, m, device="cuda", requires_grad=True) for n, m in ((len(i), 3), (len(i), 4), (n_atoms, 2)))
        results = []
        for fn in (compiled, interaction_sums.premix):
            result = fn(sense, features, weights, i, j, tensors)
            results.append((result, *torch.autograd.grad(result.square().sum(), (sense, features, tensors))))
        torch.testing.assert_close(*results)

    with patch.multiple(custom_kernels, mixmsg=kernels.mixmsg, angsum=kernels.angsum):
        check(40)
        with torch.compiler.set_stance("fail_on_recompile"):
            check(41)


@pytest.fixture
def kernel_settings():
    env, tensor_env = settings.USE_ENV_KERNELS, settings.USE_TENSOR_ENV_KERNELS
    indexmul, polynomial = settings.USE_INDEXMUL_KERNELS, settings.USE_POLYNOMIAL_KERNELS
    schedule, autotune = settings.INTERACTION_SCHEDULE, settings.TRITON_AUTOTUNE
    premix = settings.USE_PREMIX_KERNELS
    # Use the uncompiled PyTorch reference for postmix, including the envsum inside tensor_envsum.
    settings.USE_ENV_KERNELS = "_pytorch_raw"
    settings.USE_TENSOR_ENV_KERNELS = "envsum"
    settings.USE_PREMIX_KERNELS = settings.USE_INDEXMUL_KERNELS = settings.USE_POLYNOMIAL_KERNELS = "auto"
    yield settings
    settings.USE_ENV_KERNELS, settings.USE_TENSOR_ENV_KERNELS = env, tensor_env
    settings.USE_INDEXMUL_KERNELS, settings.USE_POLYNOMIAL_KERNELS = indexmul, polynomial
    settings.USE_PREMIX_KERNELS = premix
    settings.INTERACTION_SCHEDULE, settings.TRITON_AUTOTUNE = schedule, autotune
    custom_kernels.clear_caches()
    # Restore automatic selection as well as any per-family overrides.
    custom_kernels.set_custom_kernels(settings.USE_CUSTOM_KERNELS)


@pytest.mark.parametrize("order", ["postmix", "premix", "heuristic", "auto"])
@pytest.mark.parametrize("angular,one_hot", [(False, False), (True, False), (True, True)])
def test_compiled_interaction_sum(kernel_settings, order, angular, one_hot):
    """Every schedule can use the same compiled graph for different batch sizes."""
    torch.compiler.reset()  # Each case compiles the same function, up to a limit for the whole process.
    kernel_settings.INTERACTION_SCHEDULE = order
    kernel_settings.USE_INDEXMUL_KERNELS = "sparse"  # Exercise the indexmul custom op in angular premix.
    custom_kernels.set_custom_kernels("pytorch")
    compiled = torch.compile(custom_kernels.interaction_sum, fullgraph=True, dynamic=True, backend="aot_eager")
    weights = torch.randn(2, 5, 3, dtype=torch.float64)

    def check(n_atoms):
        atoms = torch.arange(n_atoms)
        i = atoms.repeat(2)
        j = torch.cat([atoms.roll(1), atoms.roll(-1)])
        tensors = torch.randn(len(i), 4, dtype=torch.float64) if angular else None
        species = atoms % 3 if one_hot else None
        features = torch.eye(3, dtype=torch.float64)[species] if one_hot else torch.randn(n_atoms, 3, dtype=torch.float64)
        args = torch.randn(len(i), 2, dtype=torch.float64), features, weights, i, j, tensors
        torch.testing.assert_close(compiled(*args, species), interaction_sums.postmix(*args))

    check(40)
    with torch.compiler.set_stance("fail_on_recompile"):
        check(41)


def test_angular_premix_autocast(kernel_settings):
    """Autocast can change the dtype of the matrix product alone."""
    kernel_settings.USE_INDEXMUL_KERNELS = "sparse"
    custom_kernels.set_custom_kernels("pytorch")
    i, j = torch.tensor([[0, 0, 1], [1, 2, 0]])
    weights = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    args = torch.ones(3, 2), torch.eye(3), weights, i, j, torch.ones(3, 4)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = interaction_sums.premix(*args)
    torch.testing.assert_close(actual, interaction_sums.postmix(*args))


@pytest.mark.parametrize("angular_dtype", [torch.float32, torch.bfloat16])
def test_one_hot_postmix_autocast(kernel_settings, angular_dtype):
    """Keep the two operands of angsum in a common dtype, including the sparse fallback."""
    kernel_settings.USE_INDEXMUL_KERNELS = "sparse"
    custom_kernels.set_custom_kernels("pytorch")
    i, j = torch.tensor([[0, 0, 1], [1, 2, 0]])
    weights = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    args = torch.ones(3, 2), torch.eye(3), weights, i, j
    angular = torch.ones(3, 4)
    expected = interaction_sums.postmix(*args, angular)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = interaction_sums.postmix(*args, angular.to(angular_dtype), species=torch.arange(3))
    torch.testing.assert_close(actual.float(), expected)


def test_interaction_sum_fallback(kernel_settings):
    """If postmix runs out of memory during timing, premix gives the same values and gradients."""
    kernel_settings.INTERACTION_SCHEDULE = "auto"
    custom_kernels.set_custom_kernels("pytorch")
    custom_kernels.clear_caches()
    i, j = torch.tensor([[0, 1, 0], [1, 2, 1]])
    weights = torch.randn(2, 3, 5, requires_grad=True)
    args = torch.randn(3, 2), torch.randn(4, 5), weights, i, j
    expected = interaction_sums.postmix(*args)
    with patch.object(custom_kernels, "envsum", side_effect=torch.OutOfMemoryError()):
        with pytest.warns(RuntimeWarning, match="postmix"):
            actual = custom_kernels.interaction_sum(*args)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), weights), torch.autograd.grad(expected.sum(), weights))


@pytest.mark.parametrize(
    "layer_class,one_hot",
    [(InteractLayer, False), *itertools.product([InteractLayerVec, InteractLayerQuad, HOPInteractionLayer], [False, True])],
)
def test_force_training_across_mixing_orders(kernel_settings, layer_class, one_hot):
    """Changing the contraction order or specifying the species of one-hot features should leave force training unchanged."""
    custom_kernels.set_custom_kernels("pytorch")
    args = 3, 5, 2, 0.5, 3.0, 4.0, GaussianSensitivityModule
    if layer_class is HOPInteractionLayer:
        layer = HOPInteractionLayer(*args, n_max=4, l_max=3, group_norm=False, group_norm_eps=1e-5)
        extractor = TensorExtractor(l_max=3).double()
    elif layer_class is InteractLayer:
        layer = InteractLayer(*args)
    else:
        layer = layer_class(*args, cusp_reg=1e-6)
    layer.double()
    parameters = [p for p in layer.parameters() if p.requires_grad]
    species = torch.tensor([2, 0, 2, 1]) if one_hot else None
    features = torch.eye(3, dtype=torch.float64)[species] if one_hot else torch.randn(4, 3, dtype=torch.float64)
    positions = torch.tensor([[0, 0, 0], [1.1, 0, 0], [0, 1.4, 0], [0, 0, 1.2]], dtype=torch.float64, requires_grad=True)
    i, j = torch.where(~torch.eye(4, dtype=torch.bool))

    def evaluate(order, *species):
        kernel_settings.INTERACTION_SCHEDULE = order
        custom_kernels.clear_caches()
        vectors = positions[j] - positions[i]
        distances = vectors.norm(dim=1)
        inputs = [features, i, j, distances]
        if layer_class is HOPInteractionLayer:
            inputs.append(torch.cat(extractor(vectors / distances[:, None]), dim=1))
        elif layer_class is not InteractLayer:
            inputs.append(vectors)
        output = layer(*inputs, *species)
        energy = output.square().sum()
        (forces,) = torch.autograd.grad(-energy, positions, create_graph=True)
        return output, forces, torch.autograd.grad(forces.square().sum(), parameters)

    expected = evaluate("postmix")
    for order in ("premix", "heuristic", "auto"):
        torch.testing.assert_close(evaluate(order), expected)
    if one_hot:
        for order in ("postmix", "premix", "heuristic", "auto"):
            torch.testing.assert_close(evaluate(order, species), expected)


@pytest.mark.parametrize("layer_class", [InteractLayerVec, InteractLayerQuad])
@pytest.mark.parametrize("cusp_reg", [1e-30, 1e-6])
def test_deprecated_cusp_reg_keeps_postmix(kernel_settings, layer_class, cusp_reg):
    """Layers from before cusp_reg was a parameter use premix only if we ask for it."""
    custom_kernels.set_custom_kernels("pytorch")
    # With many input features and few output features, the estimate favors premix.
    layer = layer_class(40, 2, 2, 0.5, 3.0, 4.0, GaussianSensitivityModule, cusp_reg=cusp_reg)
    vectors = torch.tensor([[1.1, 0, 0], [-1.1, 0, 0]])
    args = torch.randn(2, 40), torch.tensor([0, 1]), torch.tensor([1, 0]), vectors.norm(dim=1), vectors
    for order in ("postmix", "heuristic", "premix"):
        kernel_settings.INTERACTION_SCHEDULE = order
        custom_kernels.clear_caches()
        with patch.object(interaction_sums, "premix", wraps=interaction_sums.premix) as premix:
            layer(*args)
        assert premix.called == (order == "premix" or (order == "heuristic" and cusp_reg > 1e-30))


@pytest.mark.parametrize("layer_class", [InteractLayerVec, InteractLayerQuad])
def test_legacy_one_hot_uses_dense_postmix(kernel_settings, layer_class):
    """A species lookup also changes the summation order for old, cancellation-sensitive layers."""
    custom_kernels.set_custom_kernels("pytorch")
    layer = layer_class(3, 2, 2, 0.5, 3.0, 4.0, GaussianSensitivityModule, cusp_reg=1e-30)
    vectors = torch.tensor([[1.1, 0, 0], [-1.1, 0, 0]])
    args = torch.eye(3), torch.tensor([0, 0]), torch.tensor([1, 2]), vectors.norm(dim=1), vectors
    kernel_settings.INTERACTION_SCHEDULE = "postmix"
    expected = layer(*args)
    with patch.object(custom_kernels, "tensor_envsum", wraps=custom_kernels.tensor_envsum) as tensor_envsum:
        for order in ("postmix", "heuristic", "auto"):
            kernel_settings.INTERACTION_SCHEDULE = order
            custom_kernels.clear_caches()
            torch.testing.assert_close(layer(*args, torch.arange(3)), expected, rtol=0, atol=0)
            tensor_envsum.assert_called_once()
            tensor_envsum.reset_mock()
        kernel_settings.INTERACTION_SCHEDULE = "premix"
        custom_kernels.clear_caches()
        layer(*args, torch.arange(3))
        tensor_envsum.assert_not_called()


@pytest.fixture(params=[networks.HipnnVec, networks.HipnnQuad, networks.HipHopnn])
def tensor_network(kernel_settings, request):
    custom_kernels.set_custom_kernels("pytorch")
    params = dict(
        n_features=5,
        n_sensitivities=2,
        dist_soft_min=0.5,
        dist_soft_max=3.0,
        dist_hard_max=4.0,
        n_atom_layers=1,
        n_interaction_layers=2,
        possible_species=[0, 1, 6, 8],
    )
    nodes = [inputs.SpeciesNode("Z"), inputs.PositionsNode("R")]
    network = request.param("net", nodes, module_kwargs=params)
    return network, GraphModule(nodes, [network]).double()


def test_one_hot_input_features(kernel_settings, tensor_network):
    """Only the first layer can use the species, and only with the standard encoder and padding mask."""
    network, graph = tensor_network
    kernel_settings.INTERACTION_SCHEDULE = "postmix"
    species = torch.tensor([[8, 1, 8, 6, 0]])
    positions = torch.tensor([[[0, 0, 0], [1.1, 0, 0], [0, 1.4, 0], [0, 0, 1.2], [0, 0, 0]]], dtype=torch.float64)

    def evaluate():
        with patch.object(custom_kernels, "interaction_sum", wraps=custom_kernels.interaction_sum) as interaction_sum:
            output, = graph(species, positions)
        return output, [call.args[6] for call in interaction_sum.call_args_list]

    output, (first, second) = evaluate()
    assert first.tolist() == [2, 0, 2, 1] and second is None
    # Replacing a module after graph construction invalidates the one-hot guarantee.
    padder = network.parents[0].parents[0]
    encoder = padder.parents[0].parents[0]
    graph.moddict[graph.names_dict[encoder]] = torch.nn.Sequential(graph.get_module(encoder))
    expected, unused = evaluate()
    torch.testing.assert_close(output, expected)
    assert unused == [None, None]


@pytest.mark.parametrize("order", ["postmix", "premix", "auto"])
def test_boolean_input_features(kernel_settings, tensor_network, order, monkeypatch):
    """Zero, multi-hot and one-hot rows should have the same values and forces as dense floats."""
    node, graph = tensor_network
    network = graph.get_module(node)
    kernel_settings.INTERACTION_SCHEDULE = order
    monkeypatch.setattr(kernel_settings, "WARN_LOW_DISTANCES", False)
    features = torch.tensor([[0, 0, 0], [1, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=torch.bool)
    positions = torch.tensor([[0, 0, 0], [1.1, 0, 0], [0, 1.4, 0], [0, 0, 1.2]], dtype=torch.float64, requires_grad=True)
    i, j = torch.where(~torch.eye(4, dtype=torch.bool))

    def evaluate(model, x):
        vectors = positions[j] - positions[i]
        output = model(x, i, j, vectors.norm(dim=1), vectors)[-1]
        forces, = torch.autograd.grad(-output.square().sum(), positions)
        return output, forces

    expected = evaluate(network, features.double())
    # HIP-HOP also exercises the tensor extractor under torch.compile.
    if order == "auto" and isinstance(node, networks.HipHopnn):
        torch.compiler.reset()
        network = torch.compile(network, backend="eager", fullgraph=True, dynamic=True)
    torch.testing.assert_close(evaluate(network, features), expected)
