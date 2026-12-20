"""Benchmark AcAc-shaped HIP-HOP models with synthetic coordinates and random weights.

Run from the repository root with PYTHONPATH=. and opt_einsum installed.
This checks numerical agreement within a backend. It does not simulate hops.
Memory comparisons use the current fused vector scatter for both bond contractions.
The autograd baseline reproduces the original gradient settings only.
"""

import argparse
import gc
import statistics
import time

import torch

from hippynn import custom_kernels
from hippynn.layers.excited import multistate_forces
from hippynn.layers.targets import HEnergy
from hippynn.networks.hiphop import HipHopnnModule
from examples.ml_namd.scripts.training.direct_nacr_head_v3 import DirectScaledNACRV3Layer


def measure(fn, device, repeats):
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(3):
        fn()
    sync()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        sync()
        times.append(1000 * (time.perf_counter() - start))
    return statistics.median(times)


def measure_memory(fn, label, batch, device, repeats):
    """Measure live allocations with both networks resident. Reserved memory includes the allocator cache."""
    fn()  # Warm up kernels and any cached tables before resetting the peak.
    gc.collect()
    torch.cuda.synchronize(device)
    for repeat in range(1, repeats + 1):
        start = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        output = fn()
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device)
        reserved = torch.cuda.max_memory_reserved(device)
        del output
        mib = 1024 ** 2
        print(f"batch={batch} {label} repeat={repeat} MiB: start={start/mib:.3f} peak={peak/mib:.3f} "
              f"extra={(peak-start)/mib:.3f} reserved={reserved/mib:.3f}", flush=True)


def benchmark(batch, device, dtype, repeats, check_pytorch=False, *, memory=False, backward=False):
    torch.manual_seed(214)
    radial = dict(dist_soft_min=0.7, dist_soft_max=5.67638290906325, dist_hard_max=11.833504244685173)

    def network():
        return HipHopnnModule(
            n_features=145, n_sensitivities=20, n_input_features=3, n_interaction_layers=2,
            n_atom_layers=3, l_max=3, n_max=4, **radial,
        ).to(device, dtype).eval()

    model_a, model_b = network(), network()
    heads = [HEnergy(model_a.feature_sizes).to(device, dtype) for _ in range(4)]
    pairs = [(1, 2), (1, 3), (2, 3)]
    couplings = [DirectScaledNACRV3Layer(model_b.feature_sizes, 20, **radial).to(device, dtype) for _ in pairs]

    # All 210 directed edges per 15-atom system. Keep geometry fixed between runs.
    grid = torch.cartesian_prod(torch.arange(5), torch.arange(3), torch.arange(1))
    xyz = 1.25 * grid + 0.03 * torch.randn(batch, 15, 3)
    xyz = xyz.to(device, dtype)
    atom = torch.arange(15, device=device).repeat(batch)
    system = torch.arange(batch, device=device).repeat_interleave(15)
    elements = torch.tensor([2] * 2 + [1] * 5 + [0] * 8)
    features = torch.eye(3)[elements].repeat(batch, 1).to(device, dtype)
    edge = (~torch.eye(15, dtype=torch.bool)).nonzero().T
    i, j = (edge[:, None] + torch.arange(batch)[None, :, None] * 15).reshape(2, -1).to(device)

    def inputs(r):
        flat = r.flatten(0, 1)
        delta = flat[j] - flat[i]
        return features, i, j, delta.norm(dim=1), delta

    def run_a(reference=False):
        r = xyz.detach().requires_grad_(True)
        layers = model_a(*inputs(r))
        values = [head(layers, system, batch)[0] for head in heads]
        energies = torch.cat(values, dim=1)
        if reference:
            all_forces = [-torch.autograd.grad(e.sum(), r, create_graph=True)[0] for e in values]
            forces = torch.stack(all_forces[1:], dim=1)
        else:
            forces = multistate_forces(energies, r, states=[1, 2, 3], create_graph=False)
        return energies.detach(), forces.detach()

    old = run_a(reference=True)
    energy, force = run_a()
    tolerance = dict(rtol=2e-4, atol=2e-5) if dtype == torch.float32 else dict(rtol=1e-8, atol=1e-10)
    torch.testing.assert_close((energy, force), old, **tolerance)
    gdvs = [(force[:, a - 1].double() - force[:, b - 1].double()).float().to(dtype).flatten(1) for a, b in pairs]
    gaps = [energy[:, b] - energy[:, a] for a, b in pairs]

    def run_b(contraction, *, track_coords=False, train=False):
        with torch.set_grad_enabled(track_coords or train):
            r = xyz.detach().requires_grad_(True) if track_coords else xyz
            args = inputs(r)
            layers = model_b(*args)
            results = [
                head(layers, *args[1:], r, system, atom, gdv, gap, contraction=contraction)
                for head, gdv, gap in zip(couplings, gdvs, gaps, strict=True)
            ]
            if train:
                sum(x.square().mean() for x in results).backward()
                for module in (model_b, *couplings):
                    module.zero_grad(set_to_none=True)
            return [x.detach() for x in results] if track_coords or train else results

    candidate_b = run_b("premix")
    torch.testing.assert_close(candidate_b, run_b("einsum"), **tolerance)
    if check_pytorch:
        # Reuse the same inputs and parameters. Isolate B by holding A's
        # GDVs and gaps fixed between the two backend evaluations.
        backend = custom_kernels.CUSTOM_KERNELS_ACTIVE
        try:
            custom_kernels.set_custom_kernels("pytorch")
            custom_kernels.clear_caches()
            torch.testing.assert_close((energy, force), run_a(reference=True), **tolerance)
            torch.testing.assert_close(candidate_b, run_b("einsum"), **tolerance)
        finally:
            custom_kernels.set_custom_kernels(backend)
            custom_kernels.clear_caches()
        print(f"batch={batch} A and B agree with PyTorch", flush=True)
    if memory:
        torch.testing.assert_close(candidate_b, run_b("einsum", track_coords=True), **tolerance)
        del candidate_b, old, energy, force

        def profile(label, fn):
            measure_memory(fn, label, batch, device, repeats)

        profile("A_four_gradients", lambda: run_a(True))
        profile("A_three_inference", run_a)
        profile("B_einsum_autograd", lambda: run_b("einsum", track_coords=True))
        profile("B_einsum_no_grad", lambda: run_b("einsum"))
        profile("B_premix_no_grad", lambda: run_b("premix"))
        if backward:
            for module in (model_b, *couplings):
                module.train()
            torch.testing.assert_close(run_b("einsum", train=True), run_b("premix", train=True), **tolerance)
            profile("B_backward_einsum", lambda: run_b("einsum", train=True))
            profile("B_backward_premix", lambda: run_b("premix", train=True))
        return

    for name, baseline, candidate in (
        ("A: four training gradients / three inference gradients", lambda: run_a(True), run_a),
        ("B: einsum / premix", lambda: run_b("einsum"), lambda: run_b("premix")),
    ):
        before = measure(baseline, device, repeats)
        after = measure(candidate, device, repeats)
        print(f"batch={batch} {name} {before:.3f} / {after:.3f} ms  {before / after:.3f}x", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--batch", type=int, nargs="+", default=[1])
    parser.add_argument("--repeats", type=int, help="Measured calls per variant (default 10 for timing, 2 for memory)")
    parser.add_argument("--memory", action="store_true", help="Measure peak GPU allocations instead of timings")
    parser.add_argument("--backward", action="store_true", help="Include Model B forward and backward without an optimizer in --memory mode")
    parser.add_argument("--check-pytorch", action="store_true", help="Also check against the PyTorch backend")
    args = parser.parse_args()
    if args.memory and args.device != "cuda":
        parser.error("--memory requires --device cuda")
    if args.backward and not args.memory:
        parser.error("--backward requires --memory")
    if args.repeats is None:
        args.repeats = 2 if args.memory else 10
    if min(args.batch) < 1 or args.repeats < 1:
        parser.error("Batch sizes and repeats must be positive")
    import torch.backends.opt_einsum as opt_einsum

    if not opt_einsum.enabled:
        parser.error("Install and enable opt_einsum for a representative einsum baseline")
    device = torch.device(args.device)
    print(torch.__version__, custom_kernels.CUSTOM_KERNELS_ACTIVE, args.dtype,
          torch.cuda.get_device_name() if device.type == "cuda" else "CPU", flush=True)
    for batch in args.batch:
        benchmark(batch, device, getattr(torch, args.dtype), args.repeats, args.check_pytorch,
                  memory=args.memory, backward=args.backward)
        if args.memory:
            gc.collect()
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
