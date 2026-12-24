"""Measure complete energy and force updates on a reproducible synthetic batch."""

import argparse
import json
import math
import statistics
import time

import torch

import hippynn
from hippynn import custom_kernels, settings
from hippynn.custom_kernels import interaction_sums, registry

from force_training import NETWORKS, build_model, train_step


def make_batch(batch_size, atoms, states):
    """Jitter a lattice and apply a harmonic potential about each molecule's centroid."""
    rng = torch.Generator().manual_seed(0)
    side = math.ceil(atoms ** (1 / 3))
    index = torch.arange(atoms)
    grid = torch.stack((index % side, index // side % side, index // side**2), dim=1)
    xyz = 1.25 * grid + 0.25 * torch.rand(batch_size, atoms, 3, generator=rng)
    species = torch.tensor([1, 6, 8])[index % 3]
    data = {"Z": species.repeat(batch_size, 1), "R": xyz}
    relative = xyz - xyz.mean(dim=1, keepdim=True)
    for i in range(states):
        k = 0.01 * (1 + i)
        data[f"E{i}"] = i + 0.5 * k * relative.square().sum(dim=(1, 2))[:, None]
        data[f"F{i}"] = -k * relative
    return data


def kernel_choices():
    """Report the registered implementations bound to each kernel family."""
    selected = {}
    for family in (registry.MessagePassingKernels, registry.TensorMessagePassingKernels,
                   registry.IndexMulKernels, registry.PolynomialKernels):
        op = family.ops[0]
        selected[op] = [name for name in family.get_available_implementations(hidden=True)
                        if getattr(family.get_implementation(name), op) is getattr(custom_kernels, op)]
    return selected


def layer_orders(model):
    # A fixed order bypasses the schedule cache. This batch has two distinct weight shapes.
    for layer in model.modules():
        if not hasattr(layer, "int_weights"):
            continue
        shape = layer.int_weights.shape
        order = settings.INTERACTION_SCHEDULE
        if order in ("auto", "heuristic"):
            orders = {fn.__name__ for key, fn in interaction_sums._schedule_cache.items()
                      if key is not None and key[2] == shape}
            order = "/".join(sorted(orders)) or "unobserved"
        yield {"weights": list(shape), "order": order}


def measure(args):
    device = torch.device(args.device)
    torch.random.default_generator.manual_seed(args.seed)  # Initialize on CPU before moving the model.
    custom_kernels.clear_caches()
    data = make_batch(args.batch, args.atoms, args.states)
    data = {key: value.to(device) for key, value in data.items()}
    modules, names = build_model(args.network, args.states, possible_species=[0, 1, 6, 8],
                                 n_features=args.width, n_sensitivities=20, n_atom_layers=3,
                                 dist_soft_max=5.5, dist_hard_max=12.0)
    modules.model.to(device)
    modules.loss.to(device)
    optimizer = torch.optim.AdamW(modules.model.parameters(), lr=4e-4)

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "mps":
            torch.mps.synchronize()

    def update():
        synchronize()
        start = time.perf_counter()
        loss = train_step(modules, names, optimizer, data)
        synchronize()
        elapsed = 1000 * (time.perf_counter() - start)
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite training loss")
        return elapsed, value

    first_ms, first_loss = update()
    for _ in range(args.warmups):
        update()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for _ in range(args.steps):
        elapsed, final_loss = update()
        samples.append(elapsed)
    peak = {}
    if device.type == "cuda":
        peak = dict(allocated_bytes=torch.cuda.max_memory_allocated(device),
                    reserved_bytes=torch.cuda.max_memory_reserved(device))

    q1, median, q3 = statistics.quantiles(samples, n=4, method="inclusive")
    return dict(**vars(args), torch_version=str(torch.__version__), hippynn_version=hippynn.__version__,
                dtype=str(data["R"].dtype), threads=torch.get_num_threads(),
                requested_backend=settings.USE_CUSTOM_KERNELS, autotune=settings.TRITON_AUTOTUNE,
                backend=custom_kernels.CUSTOM_KERNELS_ACTIVE, kernels=kernel_choices(),
                schedule=settings.INTERACTION_SCHEDULE, layers=list(layer_orders(modules.model)),
                first_ms=first_ms, first_loss=first_loss, final_loss=final_loss,
                median_ms=median, q1_ms=q1, q3_ms=q3, frames_s=1000 * args.batch / median,
                samples_ms=samples, **peak)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", choices=NETWORKS, default="hipnn")
    parser.add_argument("--states", type=int, choices=(1, 4), default=1)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--atoms", type=int, default=15)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.width, args.batch, args.warmups) < 1 or min(args.atoms, args.steps) < 2:
        parser.error("Use positive dimensions and warmups, at least two atoms and at least two timed steps.")
    print(json.dumps(measure(args), allow_nan=False))


if __name__ == "__main__":
    main()
