"""Compare HIP-NN-TS interaction schedules for inference, including compiled backwards."""
import argparse
import csv
import math
import time
from statistics import median

import torch
import torch._functorch.config as functorch_config

from models import ck, interaction_sums as sums, make_case, make_model, settings


# Change pair counts at fixed atom count, then change batch size and system size.
standard_cases = [(32, 3., (3, 2, 2)), (32, 1.15, (3, 2, 2)), (4, 1.15, (3, 2, 2)), (12, .9, (4, 3, 3))]
# Keep the original dense endpoint. Spacings sample distinct neighbor shells of the seeded grid.
spacings = (3., 2.82, 2.5, 2.31, 2.1, 1.9, 1.8, 1.785, 1.7, 1.63, 1.5, 1.4, 1.3, 1.25, 1.15, .9)
density_cases = [(12, spacing, (4, 3, 3)) for spacing in spacings]
workloads = {"forward": ("ground", 0), "ground": ("ground", 1), "excited": ("excited", 2),
             "excited_couplings": ("selected", 4)}
standard_orders = ("auto", "postmix", "premix", "post_pre", "pre_post")


def configure(net, order):
    if order in ("post_pre", "pre_post"):
        # Only the mixed controls bypass dispatch. Use fresh modules for every policy.
        settings.INTERACTION_SCHEDULE = "auto"
        for layer, choice in zip(net.interaction_layers, order.split("_"), strict=True):
            layer.interaction_sum = sums.premix if choice == "pre" else sums.postmix
    else:
        settings.INTERACTION_SCHEDULE = order


def automatic(net, compiled):
    if compiled:
        # The pinned compiled selector compares pair costs and never fills the eager cache.
        angular = torch.empty(0, 9)
        costs = [sums._pair_costs(layer.int_weights, angular) for layer in net.interaction_layers]
        return [("premix" if pre < post else "postmix") for pre, post in costs]
    by_shape = {key[2]: fn.__name__ for key, fn in sums._schedule_cache.items()}
    return [by_shape[layer.int_weights.shape] for layer in net.interaction_layers]


def check_backward(net, step, expected, atoms, pairs):
    # Observe actual reverse passes outside the timed region and the compiled forward.
    calls = []

    def observe(module, args, features):
        if args[0].shape[0] != atoms or args[1].numel() != pairs:
            raise RuntimeError(f"Expected {atoms} atoms and {pairs} directed pairs at the network input")
        node = features[-1].grad_fn
        if "CompiledFunctionBackward" not in type(node).__name__:
            raise RuntimeError(f"Expected a compiled backward, got {node}")
        node.register_hook(lambda *args: calls.append(1))

    with net.register_forward_hook(observe):
        step()
    if len(calls) != expected:
        raise RuntimeError(f"Expected {expected} compiled backwards, saw {len(calls)}")


def measure(step, forward, args):
    times = []
    for i in range(args.reps + 3):
        ck.utils.clear_pair_cache()
        if args.device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        values = step(forward_only=forward)
        if args.device == "cuda":
            torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start))
    return median(times[3:]), [v.cpu().double() for v in values]


def benchmark(args, width, workload):
    mode, backwards = workloads[workload]
    cases = standard_cases
    orders = standard_orders
    if args.density:
        cases = density_cases[::-1] if args.reverse else density_cases
        orders = ("auto", "postmix", "post_pre")
    settings.INTERACTION_SCHEDULE = "postmix"
    ck.clear_caches()
    graph, _ = make_model("HipnnQuad", width, mode, args.device)
    graph.requires_grad_(False)
    reference = {}
    for i, (batch, spacing, shape) in enumerate(cases):
        step, _ = make_case("HipnnQuad", width, mode, spacing, batch, args.device, graph=graph, grid_shape=shape)
        ck.utils.clear_pair_cache()
        reference[i] = [v.cpu().double() for v in step(forward_only=backwards == 0)]
    for compiled in ((True,) if args.density else (False, True)):
        rows = {}
        for order in reversed(orders) if args.reverse else orders:
            torch.compiler.reset()
            ck.clear_caches()
            graph, net = make_model("HipnnQuad", width, mode, args.device)
            graph.requires_grad_(False)
            configure(net, order)
            if compiled:
                net.forward = torch.compile(net.forward, dynamic=True, fullgraph=True, backend="inductor")
            for i, (batch, spacing, shape) in enumerate(cases):
                step, pairs = make_case("HipnnQuad", width, mode, spacing, batch, args.device,
                                        graph=graph, grid_shape=shape)
                atoms = batch * math.prod(shape)
                row = rows.setdefault(i, dict(width=width, workload=workload, execution="compiled" if compiled else "eager",
                                              batch=batch, atoms=atoms, pairs=pairs, reps=args.reps,
                                              reverse=args.reverse, max_rel_l2=0.))
                if args.density:
                    row.update(spacing=spacing, neighbors=pairs / atoms)
                sums._schedule_cache.clear()
                with torch.compiler.set_stance("fail_on_recompile" if compiled and i else "default"):
                    if compiled and backwards:
                        check_backward(net, step, backwards, atoms, pairs)
                    ms, values = measure(step, backwards == 0, args)
                if order == "auto":
                    row["first"], row["hidden"] = automatic(net, compiled)
                row[order + "_ms"] = ms
                for x, y in zip(values, reference[i], strict=True):
                    if x.shape != y.shape:
                        raise RuntimeError("Output shapes differ")
                    error = float((x-y).norm() / y.norm().clamp_min(1e-12))
                    if not error < 1e-4:
                        raise RuntimeError(f"{row} {order} relative L2 {error}")
                    row["max_rel_l2"] = max(row["max_rel_l2"], error)
        for row in rows.values():
            best = min(orders[1:], key=lambda name: row[name + "_ms"])
            row["best_forced"] = best
            row["auto_over_best"] = row["auto_ms"] / row[best + "_ms"]
            if args.density:
                row["post_pre_over_postmix"] = row["post_pre_ms"] / row["postmix_ms"]
            yield row


def run(args):
    torch.set_num_threads(1)
    settings.WARN_LOW_DISTANCES = False
    # Excited-state inference reuses saved tensors for several reverse passes.
    functorch_config.donated_buffer = False
    if args.device == "cpu":
        settings.USE_ENV_KERNELS = "pytorch_raw"
        ck.set_custom_kernels("pytorch")
    elif ck.set_custom_kernels("auto") != "triton" or torch.get_float32_matmul_precision() != "highest":
        raise RuntimeError("Expected Triton and full FP32 precision")
    with open(args.output, "x", newline="") as out:
        writer = None
        for width in args.widths:
            for workload in workloads:
                if args.density and workload == "forward":
                    continue
                for row in benchmark(args, width, workload):
                    if writer is None:
                        writer = csv.DictWriter(out, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                    out.flush()
                    print(width, workload, row["execution"], row["pairs"], row["best_forced"],
                          round(row["auto_over_best"], 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "cuda"))
    parser.add_argument("output")
    parser.add_argument("--widths", nargs="+", type=int, default=[64, 150, 321])
    parser.add_argument("--reps", type=int, default=11)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--density", action="store_true", help="Sweep neighbor counts for compiled forces at 432 atoms")
    args = parser.parse_args()
    if args.reps < 1 or any(width <= 3 for width in args.widths):
        parser.error("Use positive repetitions and hidden widths above the three input features")
    run(args)
