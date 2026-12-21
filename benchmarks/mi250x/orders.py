"""Measure interaction order on the shared branch. CUDA --wide also checks the two wide premix implementations."""
import argparse
import csv
import inspect
import statistics
import time

import torch
from hippynn import custom_kernels as ck, settings
from hippynn.custom_kernels import interaction_sums as sums
from hippynn.custom_kernels.env.test_env import safe_synchronize
from hippynn.custom_kernels.utils import clear_pair_cache


def inputs(device, n, degree, width, layer):
    torch.manual_seed(93)
    species = torch.arange(n) % 3 if layer == "first" else None
    x = torch.nn.functional.one_hot(species, 3).float() if species is not None else torch.randn(n, width)
    first = torch.arange(n).repeat_interleave(degree)
    second = (first + torch.arange(1, degree + 1).repeat(n)) % n
    sense = torch.randn(len(first), 20)
    angular = torch.randn(len(first), 9)
    weights = torch.randn(20, width, x.shape[1]) / (20 * x.shape[1]) ** 0.5
    return [t.to(device) if t is not None else None for t in (sense, x, weights, first, second, angular, species)]


def evaluate(data):
    sense, x, weights, first, second, angular, species = data
    sense = sense.detach().requires_grad_()
    angular = angular.detach().requires_grad_()
    variables = [sense, angular]
    if species is None:
        x = x.detach().requires_grad_()
        variables.append(x)
        result = ck.interaction_sum(sense, x, weights, first, second, angular)
    else:
        result = ck.interaction_sum(sense, x, weights, first, second, angular, species=species)
    grads = torch.autograd.grad(result.square().mean(), variables)
    return (result.detach(), *grads)


def run(args):
    torch.set_num_threads(1)
    backend = "pytorch" if args.device == "cpu" else "auto"
    if args.wide:
        if args.device != "cuda" or not torch.cuda.is_available():
            raise ValueError("--wide requires CUDA or ROCm with Triton")
        from hippynn.custom_kernels.tensor_env import premix_triton
        if settings.TRITON_AUTOTUNE == "off":
            raise ValueError("Enable Triton autotuning for the automatic comparison")
    # "triton" falls back to indexmul only on wide tables. Keep narrow operations identical.
    modes = ["auto", "triton", "triton_tiled"] if args.wide else ["auto", "postmix", "premix"]
    has_species = "species" in inspect.signature(ck.interaction_sum).parameters
    layers = ["first", "hidden"] if has_species and not args.wide else ["hidden"]
    widths = (150, 256, 321, 513) if args.wide else (64, 150, 321)
    with open(args.output, "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["layer", "width", "atoms", "degree", "option", "choice", "cold_ms", "median_ms", "max_rel_l2"])
        for layer in layers:
            for width in widths:
                for degree in (3, 11, 32):
                    data = inputs(args.device, args.atoms, degree, width, layer)
                    choices, cold, samples, outputs = {}, {}, {m: [] for m in modes}, {}
                    if hasattr(sums, "_wide_cache"):
                        sums._wide_cache.clear()
                    saved = {}
                    for i in range(args.reps + 3):
                        for mode in modes if i % 2 == 0 else reversed(modes):
                            if args.wide:
                                settings.USE_PREMIX_KERNELS = mode
                            settings.INTERACTION_SCHEDULE = "premix" if args.wide else mode
                            ck.set_custom_kernels(backend)
                            sums._schedule_cache.clear()
                            if i > 0:
                                sums._schedule_cache.update(saved[mode])
                            clear_pair_cache()
                            safe_synchronize()
                            start = time.perf_counter()
                            result = evaluate(data)
                            safe_synchronize()
                            dt = 1000 * (time.perf_counter() - start)
                            if i == 0:
                                saved[mode] = sums._schedule_cache.copy()
                                cold[mode] = dt
                                if args.wide and mode == "auto":
                                    if not sums._wide_cache:
                                        raise RuntimeError("No wide operation was timed")
                                    choices[mode] = ",".join(
                                        f"{key[2]}x{key[3]} {key[4]} {fn.__name__}"
                                        for key, fn in sums._wide_cache.items()
                                    )
                                elif args.wide:
                                    choices[mode] = "indexmul" if mode == "triton" else "tiled"
                                else:
                                    choices[mode] = ",".join(fn.__name__ for fn in saved[mode].values())
                                outputs[mode] = tuple(t.cpu().double() for t in result)
                            elif i >= 3:
                                samples[mode].append(dt)
                    ref = outputs[modes[1]]
                    for mode in modes:
                        error = max(float((x - y).norm() / y.norm().clamp_min(1e-12))
                                    for x, y in zip(outputs[mode], ref, strict=True))
                        if not error < 1e-4:
                            raise ValueError((layer, width, degree, mode, error))
                        writer.writerow([layer, width, args.atoms, degree, mode, choices[mode], cold[mode],
                                         statistics.median(samples[mode]), error])
                    out.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("device", choices=["cpu", "mps", "cuda"])
    parser.add_argument("output")
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--atoms", type=int, default=96)
    parser.add_argument("--reps", type=int, default=11)
    run(parser.parse_args())
