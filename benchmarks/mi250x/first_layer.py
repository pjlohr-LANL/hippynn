"""Compare first-layer orders on the same model. Use the combined shared and selected-state checkout."""
import argparse
import csv
import time
from statistics import median

from models import ck, interaction_sums, make_case, safe_synchronize, settings, torch


def run(device, output):
    torch.set_num_threads(1)
    ck.set_custom_kernels("pytorch" if device == "cpu" else "auto")
    settings.WARN_LOW_DISTANCES = False
    settings.INTERACTION_SCHEDULE = "auto"
    with open(output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["device", "batch", "pairs", "features", "mode", "automatic", "postmix_ms", "premix_ms", "max_rel_l2"])
        for batch in (4, 32):
            for spacing in (1.15, 3.0):
                for width in (64, 150, 321):
                    for mode in ("ground", "selected"):
                        ck.clear_caches()
                        step, pairs = make_case("HipnnQuad", width, mode, spacing, batch, device)
                        step()
                        cache = interaction_sums._schedule_cache
                        first, = (k for k in cache if k[4])
                        automatic = cache[first].__name__
                        assert len(cache) == 2
                        opts = (interaction_sums.postmix, interaction_sums.premix)
                        times = {fn: [] for fn in opts}
                        values = {}
                        for i in range(24):
                            for fn in opts if i % 2 == 0 else reversed(opts):
                                cache[first] = fn
                                ck.utils.clear_pair_cache()
                                safe_synchronize()
                                start = time.perf_counter()
                                result = step()
                                safe_synchronize()
                                if i >= 4:
                                    times[fn].append(1000 * (time.perf_counter() - start))
                                if i == 0:
                                    values[fn] = [x.cpu().double() for x in result]
                        error = max(float((x-y).norm()/x.norm().clamp_min(1e-12))
                                    for x,y in zip(*values.values(), strict=True))
                        assert error < 1e-4
                        writer.writerow([device, batch, pairs, width, mode, automatic, *map(median, times.values()), error])
                        f.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("device", choices=["cpu", "mps", "cuda"])
    parser.add_argument("output")
    args = parser.parse_args()
    run(args.device, args.output)
