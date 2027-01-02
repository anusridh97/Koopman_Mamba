"""Compare CUDA evaluation schedules at a fixed token rate. No device work."""

import argparse
import json
from math import isfinite
from pathlib import Path

from plan import BATCH, STAGES
from validate import TOTAL, WINDOW


def estimate(c, *, train_tps=80_000, eval_tps=40_000, overhead_hours=None):
    """Project a complete run through the cap, including the locked test split."""
    if c.get("_check") or c.get("backend", "cuda") != "cuda":
        return {}
    until, cap = c.get("until", 64), c.get("max_length", 32768)
    dev, test = c.get("dev_pairs", 64), c.get("test_pairs", 256)
    devices = c.get("devices", 8)
    workers = c.get("parallel_evals", devices)
    if overhead_hours is None:
        overhead_hours = 1 if until == 64 else 2
    if (
        any(type(n) is not int for n in (until, cap, dev, test, devices, workers))
        or until not in (64, 128, 256, 512)
        or cap < dict(STAGES)[until]
        or cap & (cap - 1)
        or min(dev, test) < 2
        or devices not in (1, 2, 4, 8)
        or not 1 <= workers <= devices
        or not all(map(isfinite, (train_tps, eval_tps, overhead_hours)))
        or min(train_tps, eval_tps) <= 0
        or overhead_hours < 0
    ):
        raise ValueError("invalid CUDA schedule or throughput assumptions")

    def limit(step):
        return min(cap, 4 * dict(STAGES)[step])

    def plain(step):
        # Each pair has two documents. At each length we score two natural
        # inputs and two probes. The 2K row also needs a 1K natural reference.
        return 2 * (4 * (2 * limit(step) - WINDOW) + WINDOW // 2)

    later = [s for s, _ in STAGES if 64 < s <= until]
    validation_groups = [3, 9] + [6] * len(later)
    training = (9 * 64 + 6 * (until - 64)) * BATCH
    top = limit(until)
    grid_sum = 2 * top - WINDOW
    half_sum = top - WINDOW
    reset = 2 * (4 * (grid_sum - WINDOW) + half_sum)
    # Each phase has a pair count and the per-pair input cost of each job in
    # original lane order. The original later SKA base extension ran alone.
    phases = [
        (dev, [plain(64)] * 3),
        (min(8, dev), [plain(16)] * 9),
        (dev, [plain(64)] * 9),
        *((dev, [plain(s)] * 6) for s in later),
        (dev, [plain(until)] * 12 + [reset] * 8),
        (dev, [plain(until)] if later else []),
        (test, [plain(until)] * 9),
    ]
    # All reused rows belong to development pairs. At lengths above the base
    # grid, MIMO and SISO need one new natural + foil pass, shared by cue/load.
    extra = grid_sum - (2 * limit(64) - WINDOW)
    saved = {
        "ska_base": plain(64) if later else 0,
        "cue_and_load": 2 * (12 * (2 * grid_sum + WINDOW // 2) - 2 * 2 * extra),
        "reset_references": 2 * 8 * half_sum,
    }
    uncached = sum(pairs * sum(costs) for pairs, costs in phases)
    train_hours = training / train_tps / 3600

    def scenario(n, shard=False):
        def ceil_shard(count):
            return (count + n - 1) // n

        if shard:
            # The slowest worker at each barrier gets ceil(count/n) complete units.
            path = sum(ceil_shard(pairs) * sum(costs) for pairs, costs in phases)
            path -= ceil_shard(dev) * sum(saved.values())
            path += sum(validation_groups) * ceil_shard(TOTAL) * WINDOW
        else:
            path = sum(pairs * max(sum(costs[i::n]) for i in range(n)) for pairs, costs in phases)
            path += sum(map(ceil_shard, validation_groups)) * TOTAL * WINDOW
        hours = path / eval_tps / 3600
        return {
            "workers": n,
            "critical_path_eval_tokens": path,
            "evaluation_hours": round(hours, 4),
            "total_hours": round(train_hours + hours + overhead_hours, 4),
        }

    return {
        "scenario": "Assumed equal throughput across models and lengths through the cap. "
        "Overhead is an allowance. Excludes retries and external Avg-7.",
        "training_tps_all_devices": train_tps,
        "evaluation_tps_per_worker": eval_tps,
        "overhead_hours": overhead_hours,
        "training_hours": round(train_hours, 4),
        "training_tokens": training,
        "validation_tokens": sum(validation_groups) * TOTAL * WINDOW,
        "uncached_probe_input_tokens": uncached,
        "saved_probe_tokens": dev * sum(saved.values()),
        "savings_by_source": {name: dev * cost for name, cost in saved.items()},
        "probe_input_tokens": uncached - dev * sum(saved.values()),
        "legacy": scenario(min(3, devices)),
        "whole_jobs": scenario(devices),
        "sharded": scenario(workers, shard=True),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--train-tps", type=float, default=80_000, help="All GPUs combined")
    p.add_argument("--eval-tps", type=float, default=40_000, help="Per active GPU")
    p.add_argument("--overhead-hours", type=float)
    opts = vars(p.parse_args())
    config = json.loads(opts.pop("config").read_text())
    print(json.dumps(estimate(config, **opts), indent=2))
