"""Project a single-host TPU study and the same workload on eight H200s, on CPU."""

import argparse
import json
from math import isfinite
from pathlib import Path

from eval_budget import estimate as cuda_estimate
from plan import STAGES
from validate import TOTAL, WINDOW


def _padded(count, width):
    return (count + width - 1) // width * width


def _probe_tokens(c, width, reuse):
    """Forward input volume including copies added to fill the final JAX batch."""
    dev, test = c.get("dev_pairs", 64), c.get("test_pairs", 256)
    until, cap = c.get("until", 64), c.get("max_length", 32768)

    def grid(step):
        longest = min(cap, 4 * dict(STAGES)[step])
        return 2 * longest - WINDOW  # Sum of the 2K..longest grid.

    def plain(pairs, length_sum):
        # Full and swapped contexts use one sequence per document. The two
        # retrieval prompts share a batch, and the 2K row has a 1K reference.
        return (
            _padded(2 * pairs, width) * (2 * length_sum + WINDOW // 2)
            + _padded(4 * pairs, width) * length_sum
        )

    later = [step for step, _ in STAGES if 64 < step <= until]
    base, top = grid(64), grid(until)
    total = 12 * plain(dev, base) + 9 * plain(min(8, dev), grid(16))
    total += 6 * sum(plain(dev, grid(s)) for s in later)
    total += 9 * plain(test, top)
    docs, twins = _padded(2 * dev, width), _padded(4 * dev, width)

    # Each reset repeats all four changed forwards above 2K. Only the
    # reference losses from the half-length grid can be reused.
    total += 8 * (2 * docs + twins) * (top - WINDOW)
    if reuse:
        # The frozen SKA base adds plain rows beyond the pilot grid. Frozen
        # MIMO and SISO each add natural and swapped rows once for cue/load.
        extra = top - base
        total += (2 * docs + twins) * extra + 2 * (2 * docs) * extra
        total += 12 * twins * top
    else:
        total += 8 * docs * ((top - WINDOW) // 2)
        total += (12 + bool(later)) * plain(dev, top)
    return total


def _timing(training, evaluation, overhead, hourly):
    hours = training + evaluation + overhead
    result = dict(
        training_hours=round(training, 4),
        evaluation_hours=round(evaluation, 4),
        overhead_hours=overhead,
        total_hours=round(hours, 4),
    )
    if hourly is not None:
        result.update(hourly_usd=hourly, cost_usd=round(hours * hourly, 2))
    return result


def estimate(
    c,
    *,
    train_tps=None,
    eval_tps=None,
    overhead_hours=None,
    hourly=None,
    h200_hourly=None,
    h200_train_tps=80_000,
    h200_eval_tps=40_000,
    h200_overhead_hours=None,
):
    """Rates are aggregate except H200 evaluation. Prices cover the whole host."""
    if c.get("_check") or c.get("backend", "tpu") != "tpu":
        return {}
    devices = c.get("devices", 8)
    if type(devices) is not int or devices not in (1, 2, 4, 8) or c.get("parallel_evals", 1) != 1:
        raise ValueError("expected one TPU process with 1, 2, 4 or 8 local devices")
    # Planning assumptions per v6e device, scaled linearly. Override both
    # aggregate rates when modeling another TPU or using measured throughput.
    train_tps = 5100 * devices if train_tps is None else train_tps
    eval_tps = 24480 * devices if eval_tps is None else eval_tps
    if overhead_hours is None:
        overhead_hours = 2 if c.get("until", 64) == 64 else 4
    for value in (train_tps, eval_tps, overhead_hours, hourly, h200_hourly):
        if value is not None and (not isfinite(value) or value < 0):
            raise ValueError("invalid throughput, overhead or hourly price")
    if min(train_tps, eval_tps) <= 0:
        raise ValueError("throughput must be positive")

    gpu = cuda_estimate(
        dict(c, backend="cuda", devices=8, parallel_evals=8),
        train_tps=h200_train_tps,
        eval_tps=h200_eval_tps,
        overhead_hours=h200_overhead_hours,
    )
    for reuse, field in ((True, "probe_input_tokens"), (False, "uncached_probe_input_tokens")):
        if _probe_tokens(c, 1, reuse) != gpu[field]:
            raise ValueError("TPU and CUDA scoring budgets disagree")
    counts = {
        k: gpu[k]
        for k in (
            "training_tokens",
            "validation_tokens",
            "probe_input_tokens",
            "uncached_probe_input_tokens",
            "saved_probe_tokens",
            "savings_by_source",
        )
    }
    # Validation uses two windows per device. Each checkpoint has its own
    # final partial batch. Only original windows enter the PPL reduction.
    checks = counts["validation_tokens"] // (TOTAL * WINDOW)
    val = checks * _padded(TOTAL, 2 * devices) * WINDOW
    probes = _probe_tokens(c, devices, True)
    uncached = _probe_tokens(c, devices, False)
    train = counts["training_tokens"] / train_tps / 3600
    evaluation = (probes + val) / eval_tps / 3600
    tpu_hours = train + evaluation + overhead_hours
    gpu_train = counts["training_tokens"] / h200_train_tps / 3600
    gpu_eval = gpu["sharded"]["critical_path_eval_tokens"] / h200_eval_tps / 3600
    gpu_hours = gpu_train + gpu_eval + gpu["overhead_hours"]
    result = dict(
        scenario="Single host through the cap, one data order. Default TPU rates assume v6e "
        "and linear scaling. Fixed throughput across lengths. Excludes interruptions, "
        "external Avg-7, storage and transfers. Hardware fit and speed are unverified.",
        devices=devices,
        training_tps_all_devices=train_tps,
        evaluation_tps_all_devices=eval_tps,
        **counts,
        padded_probe_input_tokens=probes,
        padded_validation_tokens=val,
        **_timing(train, evaluation, overhead_hours, hourly),
        uncached=dict(
            padded_probe_input_tokens=uncached,
            **_timing(train, (uncached + val) / eval_tps / 3600, overhead_hours, hourly),
        ),
        h200=dict(
            devices=8,
            training_tps_all_devices=h200_train_tps,
            evaluation_tps_per_worker=h200_eval_tps,
            **_timing(gpu_train, gpu_eval, gpu["overhead_hours"], h200_hourly),
        ),
    )
    if h200_hourly is not None:
        result["break_even_tpu_hourly_usd"] = round(gpu_hours * h200_hourly / tpu_hours, 4)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--train-tps", type=float, help="TPU host training tokens/s")
    p.add_argument("--eval-tps", type=float, help="TPU host evaluation tokens/s including padding")
    p.add_argument("--overhead-hours", type=float, help="TPU host overhead")
    p.add_argument("--hourly", type=float, help="USD per TPU host-hour")
    p.add_argument("--h200-hourly", type=float, help="USD per eight-GPU host-hour")
    p.add_argument("--h200-train-tps", type=float, default=80_000, help="All eight GPUs combined")
    p.add_argument("--h200-eval-tps", type=float, default=40_000, help="Per active GPU")
    p.add_argument("--h200-overhead-hours", type=float)
    opts = vars(p.parse_args())
    config = json.loads(opts.pop("config").read_text())
    result = estimate(config, **opts)
    if not result:
        p.error("supply a TPU study config")
    print(json.dumps(result, indent=2, allow_nan=False))
