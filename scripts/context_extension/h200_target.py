"""CPU-only deadline analysis for the matched sharded CUDA experiment."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from eval_budget import estimate as schedule
from plan import STAGES
from validate import TOTAL, WINDOW


def _work(c):
    """Yield phase, architecture, actual forward length, units and tokens per unit.

    A validation unit is one window. A probe unit is a whole matched pair.
    Each job has the same contiguous partition at its phase, so one lane
    receives ceil(units/workers) units for every job in that phase.
    """
    until, cap = c.get("until", 64), c.get("max_length", 32768)
    dev, test = c.get("dev_pairs", 64), c.get("test_pairs", 256)
    models = ("ska", "mimo", "siso")

    def grid(step):
        top = min(cap, 4 * dict(STAGES)[step])
        return [1 << i for i in range(WINDOW.bit_length() - 1, top.bit_length())]

    def validation(stage, arms):
        for kind in models:
            yield f"validation_{stage}", kind, WINDOW, TOTAL, arms * WINDOW

    def plain(phase, step, pairs, arms):
        # Two documents per pair. Full, swapped and both twins per length,
        # plus one 1K reference per document. Other references are cached.
        for kind in models:
            yield phase, kind, WINDOW // 2, pairs, arms * WINDOW
            for length in grid(step):
                yield phase, kind, length, pairs, arms * 2 * 4 * length

    yield from validation("base", 1)
    yield from plain("dev_base", 64, dev, 1)
    yield from plain("dev_16", 16, min(8, dev), 3)
    for step, _ in STAGES[1:]:
        if step > until:
            break
        arms = 3 if step == 64 else 2
        yield from validation(step, arms)
        yield from plain(f"dev_{step}", step, dev, arms)

    top, base = grid(until), grid(64)
    extended = len(top) > len(base)
    for length in top[len(base) :]:
        yield "ska_extension", "ska", length, dev, 2 * 4 * length

    for kind in models:
        for length in top:
            # Query-first and 32-record twins on the base and selected arm.
            per_doc = 2 * 2 * 2
            if kind == "ska" and length > WINDOW:
                # Two checkpoints, four interventions, four changed forwards.
                per_doc += 2 * 4 * 4
            if kind != "ska" and extended:
                # Delay the frozen model's load control until cue supplies
                # the missing natural and swapped losses above the pilot grid.
                per_doc -= 2
                if length > base[-1]:
                    per_doc += 2
            yield "controls", kind, length, dev, 2 * per_doc * length

    if extended:
        for kind in ("mimo", "siso"):
            for length in top:
                yield "mamba_base_load", kind, length, dev, 2 * 2 * length
    yield from plain("test", until, test, 3)


def estimate(
    c,
    *,
    hours=12,
    train_tps=80_000,
    eval_tps=40_000,
    overhead_hours=None,
    ska_tps=None,
    mimo_tps=None,
    siso_tps=None,
):
    """Count forwarded inputs and solve for a strict end-to-end time target."""
    if c.get("_check") or c.get("backend", "cuda") != "cuda":
        return {}
    if c.get("cuda_eval_mode", "sharded") != "sharded":
        raise ValueError("expected sharded CUDA evaluation")
    overrides = dict(ska=ska_tps, mimo=mimo_tps, siso=siso_tps)
    rates = {k: eval_tps if value is None else value for k, value in overrides.items()}
    if any(not math.isfinite(v) or v <= 0 for v in (hours, *rates.values())):
        raise ValueError("target and evaluation rates must be finite and positive")
    ref = schedule(c, train_tps=train_tps, eval_tps=eval_tps, overhead_hours=overhead_hours)
    workers = ref["sharded"]["workers"]
    overhead = ref["overhead_hours"]
    train = ref["training_tokens"]
    groups = {key: {} for key in ("by_phase", "by_model", "by_length", "by_task")}
    inputs, path = Counter(), Counter()
    for phase, kind, length, units, volume in _work(c):
        task = "validation" if phase.startswith("validation_") else "probes"
        logical = units * volume
        critical = ((units + workers - 1) // workers) * volume
        inputs[task] += logical
        path[kind] += critical
        for key, label in (
            ("by_phase", phase),
            ("by_model", kind),
            ("by_length", length),
            ("by_task", task),
        ):
            row = groups[key].setdefault(label, Counter())
            row["input_tokens"] += logical
            row["critical_path_eval_tokens"] += critical
            row["evaluation_hours"] += critical / rates[kind] / 3600
    for rows in groups.values():
        for row in rows.values():
            row["evaluation_hours"] = round(row["evaluation_hours"], 6)
    groups["by_length"] = dict(sorted(groups["by_length"].items()))
    tokens = sum(path.values())
    if (
        inputs["validation"] != ref["validation_tokens"]
        or inputs["probes"] != ref["probe_input_tokens"]
        or tokens != ref["sharded"]["critical_path_eval_tokens"]
    ):
        raise ValueError("workload breakdown disagrees with the CUDA schedule")

    eval_seconds = sum(count / rates[k] for k, count in path.items())

    def projection(rate):
        train_seconds = train / rate
        seconds_left = (hours - overhead) * 3600 - train_seconds
        total = train_seconds + eval_seconds + overhead * 3600
        return dict(
            training_tps_all_devices=rate,
            training_hours=round(train_seconds / 3600, 4),
            evaluation_budget_hours=round(seconds_left / 3600, 4),
            # The decision uses full precision. A rate exactly at the target
            # is insufficient, hence floor + 1 rather than ceil.
            required_eval_tps_per_gpu=math.floor(tokens / seconds_left) + 1
            if seconds_left > 0
            else None,
            total_hours=round(total / 3600, 4),
            under_target=total < hours * 3600,
        )

    return dict(
        assumptions="Complete sharded run through the cap including final testing. "
        "Each architecture uses its supplied rate across lengths and validation. "
        "Include all extra work (startup, parity checks, I/O, Avg-7, retries) in overhead. "
        "Required rates use the time-weighted effective throughput per active GPU. "
        "Null means training and overhead exhaust the target.",
        target_hours=hours,
        workers=workers,
        training_tokens=train,
        eval_tps_per_gpu_by_model=rates,
        effective_eval_tps_per_gpu=round(tokens / eval_seconds, 2),
        critical_path_eval_tokens=tokens,
        evaluation_hours=round(eval_seconds / 3600, 4),
        overhead_hours=overhead,
        **projection(train_tps),
        training_scenarios=[projection(rate) for rate in (80_000, 100_000, 120_000, 140_000)],
        **groups,
    )


def calibrated_rates(config, summary):
    """Transfer the slower lane for each model from a matching frozen-base trial."""
    top = min(config.get("max_length", 32768), 4 * dict(STAGES)[config.get("until", 64)])
    if (
        summary.get("exact_parity") is not True
        or summary.get("test") is not False
        or summary.get("lengths") != [top // 2, top]
        or summary.get("devices") != 8
        or config.get("devices", 8) != 8
        or config.get("parallel_evals", 8) != 8
        or summary.get("eval_batch_tokens") != config.get("eval_batch_tokens", 0)
        or summary.get("ska_eval_fast") != config.get("ska_eval_fast", False)
        or summary.get("readout") != config.get("readout", 64)
    ):
        raise ValueError("need a parity-checked eight-GPU trial with matching lengths and settings")
    models = summary["optimized"]["by_model"]
    return {k + "_tps": models[k]["slowest_lane_tps"] for k in ("ska", "mimo", "siso")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--hours", type=float, default=12, help="Strict end-to-end target")
    parser.add_argument(
        "--train-tps", type=float, default=80_000, help="Training tokens/s across the host"
    )
    parser.add_argument(
        "--eval-tps", type=float, default=40_000, help="Evaluation input tokens/s per GPU"
    )
    parser.add_argument("--overhead-hours", type=float, help="Time outside model throughput")
    for kind in ("ska", "mimo", "siso"):
        parser.add_argument(
            f"--{kind}-tps", type=float, help=f"Override {kind} evaluation inputs/s per GPU"
        )
    parser.add_argument(
        "--benchmark", type=Path, help="Use per-model rates from an h200_bench summary"
    )
    opts = vars(parser.parse_args())
    config = json.loads(opts.pop("config").read_text())
    trial = opts.pop("benchmark")
    if trial:
        if (
            any(opts[k + "_tps"] is not None for k in ("ska", "mimo", "siso"))
            or opts["eval_tps"] != 40000
        ):
            parser.error("--benchmark supplies all evaluation rates")
        opts.update(calibrated_rates(config, json.loads(trial.read_text())))
    result = estimate(config, **opts)
    if trial and result:
        result["benchmark"] = str(trial)
        result["assumptions"] = (
            "Scenario extrapolated from each model's slowest optimized dev shard. "
            "Shard times include first-batch checks. Budget separately for model loads, "
            "preflights, merges and downstream tasks. Shorter lengths, validation, "
            "continuations and resets can run at different rates. "
            "This scenario is not an end-to-end timing."
        )
    if not result:
        parser.error("supply a sharded CUDA study config")
    print(json.dumps(result, indent=2, allow_nan=False))
