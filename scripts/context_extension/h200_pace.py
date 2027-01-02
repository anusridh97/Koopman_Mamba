"""Estimate the CUDA study's pace on CPU using only driver timing receipts."""

import argparse
import json
import math
from pathlib import Path

from h200_target import estimate
from plan import BATCH, STAGES


def _read(path):
    item = json.loads(path.read_text())
    if not isinstance(item, dict):
        raise ValueError("expected a JSON object")
    return item


def _seconds(receipt):
    seconds = receipt["seconds"]
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("invalid duration")
    return seconds


def _phase(roots, cap):
    """Classify the driver's merged output paths without opening any score files."""
    if not isinstance(roots, list) or not roots or len(roots) != len(set(roots)):
        raise ValueError("missing or duplicated roots")
    paths = [Path(p).parts for p in roots]
    if all(p[-1] == "validate" for p in paths):
        steps = {int(p[-2].rsplit("-", 1)[1]) for p in paths}
        (step,) = steps
        return f"validation_{step or 'base'}", None
    if not all(p[-1] == "evaluate" for p in paths):
        raise ValueError("unexpected task")
    ((split, step),) = {(p[-5], int(p[-4])) for p in paths}
    length = min(cap, 4 * dict(STAGES)[step])
    if split == "test":
        return "test", length
    if split != "dev":
        raise ValueError("unexpected data split")
    if all(p[-2] == "plain" for p in paths):
        if all(p[-3].endswith("-base") for p in paths):
            return ("dev_base" if step == 64 else "ska_extension"), length
        return f"dev_{step}", length
    if all(p[-2] == "load" and p[-3] in ("siso-base", "mimo-base") for p in paths):
        return "mamba_base_load", length
    return "controls", length


def report(out, hours=12, extra_hours=0):
    """Project the configured cap, including each measured phase's startup and I/O.

    Rates are ratios of total inputs and wall seconds. Multiplying a measured
    host rate by the number of lanes a second time would overstate throughput.
    """
    if not (math.isfinite(hours) and hours > 0 and math.isfinite(extra_hours) and extra_hours >= 0):
        raise ValueError("expected positive hours and nonnegative extra hours")
    root = Path(out)
    warnings = []
    phases = {}
    result = dict(
        target_hours=hours,
        extra_hours=extra_hours,
        training_tokens=0,
        evaluation_tokens=0,
        observed_training_tps=None,
        observed_evaluation_tps_per_gpu=None,
        observed_max_probe_length=None,
        projected_hours=None,
        under_target=None,
        warnings=warnings,
        by_phase=phases,
    )
    errors = (OSError, TypeError, ValueError, KeyError, IndexError, OverflowError)
    try:
        c = _read(root / "run.json")["config"]
        if (
            not isinstance(c, dict)
            or c.get("_check")
            or c.get("backend") != "cuda"
            or c.get("cuda_eval_mode", "sharded") != "sharded"
            or c.get("devices") != 8
            or c.get("parallel_evals", 8) != 8
        ):
            warnings.append(
                "Requires an eight-GPU sharded CUDA study. Check-only runs are excluded."
            )
            return result
        plan = estimate(c, hours=hours, overhead_hours=extra_hours)
    except errors:
        warnings.append("Missing or invalid run.json configuration.")
        return result

    until = c.get("until", 64)
    cap = c.get("max_length", 32768)
    planned = plan["by_phase"]
    result["planned_training_tokens"] = plan["training_tokens"]
    result["planned_evaluation_tokens"] = sum(p["input_tokens"] for p in planned.values())
    result["until"] = until
    train_seconds = eval_seconds = 0.0
    previous = 0
    steps = {}
    for end, _ in STAGES:
        if end <= until:
            steps[end] = end - previous
        previous = end
    jobs = set()
    for folder in sorted(root.glob("*/*/train")):
        try:
            receipt = _read(folder / "done.json")
            if len(list(folder.glob("attempt-*"))) > 1:
                warnings.append(f"Uncounted training retries in {folder.parent.name}.")
            kind = folder.parent.parent.name
            arm, s = folder.parent.name.rsplit("-", 1)
            step = int(s)
            if (
                kind not in ("ska", "mimo", "siso")
                or arm not in ("direct", "ladder", "reset")
                or Path(receipt["result"]).name != f"step-{step:04}.pt"
                or step not in steps
            ):
                raise ValueError("invalid training identity")
            elapsed = _seconds(receipt)
            jobs.add((kind, arm, step))
            train_seconds += elapsed
            result["training_tokens"] += steps[step] * BATCH
        except errors:
            warnings.append(f"Missing or invalid training receipt at {folder.relative_to(root)}.")
    # A phase includes concurrent workers. Never sum per-shard timings.
    for folder in sorted((root / "cuda-workers").glob("phase-*")):
        try:
            t = _read(folder / "timing.json")
            elapsed = _seconds(t)
            name, length = _phase(t["roots"], cap)
            tokens = t["input_tokens"]
            if (
                t["devices"] != 8
                or t["workers"] != 8
                or type(tokens) is not int
                or name in phases
                or tokens != planned[name]["input_tokens"]
            ):
                raise ValueError("unexpected phase coverage")
            phases[name] = dict(
                input_tokens=tokens, seconds=elapsed, evaluation_tps_per_gpu=tokens / elapsed / 8
            )
            eval_seconds += elapsed
            result["evaluation_tokens"] += tokens
            if length:
                result["observed_max_probe_length"] = max(
                    result["observed_max_probe_length"] or 0, length
                )
        except errors:
            warnings.append(f"Missing timing, incomplete work or duplicate phase at {folder.name}.")
    # A running study can have a prefix of the planned barriers. Missing
    # earlier barriers mean a logs-only copy lacks the time they consumed.
    if set(list(planned)[: len(phases)]) != phases.keys():
        warnings.append("Missing earlier evaluation phase timings.")
    for step in steps:
        arm_sets = [
            {a for k, a, s in jobs if k == kind and s == step} for kind in ("ska", "mimo", "siso")
        ]
        if not any(arm_sets) and f"dev_{step}" not in phases and f"validation_{step}" not in phases:
            continue
        expected = 3 if step <= 64 else 2
        if any(
            arms != arm_sets[0] or len(arms) != expected or "reset" not in arms for arms in arm_sets
        ):
            warnings.append(f"Incomplete training stage at step {step}.")
    observed_train = result["training_tokens"]
    observed_eval = result["evaluation_tokens"]
    result["training_seconds"] = train_seconds
    result["evaluation_seconds"] = eval_seconds
    if train_seconds:
        result["observed_training_tps"] = observed_train / train_seconds
    if eval_seconds:
        result["observed_evaluation_tps_per_gpu"] = observed_eval / eval_seconds / 8
    try:
        if (root / "endpoint.json").exists() and _read(root / "endpoint.json")["step"] != until:
            warnings.append("Locked endpoint is below the configured cap.")
        if (root / "summary.json").exists():
            summary = _read(root / "summary.json")
            if summary.get("stage") != until or "test" not in summary:
                warnings.append("Study stopped early or withheld the test set.")
            if observed_train != plan["training_tokens"] or phases.keys() != planned.keys():
                warnings.append("Summary has incomplete timing coverage.")
    except errors:
        warnings.append("Unreadable endpoint or summary.")
    if not observed_train or not result["observed_max_probe_length"]:
        warnings.append("A complete training stage and probe timing are needed for a projection.")
    if warnings:
        return result

    # Project the logical evaluation volume. The observed aggregate rate
    # already reflects the slowest lane, parity checks and extra audit passes.
    train_total = plan["training_tokens"] * train_seconds / observed_train
    eval_total = result["planned_evaluation_tokens"] * eval_seconds / observed_eval
    total = train_total + eval_total + extra_hours * 3600
    result.update(
        projected_hours=total / 3600,
        under_target=total < hours * 3600,
        projected_training_hours=train_total / 3600,
        projected_evaluation_hours=eval_total / 3600,
    )
    if phases.keys() != planned.keys():
        warnings.append("Extrapolation assumes the same aggregate throughput on unmeasured phases.")
    if result["observed_max_probe_length"] < min(cap, 4 * dict(STAGES)[until]):
        warnings.append("The longest planned contexts have not yet been timed.")
    if extra_hours == 0:
        warnings.append(
            "Excludes preflight, downstream checks and other time outside timed phases. Supply --extra-hours to budget for them."
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path, help="Study root containing run.json")
    p.add_argument("--hours", type=float, default=12, help="Strict through-cap time target")
    p.add_argument(
        "--extra-hours",
        type=float,
        default=0,
        help="Time outside training receipts and evaluation phases",
    )
    print(json.dumps(report(**vars(p.parse_args())), indent=2, allow_nan=False))
