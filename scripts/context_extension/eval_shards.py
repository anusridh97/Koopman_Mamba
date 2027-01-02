"""Verified evaluation receipts and ordered score merging for CUDA and TPU.

The driver stays CPU-only. A backend determines the work unit and how many
processes own devices. Scoring, selection and test locking share one protocol.
"""

import json
import math
import os
from pathlib import Path
import tempfile
import time

from compare import METRICS
from plan import digest
from validate import WINDOW


def publish(path, obj):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def merge_scores(paths, dest, job):
    """Never let partial, misordered or mixed results into model selection."""
    expected = {
        k: job[k]
        for k in (
            "kind",
            "readout",
            "signature",
            "step",
            "arm",
            "seed",
            "split",
            "records",
            "cue",
            "reset",
        )
    }
    if job.get("backend") == "tpu":
        expected.update(
            weight_hash=job["weight_hash"], adapter=f"jax-{job['block']}", tile=job["tile"]
        )
    elif job.get("weights"):
        expected.update(weight_hash=job["weight_hash"], lr=job["lr"])
    header = None
    cursor = 0
    tmp = dest.with_suffix(".partial")
    with tmp.open("w") as out:
        for start, stop, path in paths:
            if start != cursor or not start < stop <= job["pairs"]:
                raise ValueError("incorrect pair partition")
            with path.open() as src:
                head = json.loads(src.readline())
                if (
                    head["pairs"] != job["pairs"]
                    or head["lengths"] != job["lengths"]
                    or any(head["meta"].get(k) != v for k, v in expected.items())
                ):
                    raise ValueError(f"mismatched evaluation identity: {path}")
                if header is None:
                    header = head
                    print(json.dumps(head, allow_nan=False), file=out)
                elif head != header:
                    raise ValueError(f"inconsistent workers at {path}")
                for doc in range(2 * start, 2 * stop):
                    for n in job["lengths"]:
                        row = json.loads(src.readline())
                        if (
                            row["doc"] != doc
                            or row["pair"] != doc // 2
                            or row["length"] != n
                            or any(not math.isfinite(row[m]) for m in METRICS)
                        ):
                            raise ValueError(f"wrong row order or invalid score: {path}")
                        print(json.dumps(row, allow_nan=False), file=out)
                if json.loads(src.readline()) != {"complete": True} or src.read().strip():
                    raise ValueError("incomplete or surplus probe results")
            cursor = stop
        if cursor != job["pairs"]:
            raise ValueError("incomplete pair coverage")
        print(json.dumps(dict(complete=True)), file=out)
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(dest)


def part_paths(job, start, stop):
    parent = Path(job["root"]) / "parts" / f"{start:06d}-{stop:06d}"
    return parent / "done.json", parent / "scores.jsonl"


def verify_part(job, start, stop):
    done, path = part_paths(job, start, stop)
    meta = json.loads(done.read_text())
    if (
        meta["job"] != job
        or (meta["start"], meta["stop"]) != (start, stop)
        or not path.is_file()
        or digest(path) != meta["digest"]
    ):
        raise ValueError(f"changed shard at {path}")
    return path


def dispatch(study, jobs, launch):
    """Run one evaluation barrier. Reuse only complete and matching receipts."""
    if study.tpu:
        import tpu_shards as backend
    else:
        import cuda_shards as backend
    name = study.c["backend"]
    lanes = study.c["parallel_evals"]
    width = study.c["devices"] if study.tpu else lanes
    pending = [{} for _ in range(lanes)]
    results = {}
    specs = list(jobs.values())
    if len({j["root"] for j in specs}) != len(specs):
        raise ValueError("duplicate evaluation destination")
    started = time.monotonic()
    for key, job in jobs.items():
        root = Path(job["root"])
        root.mkdir(parents=True, exist_ok=True)
        done = root / "done.json"
        if done.exists():
            saved = json.loads(done.read_text())
            if saved["job"] != job:
                raise ValueError(f"changed evaluation at {done}")
            path = root / ("scores.jsonl" if job["task"] == "evaluate" else "validation.json")
            if digest(path) != saved["digest"]:
                raise ValueError(f"modified evaluation artifact at {path}")
            results[key] = (
                path if job["task"] == "evaluate" else json.loads(path.read_text())["ppl"]
            )
            continue
        for slot, start, stop in backend.slices(job, width):
            receipt, _ = part_paths(job, start, stop)
            if not receipt.exists():
                work = dict(job=job, start=start, stop=stop)
                if job["weights"] and not study.tpu:
                    # Starts from the parent's already SHA-verified training artifact.
                    work["weight_stamp"] = study.weight_stamps[job["weights"]]
                pending[slot].setdefault(job["kind"], []).append(work)

    if any(pending):
        logs = study.out / f"{name}-workers"
        logs.mkdir(exist_ok=True)
        phase = Path(tempfile.mkdtemp(prefix="phase-", dir=logs))
        backend.launch_phase(study, pending, phase, launch)

    for key, job in jobs.items():
        if key in results:
            continue
        root = Path(job["root"])
        paths = [(a, b, verify_part(job, a, b)) for _, a, b in backend.slices(job, width)]
        if job["task"] == "evaluate":
            path = root / "scores.jsonl"
            merge_scores(paths, path, job)
            value = path
        else:
            value = backend.merge_validation([p for _, _, p in paths], job["windows"])
            path = root / "validation.json"
            publish(path, dict(ppl=value, windows=job["windows"], tokens=WINDOW * job["windows"]))
        publish(
            root / "done.json",
            dict(
                job=job,
                result=str(value) if isinstance(value, Path) else value,
                digest=digest(path),
                shards=len(paths),
                lanes=min(lanes, len(paths)),
                devices=width,
                merge_complete_seconds_since_dispatch=time.monotonic() - started,
            ),
        )
        results[key] = value
    if any(pending):
        seconds = time.monotonic() - started
        shards = [item for lane in pending for work in lane.values() for item in work]
        # Record one wall clock per barrier including startup and merges. Concurrent
        # shards must never be summed to estimate the elapsed time of a phase.
        receipts = [
            json.loads(part_paths(w["job"], w["start"], w["stop"])[0].read_text()) for w in shards
        ]
        tokens = sum(r["input_tokens"] for r in receipts)
        summary = dict(
            seconds=seconds,
            input_tokens=tokens,
            aggregate_tokens_per_second=tokens / seconds,
            devices=width,
            **backend.performance(receipts),
            workers=sum(map(bool, pending)),
            shards=len(shards),
            roots=sorted({item["job"]["root"] for item in shards}),
        )
        if "padded_input_tokens" in summary:
            summary["padded_tokens_per_second"] = summary["padded_input_tokens"] / seconds
        publish(phase / "timing.json", summary)
        print(
            f"{name.upper()} evaluation: {seconds:.2f}s on {summary['workers']} worker(s), "
            f"{tokens / seconds:,.0f} input tokens/s across the host -> {phase}",
            flush=True,
        )
        if hasattr(study, "update_pace"):
            study.update_pace()
    return results
