"""Paired long-prefill throughput trial on eight GPUs. Dry run by default."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import tempfile

import eval_shards
import run
from compare import read
from plan import Corpus, digest

PAIRS = 8


def settings(config):
    c = run.settings(config)
    if (c["backend"], c["devices"], c["parallel_evals"], c.get("cuda_eval_mode")) != (
        "cuda",
        8,
        8,
        "sharded",
    ):
        raise ValueError(
            "benchmark requires sharded CUDA with eight GPUs and eight evaluation workers"
        )
    if not (c["eval_batch_tokens"] or c["ska_eval_fast"]):
        raise ValueError("enable at least one CUDA optimization for the A/B comparison")
    out = Path(c["out"])
    dest = out.with_name(out.name + ".bench")
    if dest.is_symlink():
        raise ValueError("benchmark output cannot be a symlink")
    return run.settings(dict(config, out=str(dest), dev_pairs=PAIRS))


def plan(c):
    lengths = run.lengths(c, c["until"])[-2:]
    # These two grid points need the 2K and shorter half-length references.
    refs = {2048, lengths[0] // 2} - set(lengths)
    tokens = 2 * PAIRS * len(run.KINDS) * (4 * sum(lengths) + sum(refs))
    return dict(
        out=c["out"],
        lengths=lengths,
        dev_pairs=PAIRS,
        models=list(run.KINDS),
        devices=8,
        training_tokens=0,
        readout=c["readout"],
        test=False,
        logical_inputs_per_phase=tokens,
        eval_batch_tokens=c["eval_batch_tokens"],
        ska_eval_fast=c["ska_eval_fast"],
        scope="Frozen bases, dev only. Reference first, then optimized. Separate preflight. "
        "The second phase may benefit from warm caches. Timing includes model loading and "
        "merges. Per-model shard rates exclude loading and include any first-shape "
        "audits. Rates use logical inputs, excluding duplicate audit work from the "
        "numerator. No full-study speed claim.",
    )


def prepare(c, out, top):
    # The benchmark must be safe on a dev-only pack. Never call the study's
    # pack builder or open training, validation or final-test files.
    data = Corpus(c["data"])
    docs = data.rows("dev")
    if docs.shape[0] < 2 * PAIRS or docs.shape[1] <= top:
        raise ValueError("need at least sixteen dev documents at the target length plus one token")
    tok = Path(c["tokenizer"]) / "tokenizer.json"
    tok_hash = digest(tok)
    if data.meta.get("tokenizer_sha256", tok_hash) != tok_hash:
        raise ValueError("development tokenizer mismatch")
    upstream = Path(c["mamba_repo"]) / "mamba_ssm/models/mixer_seq_simple.py"
    files = {str(tok): tok_hash, str(upstream): digest(upstream)}
    for kind, directory in c["bases"].items():
        names = ("meta.pt", "model.pt") if kind == "ska" else ("config.json", "pytorch_model.bin")
        for name in names:
            path = Path(directory) / name
            files[str(path)] = digest(path)
        if files[str(Path(directory) / names[1])] != run.WEIGHTS[kind]:
            raise ValueError(f"wrong archived {kind} weights")
    run.pin(out / "inputs.json", dict(data=data.signature, files=files))
    return data.signature


def seconds(record):
    value = record.get("seconds")
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("missing or invalid benchmark timing")
    return value


def phase(study, label, spec):
    # Whole phases are the unit of recovery. Timing just the remaining
    # shards after interruption would give a fictitious throughput.
    out = study.out
    receipt = out / f"{label}.json"
    saved = json.loads(receipt.read_text()) if receipt.exists() else None
    if saved is None:
        attempt = Path(tempfile.mkdtemp(prefix=label + "-", dir=out))
    else:
        attempt = Path(saved["attempt"])
        if attempt.resolve().parent != out or not attempt.name.startswith(label + "-"):
            raise ValueError("invalid benchmark attempt")
    jobs = {}
    for kind in run.KINDS:
        job = study.probe_job(kind, "base", study.c["until"])
        job.update(
            root=str(attempt / kind),
            lengths=spec["lengths"],
            pairs=PAIRS,
            eval_batch_tokens=0 if label == "reference" else spec["eval_batch_tokens"],
            ska_eval_fast=False if label == "reference" else spec["ska_eval_fast"],
        )
        if saved is not None and not (attempt / kind / "done.json").is_file():
            raise ValueError("missing completed benchmark job")
        jobs[kind] = job
    paths = eval_shards.dispatch(study, jobs, run.run_process)
    roots = sorted(j["root"] for j in jobs.values())
    timings = [
        p
        for p in (out / "cuda-workers").glob("phase-*/timing.json")
        if json.loads(p.read_text()).get("roots") == roots
    ]
    if len(timings) != 1:
        raise ValueError("missing or ambiguous benchmark timing")
    record = json.loads(timings[0].read_text())
    duration = seconds(record)
    tokens = spec["logical_inputs_per_phase"]
    if (record["workers"], record["devices"], record["shards"], record["input_tokens"]) != (
        8,
        8,
        24,
        tokens,
    ):
        raise ValueError("incomplete benchmark phase")
    by_model = {}
    for kind, job in jobs.items():
        shards = []
        counters = Counter()
        for i in range(PAIRS):
            eval_shards.verify_part(job, i, i + 1)
            done, _ = eval_shards.part_paths(job, i, i + 1)
            part = json.loads(done.read_text())
            if part["input_tokens"] * 24 != tokens or seconds(part) > duration:
                raise ValueError("inconsistent shard timing or workload")
            counters.update(
                {k: v for k, v in part.get("optimization", {}).items() if type(v) is int}
            )
            shards.append(part)
        by_model[kind] = dict(
            optimization=dict(counters),
            slowest_lane_tps=shards[0]["input_tokens"] / max(map(seconds, shards)),
            peak_allocated_bytes=max(p["peak_allocated_bytes"] for p in shards),
        )
    stats = dict(
        attempt=str(attempt),
        timing=str(timings[0]),
        timing_hash=digest(timings[0]),
        seconds=duration,
        host_tps=tokens / duration,
        per_gpu_tps=tokens / duration / 8,
        by_model=by_model,
        scores={k: digest(p) for k, p in paths.items()},
    )
    run.pin(receipt, stats)
    return paths, stats


def execute(c):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or "LOCAL_RANK" in os.environ:
        raise RuntimeError("launch once outside torchrun")
    out = Path(c["out"])
    spec = plan(c)
    with run.exclusive(out) as lease:
        source = {
            str(path.relative_to(run.REPO)): digest(path)
            for base in (
                run.HERE,
                run.REPO / "koopman_lm",
                run.REPO / "experimentation" / "training",
            )
            for path in base.rglob("*.py")
        }
        run.pin(out / "run.json", dict(benchmark=spec, config=c, source=source))
        study = run.CudaStudy(c, lease, prepare(c, out, spec["lengths"][-1]))
        study.preflights([(k, "base", 0) for k in run.KINDS])
        ref, before = phase(study, "reference", spec)
        fast, after = phase(study, "optimized", spec)
        for kind in run.KINDS:
            if read(ref[kind]) != read(fast[kind]):
                raise ValueError(
                    f"{kind} benchmark header or scores differ, speed comparison withheld"
                )
        result = dict(
            **spec,
            exact_parity=True,
            reference=before,
            optimized=after,
            phase_speedup=before["seconds"] / after["seconds"],
        )
        run.pin(out / "summary.json", result)
        return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args(argv)
    c = settings(json.loads(a.config.read_text()))
    print(json.dumps(execute(c) if a.execute else plan(c), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
