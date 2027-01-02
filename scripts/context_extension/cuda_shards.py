"""Single-host CUDA evaluation with optional guarded, equal-length batches. The parent process never initializes CUDA.

Keep each document pair together on a single device. Each lane handles its share
of every checkpoint. One fresh subprocess per kind and lane isolates Mamba imports,
amortizes initialization over checkpoints and releases all memory before training.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import tempfile
import time

from eval_shards import (
    merge_scores as merge_scores,
    part_paths,
    publish,
    verify_part as verify_part,
)
from plan import Corpus, digest, load_tokenizer
from validate import WINDOW, merge_validation as merge_validation


def stamp(path):
    stat = Path(path).stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def slices(job, lanes):
    """Deterministic [lo, hi) ranges. Keep long test retries to a few pairs."""
    total = job.get("pairs") or job["windows"]
    limit = total
    if job["task"] == "evaluate":
        # About 16M ordinary prefill inputs per receipt for the full grids.
        limit = max(1, (16 * 1024**2) // (2 * (4 * sum(job["lengths"]) + 1024)))
    for slot in range(lanes):
        first, last = slot * total // lanes, (slot + 1) * total // lanes
        for start in range(first, last, limit):
            yield slot, start, min(last, start + limit)


def launch_phase(study, pending, phase, launch):
    lanes = len(pending)

    def lane(slot):
        for kind, work in pending[slot].items():
            # A worker starts with the base. Switch at most once per continuation.
            work.sort(key=lambda item: item["job"]["weights"] or "")
            attempt = Path(tempfile.mkdtemp(prefix=f"{kind}-gpu{slot}-", dir=phase))
            task = attempt / "work.json"
            publish(task, work)
            log = attempt / "log.txt"
            env = study.environment(kind, slot)
            env.setdefault("OMP_NUM_THREADS", "1")
            env.setdefault("TOKENIZERS_PARALLELISM", "false")
            print(f"CUDA slot {slot} {kind} ({len(work)} shards) -> {log}", flush=True)
            launch([sys.executable, Path(__file__).resolve(), task], log, env, study.lease)

    with ThreadPoolExecutor(max_workers=lanes) as pool:
        list(pool.map(lane, range(lanes)))


def performance(receipts):
    counters = (
        "probe_audit_tokens",
        "probe_mismatches",
        "probe_oom_count",
        "probe_single_tokens",
        "probe_batched_tokens",
        "probe_batches",
        "validation_oom_count",
        "validation_mismatch_count",
        "validation_audit_tokens",
        "validation_batched_tokens",
        "validation_single_tokens",
        "ska_reference_calls",
        "ska_optimized_calls",
        "ska_parity_checks",
        "ska_parity_fallbacks",
    )
    # These rates isolate work on each architecture. Summed worker time
    # includes concurrent lanes and cannot be used as phase wall time.
    profile = {}
    for r in receipts:
        for length, row in r.get("optimization", {}).get("lengths", {}).items():
            group = profile.setdefault(r["job"]["kind"], {}).setdefault(
                length, dict(input_tokens=0, worker_seconds=0.0)
            )
            group["input_tokens"] += row["input_tokens"]
            group["worker_seconds"] += row["seconds"]
    for model in profile.values():
        for row in model.values():
            if row["worker_seconds"]:
                row["logical_tokens_per_worker_second"] = (
                    row["input_tokens"] / row["worker_seconds"]
                )
    return dict(
        probes_by_model_and_length=profile,
        peak_allocated_bytes_per_gpu=max(r["peak_allocated_bytes"] for r in receipts),
        optimization={
            k: sum(r.get("optimization", {}).get(k, 0) for r in receipts) for k in counters
        },
    )


def restore(net, job, expected_stamp):
    """Copy model tensors from a trusted, already verified file. Skip Adam I/O."""
    import torch

    path = job["weights"]
    if stamp(path) != expected_stamp:
        raise ValueError("checkpoint changed since digest verification")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    sig = state["signature"]
    if (
        state["step"] != job["step"]
        or sig["data"] != job["signature"]
        or any(sig[k] != job[k] for k in ("kind", "arm", "lr", "readout"))
    ):
        raise ValueError("wrong continuation metadata")
    net.load_state_dict(state["model"], strict=True)
    if stamp(path) != expected_stamp:
        raise ValueError("checkpoint changed during load")


def worker(work):
    import torch
    import evaluate
    import validate
    import adapters
    from ska_eval import optimized_ska

    if torch.cuda.device_count() != 1:
        raise RuntimeError("one visible GPU per evaluation worker required")
    first = work[0]["job"]
    net = adapters.load(first["kind"], Path(first["base"])).eval()
    adapters.set_readout(net, first["kind"], first["readout"])
    eval_cache, ska_memo = {}, {}
    current = identity = None
    corpus = encoder = None
    for item in work:
        job = item["job"]
        if any(job[k] != first[k] for k in ("kind", "base", "readout", "signature")):
            raise ValueError("mixed models or inputs in a single worker")
        expected = (
            job["arm"],
            job["step"],
            job["lr"],
            job["weight_hash"],
            item.get("weight_stamp"),
        )
        if job["weights"] != current:
            if not job["weights"]:
                raise ValueError("base evaluation must precede continuation loads")
            restore(net, job, item["weight_stamp"])
            current, identity = job["weights"], expected
            eval_cache.clear()
            ska_memo.clear()
        elif current and (expected != identity or stamp(current) != item["weight_stamp"]):
            raise ValueError("changed checkpoint identity for cached model")
        elif not current and (job["step"] != 0 or job["arm"] != "base" or job["weight_hash"]):
            raise ValueError("invalid base checkpoint metadata")
        a, b = item["start"], item["stop"]
        receipt, dest = part_paths(job, a, b)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".attempt-") as tmp:
            args = SimpleNamespace(**job, start=a, stop=b, out=Path(tmp) / "part.jsonl")
            for k in ("data", "val", "base", "tokenizer", "weights", "reuse"):
                if getattr(args, k, None):
                    setattr(args, k, Path(getattr(args, k)))
            before = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            args.eval_cache = eval_cache
            args.eval_stats = {}
            with optimized_ska(
                job.get("ska_eval_fast", False) and job["kind"] == "ska", args.eval_stats, ska_memo
            ):
                if job["task"] == "evaluate":
                    if corpus is None:
                        corpus = Corpus(args.data)
                        encoder = load_tokenizer(args.tokenizer)
                    if corpus.signature != args.signature:
                        raise ValueError("changed data manifest")
                    if args.reuse and digest(args.reuse) != args.reuse_hash:
                        raise ValueError("changed reference results")
                    args.corpus = corpus
                    args.encoder = encoder
                    args.weight_meta = {k: job[k] for k in ("step", "arm", "lr")}
                    tokens = evaluate.score(args, net)
                elif job["task"] == "validate":
                    validate.run(args, net)
                    tokens = (b - a) * WINDOW
                else:
                    raise ValueError("invalid CUDA task")
            args.out.replace(dest)
        rec = dict(
            job=job,
            start=a,
            stop=b,
            input_tokens=tokens,
            optimization=args.eval_stats,
            digest=digest(dest),
            seconds=time.monotonic() - before,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        )
        publish(receipt, rec)
        print(
            json.dumps(dict(root=job["root"], start=a, stop=b, seconds=rec["seconds"])), flush=True
        )


if __name__ == "__main__":
    worker(json.loads(Path(sys.argv[1]).read_text()))
