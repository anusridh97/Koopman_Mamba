"""Single-host, batch-one CUDA evaluation. The parent process never initializes CUDA.

Keep each document pair together on a single device. Each lane handles its share
of every checkpoint. One fresh subprocess per kind and lane isolates Mamba imports,
amortizes initialization over checkpoints and releases all memory before training.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import json
import math
import os
import sys
import tempfile
import time

from compare import METRICS
from plan import Corpus, digest, load_tokenizer
from validate import WINDOW, merge_validation


def stamp(path):
    stat = Path(path).stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def publish(path, obj):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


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
    if job.get("weights"):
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
    lanes = study.c["parallel_evals"]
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
        for slot, start, stop in slices(job, lanes):
            receipt, _ = part_paths(job, start, stop)
            if not receipt.exists():
                work = dict(job=job, start=start, stop=stop)
                if job["weights"]:
                    # Starts from the parent's already SHA-verified training artifact.
                    work["weight_stamp"] = study.weight_stamps[job["weights"]]
                pending[slot].setdefault(job["kind"], []).append(work)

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

    if any(pending):
        logs = study.out / "cuda-workers"
        logs.mkdir(exist_ok=True)
        phase = Path(tempfile.mkdtemp(prefix="phase-", dir=logs))
        with ThreadPoolExecutor(max_workers=lanes) as pool:
            list(pool.map(lane, range(lanes)))

    for key, job in jobs.items():
        if key in results:
            continue
        root = Path(job["root"])
        paths = [(a, b, verify_part(job, a, b)) for _, a, b in slices(job, lanes)]
        if job["task"] == "evaluate":
            path = root / "scores.jsonl"
            merge_scores(paths, path, job)
            value = path
        else:
            value = merge_validation([p for _, _, p in paths], job["windows"])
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
            peak_allocated_bytes_per_gpu=max(r["peak_allocated_bytes"] for r in receipts),
            workers=sum(map(bool, pending)),
            shards=len(shards),
            roots=sorted({item["job"]["root"] for item in shards}),
        )
        publish(phase / "timing.json", summary)
        print(
            f"CUDA evaluation: {seconds:.2f}s on {summary['workers']} lanes, "
            f"{tokens / seconds:,.0f} input tokens/s across the host -> {phase}",
            flush=True,
        )
    return results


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

    if torch.cuda.device_count() != 1:
        raise RuntimeError("one visible GPU per evaluation worker required")
    first = work[0]["job"]
    net = adapters.load(first["kind"], Path(first["base"])).eval()
    adapters.set_readout(net, first["kind"], first["readout"])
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
