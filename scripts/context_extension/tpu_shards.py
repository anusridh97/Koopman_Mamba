"""Single-host TPU evaluation. The driver imports this module without initializing JAX.

A single process owns the local mesh for each phase. Split work into aligned
ranges for interruption recovery, independently of how JAX partitions devices.
"""

import json
import math
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from eval_shards import part_paths, publish
from plan import Corpus, digest, load_tokenizer
from validate import TOTAL


def slices(job, devices):
    """A partial device batch is allowed only at the end of the entire job."""
    if job["task"] == "validate":
        total = job["windows"]
        alignment = job["batch"] * devices
        limit = 2048
    else:
        total = job["pairs"]
        alignment = max(1, devices // 2)
        # Aim for 16M inputs per receipt. At 256K on eight devices, four
        # document pairs occupy one natural batch and two batches of twins.
        limit = (16 * 1024**2) // (2 * (4 * sum(job["lengths"]) + 1024))
    limit = max(alignment, limit // alignment * alignment)
    for start in range(0, total, limit):
        yield 0, start, min(start + limit, total)


def merge_validation(paths, windows):
    """Match runner.validate's FP64 mean of per-token losses in original order."""
    if not 1 <= windows <= TOTAL:
        raise ValueError("invalid TPU validation size")
    losses = []
    for path in paths:
        part = json.loads(path.read_text())
        a, b, values = part["start"], part["stop"], part["losses"]
        if (
            type(a) is not int
            or type(b) is not int
            or a != len(losses)
            or not a < b <= windows
            or not isinstance(values, list)
            or len(values) != b - a
            or any(type(x) not in (int, float) or x < 0 or not math.isfinite(x) for x in values)
        ):
            raise ValueError(f"invalid validation shard {path}")
        losses.extend(values)
    if len(losses) != windows:
        raise ValueError("incomplete validation")
    nll = float(np.asarray(losses).mean(dtype=np.float64))
    if not math.isfinite(nll) or nll > math.log(sys.float_info.max):
        raise ValueError("invalid TPU perplexity")
    return math.exp(nll)


def launch_phase(study, pending, phase, launch):
    if len(pending) != 1:
        raise ValueError("one process must own the TPU mesh")
    work = [item for tasks in pending[0].values() for item in tasks]
    # Same checkpoint stays resident across control modes and chunk boundaries.
    work.sort(key=lambda item: (item["job"]["kind"], item["job"]["weights"] or ""))
    path = phase / "work.json"
    publish(path, work)
    env = study.environment(work[0]["job"]["kind"], 0)
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    log = phase / "log.txt"
    print(f"TPU mesh ({study.c['devices']} devices, {len(work)} shards) -> {log}", flush=True)
    launch([sys.executable, Path(__file__).resolve(), path], log, env, study.lease)


def performance(receipts):
    memory = [r.get("peak_bytes_in_use") for r in receipts]
    return dict(
        padded_input_tokens=sum(r["padded_input_tokens"] for r in receipts),
        peak_bytes_in_use_per_device=max(memory) if all(x is not None for x in memory) else None,
    )


def verify_model(a, meta):
    if (a.arm, a.step, a.kind) != (meta["arm"], meta["step"], meta["kind"]):
        raise ValueError("checkpoint does not match requested study arm")
    if a.weights:
        expected = {
            k: getattr(a, k)
            for k in ("arm", "kind", "lr", "devices", "block", "tile", "micro_tokens")
        }
        expected["data"] = a.signature
        if any(meta["signature"].get(k) != v for k, v in expected.items()):
            raise ValueError("continuation signature differs from requested evaluation")
    elif a.arm != "base" or a.step != 0:
        raise ValueError("invalid base evaluation")


def worker(work, mesh, runner):
    """Restore only the model tensors and keep one checkpoint on device at a time."""
    first = work[0]["job"]
    data = Corpus(Path(first["data"]))
    if data.signature != first["signature"]:
        raise ValueError("changed TPU corpus manifest")
    encoder = tokenizer = resident = model = None
    for item in work:
        job = item["job"]
        if (
            job["backend"] != "tpu"
            or job["devices"] != mesh.size
            or any(
                job[key] != first[key]
                for key in ("data", "signature", "block", "tile", "micro_tokens")
            )
        ):
            raise ValueError("inconsistent TPU mesh or inputs")
        start, stop = item["start"], item["stop"]
        done, dest = part_paths(job, start, stop)
        dest.parent.mkdir(parents=True, exist_ok=True)
        a = SimpleNamespace(**job, start=start, stop=stop)
        for k in ("base", "weights", "data", "val", "reuse", "tokenizer"):
            if getattr(a, k, None):
                setattr(a, k, Path(getattr(a, k)))
        manifest = (a.weights or a.base) / "manifest.json"
        if digest(manifest) != a.weight_hash:
            raise ValueError("changed evaluation checkpoint")
        key = (a.kind, a.base, a.weights, a.weight_hash)
        if key != resident:
            # All predictions have been copied to host. Drop the old device
            # arrays before loading the next ~6 GB of FP32 weights.
            del model
            model = runner.inference_model(a, mesh)
            resident = key
            if digest(manifest) != a.weight_hash:
                raise ValueError("checkpoint changed during load")
        verify_model(a, model[0])
        before = time.monotonic()
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".attempt-") as tmp:
            a.out = Path(tmp) / "part.jsonl"
            if a.task == "validate":
                stats = runner.validate(a, mesh, model=model)
            elif a.task == "evaluate":
                if tokenizer != a.tokenizer:
                    encoder = load_tokenizer(a.tokenizer)
                    tokenizer = a.tokenizer
                stats = runner.evaluate(a, mesh, model=model, data=data, tok=encoder)
            else:
                raise ValueError("unknown TPU evaluation task")
            a.out.replace(dest)
        seconds = time.monotonic() - before
        memory = [(d.memory_stats() or {}).get("peak_bytes_in_use") for d in mesh.devices.flat]
        if all(v is not None for v in memory):
            stats["peak_bytes_in_use"] = int(max(memory))
        publish(
            done,
            dict(job=job, start=start, stop=stop, seconds=seconds, digest=digest(dest), **stats),
        )
        print(
            json.dumps(dict(root=a.root, start=start, stop=stop, seconds=seconds, **stats)),
            flush=True,
        )


def main(path):
    sys.path.insert(0, str(Path(__file__).resolve().parent / "tpu"))
    import jax
    import engine
    import runner

    work = json.loads(path.read_text())
    count = work[0]["job"]["devices"]
    devices = jax.local_devices()
    if jax.default_backend() != "tpu" or count not in (1, 2, 4, 8) or count > len(devices):
        raise RuntimeError("requested local TPU mesh unavailable")
    mesh = engine.device_mesh(devices[:count])
    print(
        json.dumps(dict(jax=jax.__version__, device=devices[0].device_kind, devices=mesh.size)),
        flush=True,
    )
    worker(work, mesh, runner)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
