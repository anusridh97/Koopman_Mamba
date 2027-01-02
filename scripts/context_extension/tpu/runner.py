"""JAX backend for the matched context driver. One process per TPU host."""

import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from functools import lru_cache, partial

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P
from checkpoints import embedding, inspect, layout, packed_layout, read_tree, write_tree
import engine
from identities import WEIGHTS, PARAMS, VAL, REFERENCE
from plan import BATCH, Corpus, digest, length, rate, TOKENIZER, load_tokenizer
from stimuli import probes
from plan import save_parity


def code_id():
    h = hashlib.sha256()
    for p in sorted(HERE.parent.rglob("*.py")):
        h.update(str(p.relative_to(HERE.parent)).encode())
        h.update(digest(p).encode())
    return h.hexdigest()


def verify(kind, path, step=None):
    meta = inspect(path)
    if (kind, WEIGHTS[kind], PARAMS[kind]) != (meta["kind"], meta["base_sha256"], meta["params"]):
        raise ValueError("wrong model identity")
    if step is not None and meta["step"] != step:
        raise ValueError("wrong checkpoint step")
    return meta


def signature(a, mesh, data):
    return dict(
        kind=a.kind,
        arm=a.arm,
        devices=mesh.size,
        code=code_id(),
        data=data.signature,
        lr=a.lr,
        block=a.block,
        tile=a.tile,
        micro_tokens=a.micro_tokens,
        jax=jax.__version__,
        device=mesh.devices.flat[0].device_kind,
        base=digest(a.base / "manifest.json"),
    )


def train(a, mesh):
    data = Corpus(a.data)
    if not (
        0 < a.lr <= 0.001 and 1 <= a.until <= min(data.meta["steps"], 512) and a.save_every > 0
    ):
        raise ValueError("invalid training limits")
    initial = verify(a.kind, a.base, 0)
    sig = signature(a, mesh, data)
    start = 1
    if a.previous:
        previous = verify(a.kind, a.previous)
        if previous["signature"] != sig:
            raise ValueError("checkpoint and runtime do not match")
        start = previous["step"] + 1
    if start > a.until:
        raise ValueError("empty training range")
    a.out.mkdir(exist_ok=False, parents=True)
    (a.out / "run.json").write_text(json.dumps(sig, indent=2))
    shapes, stacks = layout(a.kind)
    expected = packed_layout(shapes, stacks)
    parts = engine.partition(expected, mesh)
    transfer = engine.place(mesh, parts)
    w = read_tree(a.previous or a.base, "model", expected, transfer)
    if a.previous:
        m, v = [read_tree(a.previous, k, expected, transfer) for k in ("mu", "nu")]
    else:
        m, v = engine.zeros_like_sharded(w), engine.zeros_like_sharded(w)
    fn = engine.update_function(
        partial(engine.objective, a.kind, block=a.block, tile=a.tile),
        mesh,
        parts,
        engine.decay_mask(shapes, stacks),
    )
    sharding = NamedSharding(mesh, P("dp"))
    seen = set()
    for step in range(start, a.until + 1):
        now = time.perf_counter()
        n = length(a.arm, step)
        rows = data.batch(step, 0, 1)
        x, y = engine.batches(rows, mesh.size, n, a.micro_tokens)
        if x.size != BATCH:
            raise ValueError("incorrect global token count")
        xb, yb = jax.device_put(x, sharding), jax.device_put(y, sharding)
        lr = rate(step, a.lr)
        w, m, v, value, norm = fn(w, m, v, xb, yb, np.int32(step), np.float32(lr))
        value, norm = map(float, jax.device_get((value, norm)))
        elapsed = time.perf_counter() - now
        if not (math.isfinite(value) and math.isfinite(norm)):
            raise FloatingPointError(f"non-finite update at {step}, checkpoint withheld")
        stats = dict(
            step=step,
            context=n,
            global_tokens=BATCH * step,
            lr=lr,
            nll=value,
            grad_preclip=norm,
            seconds=elapsed,
            tps=BATCH / elapsed,
            first_shape=x.shape not in seen,
        )
        # Runtime memory stats are optional on some TPU runtimes.
        memory = [d.memory_stats() or {} for d in mesh.devices.flat]
        for key in ("peak_bytes_in_use", "bytes_in_use", "bytes_limit"):
            if all(key in stats_d for stats_d in memory):
                stats[key] = int(max(stats_d[key] for stats_d in memory))
        seen.add(x.shape)
        print(json.dumps(stats), flush=True)
        with (a.out / "updates.jsonl").open("a") as f:
            print(json.dumps(stats), file=f)
        if step == a.until or step % a.save_every == 0:
            meta = {**initial, "step": step, "arm": a.arm, "signature": sig}
            meta.pop("tensors")
            write_tree(
                a.out / f"step-{step:04}.pt",
                meta,
                dict(model=w.items(), mu=m.items(), nu=v.items()),
            )


def inference_model(a, mesh):
    base = verify(a.kind, a.base, 0)
    m = verify(a.kind, a.weights) if a.weights else base
    if a.weights:
        sig = m["signature"]
        if (
            sig["base"] != digest(a.base / "manifest.json")
            or sig["block"] != a.block
            or sig["code"] != code_id()
        ):
            raise ValueError("wrong base, code or block size for continuation")
        if a.data and sig["data"] != Corpus(a.data).signature:
            raise ValueError("wrong continuation corpus")
    expected = packed_layout(*layout(a.kind))
    w = read_tree(
        a.weights or a.base, "model", expected, engine.place(mesh, {k: P() for k in expected})
    )
    return m, w


def distributed(fn, mesh):
    # Inputs are whole documents. Each device owns complete sequences.
    return jax.jit(
        jax.shard_map(
            fn, mesh=mesh, in_specs=(P(), P("dp"), P("dp")), out_specs=P("dp"), check_vma=False
        )
    )


def map_batches(fn, w, x, y, mesh, batch=1):
    """Overlap transfers and execution, with at most two batches in flight."""
    if len(x) != len(y) or len(x) == 0:
        raise ValueError("empty or unmatched input")
    if type(batch) is not int or batch < 1:
        raise ValueError("expected a positive integer batch size")
    size = mesh.size * batch
    sharding = NamedSharding(mesh, P("dp"))
    pending = deque()

    def put(t, start, count):
        # Most host slices need at most a dtype conversion, not a gather.
        rows = t[start : start + count]
        if count < size:
            padded = np.empty((size, *rows.shape[1:]), dtype=np.int32)
            padded[:count] = rows
            padded[count:] = rows[-1]
            rows = padded
        return jax.device_put(np.ascontiguousarray(rows, dtype=np.int32), sharding)

    def consume():
        result, count = pending.popleft()
        return np.asarray(result)[:count]

    for start in range(0, len(x), size):
        count = min(size, len(x) - start)
        result = fn(w, put(x, start, count), put(y, start, count))
        result.copy_to_host_async()
        pending.append((result, count))
        if len(pending) == 2:
            yield consume()
    while pending:
        yield consume()


def nll_fn(a, mesh, reset="none"):
    return _compiled_nll(mesh, a.kind, a.block, a.tile, reset)


@lru_cache(maxsize=16)
def _compiled_nll(mesh, kind, block, tile, reset):
    # Keep parameters dynamic. Only the immutable graph configuration is shared
    # across the base, continuations, and repeated evaluation ranges.
    def forward(w, x, y):
        h = engine.hidden(kind, w, x, remat=False, reset=reset, block=block)
        table = w[embedding(kind)]
        return jax.vmap(lambda r, t: engine.ce(r, t, table, tile=tile))(h[:, -y.shape[1] :], y)

    return distributed(forward, mesh)


def _file_identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=1)
def _validation_data(path, identity, expected_digest):
    # One verified read-only mapping per worker. Rehash on file changes.
    if digest(path) != expected_digest:
        raise ValueError("incorrect validation data")
    tokens = np.memmap(path, dtype="<u4", mode="r")
    if len(tokens) != 19000089 or _file_identity(path) != identity:
        raise ValueError("changed or incorrectly sized validation data")
    return tokens


def validate(a, mesh, model=None):
    """Score whole windows in [start, stop). Each loss is a per-token mean."""
    windows = a.windows if a.windows is not None else 9276
    start = getattr(a, "start", 0)
    stop = getattr(a, "stop", None)
    stop = windows if stop is None else stop
    if (
        any(type(n) is not int for n in (start, stop, windows))
        or not 0 <= start < stop <= windows <= 9276
    ):
        raise ValueError("invalid validation window range")
    f = a.val / "train.bin"
    tokens = _validation_data(f, _file_identity(f), VAL)
    _, w = model if model is not None else inference_model(a, mesh)
    t = tokens[start * 2048 : stop * 2048 + 1]
    x, y = t[:-1].reshape(-1, 2048), t[1:].reshape(-1, 2048)
    batch = getattr(a, "batch", 2)
    losses = np.concatenate(list(map_batches(nll_fn(a, mesh), w, x, y, mesh, batch=batch)))
    count = stop - start
    if losses.shape != (count,) or not np.isfinite(losses).all() or np.any(losses < 0):
        raise ValueError("invalid validation losses")
    if getattr(a, "out", None) is not None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("x") as stream:
            json.dump(dict(start=start, stop=stop, losses=losses.tolist()), stream, allow_nan=False)
    else:
        nll = float(losses.mean(dtype=np.float64))
        print(
            json.dumps(
                dict(
                    nll=nll, ppl=math.exp(nll), tokens=count * 2048, archive_ppl=REFERENCE[a.kind]
                ),
                allow_nan=False,
            )
        )
    size = mesh.size * batch
    padded = ((count + size - 1) // size) * size
    return dict(input_tokens=count * 2048, padded_input_tokens=padded * 2048)


def last_fn(a, mesh):
    return _compiled_last(mesh, a.kind, a.block, a.reset)


@lru_cache(maxsize=16)
def _compiled_last(mesh, kind, block, reset):
    # The last-token projection has no loss tiling.
    def forward(w, x, codes):
        h = engine.hidden(kind, w, x, remat=False, reset=reset, block=block)
        z = engine.project(h[:, -1], w[embedding(kind)])
        picked = jnp.take_along_axis(z, codes, axis=1)
        best = jnp.max(z, axis=1, keepdims=True)
        count = jnp.sum(z == best, axis=1, keepdims=True)
        return jnp.concatenate([picked, best, count], axis=1)

    return distributed(forward, mesh)


def hits(z):
    if z.shape != (2, 10) or not np.isfinite(z).all():
        raise ValueError("invalid probe scores")
    chosen = z[:, :8]
    correct = chosen[[0, 1], [0, 1]]
    ok = (chosen.max(1) == correct) & ((chosen == correct[:, None]).sum(1) == 1)
    greedy = (z[:, 8] == correct) & (z[:, 9] == 1)
    return dict(
        acc8=float(ok.mean()),
        both=float(ok.all()),
        top1=float(greedy.mean()),
        margin=float((z[0, 0] - z[0, 1] + z[1, 1] - z[1, 0]) / 2),
    )


def _dev_reference(a, info, pairs, start, stop):
    """Read only complete, matched dev scores. A cue can supply natural losses to load."""
    from compare import METRICS, read

    path = getattr(a, "reuse", None)
    if path is None:
        return {}
    if info["split"] != "dev":
        raise ValueError("reuse is restricted to development scores")
    expected = getattr(a, "reuse_hash", None)
    if expected is not None and digest(path) != expected:
        raise ValueError("changed development scores")
    header, rows = read(path)
    plain = dict(info, reset="none", records=8, cue=False)
    allowed = [plain]
    if info["reset"] == "none" and info["records"] == 32 and not info["cue"]:
        allowed.append(dict(plain, cue=True))
    if header["meta"] not in allowed or header["pairs"] != pairs:
        raise ValueError("incompatible reuse source")
    if not header["lengths"] or sorted(set(header["lengths"])) != header["lengths"]:
        raise ValueError("invalid reference lengths")
    previous = {}
    for row in rows:
        if not all(math.isfinite(row[k]) for k in METRICS):
            raise ValueError("nonfinite reference score")
        if start <= row["pair"] < stop:
            previous.setdefault(row["length"], []).append(row)
    return previous


def evaluate(a, mesh, model=None, data=None, tok=None):
    """Score the global pair range [start, stop) and return work before/after padding.

    Shards contain whole matched pairs. The header is the full job's identity,
    so merged results use the same format as an independent single-job call.
    """

    if data is None:
        data = Corpus(a.data)
    tok_hash = digest(a.tokenizer / "tokenizer.json")
    if data.meta.get("tokenizer_sha256", tok_hash) != tok_hash:
        raise ValueError("tokenizer mismatch")
    if tok is None:
        tok = load_tokenizer(a.tokenizer)

    @lru_cache(maxsize=4096)
    def encode(s):
        return tok.encode(s, add_special_tokens=False).ids

    pairs = a.pairs if a.pairs is not None else data.meta["pairs"]
    start = getattr(a, "start", 0)
    stop = getattr(a, "stop", None)
    if stop is None:
        stop = pairs
    lengths = sorted(set(a.lengths))
    if not 0 <= start < stop <= pairs <= data.meta["pairs"] or a.out.exists():
        raise ValueError("invalid pair count, shard range or output exists")
    if not lengths or any(n < 2048 or n & (n - 1) or n > data.meta["span"] for n in lengths):
        raise ValueError("invalid scoring length")
    if a.reset != "none" and (a.kind != "ska" or lengths[0] <= 2048):
        raise ValueError("need nonempty prefix for SKA branch resets")
    checkpoint = a.weights or a.base
    if model is None:
        meta, w = inference_model(a, mesh)
    else:
        meta, w = model
        if meta != inspect(checkpoint) or meta["kind"] != a.kind:
            raise ValueError("wrong resident checkpoint")
    info = dict(
        kind=a.kind,
        readout=0,
        reset=a.reset,
        split=a.split,
        signature=data.signature,
        seed=a.seed,
        records=a.records,
        cue=a.cue,
        step=meta["step"],
        arm=meta["arm"],
        tokenizer=TOKENIZER,
        tokenizer_hash=tok_hash,
        script=code_id(),
        adapter=f"jax-{a.block}",
        tile=a.tile,
        weight_hash=digest(checkpoint / "manifest.json"),
    )
    previous = _dev_reference(a, info, pairs, start, stop)
    plain = a.reset == "none" and not a.cue and a.records == 8
    rows = data.rows(a.split)[2 * start : 2 * stop]
    if len(rows) != 2 * (stop - start) or rows.shape[1] <= lengths[-1]:
        raise ValueError("incomplete document bank")
    x, y = rows[:, :-1], rows[:, -256:]
    natural = nll_fn(a, mesh)
    loss_fn = nll_fn(a, mesh, a.reset) if a.reset != "none" else natural
    probe_fn = last_fn(a, mesh)
    work = dict(input_tokens=0, padded_input_tokens=0)

    def score(fn, inputs, labels):
        # Probe and natural batches both use one sequence per local device.
        count, n = inputs.shape
        work["input_tokens"] += count * n
        work["padded_input_tokens"] += ((count + mesh.size - 1) // mesh.size) * mesh.size * n
        return np.concatenate(list(map_batches(fn, w, inputs, labels, mesh)))

    # Preserve JAX FP32 subtraction when the reference is read back from JSON.
    cache = {
        n: np.asarray([r["nll"] for r in records], dtype=np.float32)
        for n, records in previous.items()
    }

    def baseline(n):
        if n not in cache:
            cache[n] = score(natural, x[:, -n:], y)
        return cache[n]

    results = {}
    for n in lengths:
        prior = previous.get(n)
        if plain and prior is not None:
            for r in prior:
                results[r["doc"], n] = r
            continue
        inputs = x[:, -n:]
        # Resets change full and swapped predictions. They only share unaffected
        # short and half-length baselines. Cue/load reuse natural metrics only.
        if a.reset != "none" or prior is None:
            foil = inputs.copy()
            foil[:, : n // 2] = inputs[np.arange(len(inputs)) ^ 1, : n // 2]
            full = baseline(n) if a.reset == "none" else score(loss_fn, inputs, y)
            swap = score(loss_fn, foil, y)
            short, half = baseline(2048), baseline(n // 2)
            metrics = [
                dict(
                    nll=float(full[j]),
                    half_gain=float(half[j] - full[j]),
                    short_gain=float(short[j] - full[j]),
                    swap_gain=float(swap[j] - full[j]),
                )
                for j in range(len(inputs))
            ]
        else:
            keys = ("nll", "half_gain", "short_gain", "swap_gain")
            metrics = [{k: r[k] for k in keys} for r in prior]
        # Stage a bounded number of complete twins, even on the longest grids.
        for first in range(0, len(x), mesh.size):
            prompts, options, details = [], [], []
            for j in range(first, min(len(x), first + mesh.size)):
                doc = 2 * start + j
                depth = (0.05, 0.25, 0.45)[doc % 3]
                p, q, codes, lag = probes(inputs[j], encode, [a.seed, doc], a.records, depth, a.cue)
                prompts.extend([p, q])
                options.extend([codes, codes])
                details.append((j, doc, depth, lag))
            z = score(probe_fn, np.stack(prompts), np.asarray(options))
            for i, (j, doc, depth, lag) in enumerate(details):
                results[doc, n] = dict(
                    pair=doc // 2,
                    doc=doc,
                    length=n,
                    depth=depth,
                    lag=lag,
                    **metrics[j],
                    **hits(z[2 * i : 2 * i + 2]),
                )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as stream:
        print(json.dumps(dict(meta=info, pairs=pairs, lengths=lengths)), file=stream)
        for key in sorted(results):
            print(json.dumps(results[key], allow_nan=False), file=stream)
        print(json.dumps({"complete": True}), file=stream)
    return work


def preflight(a, mesh):
    # No updates. Test causal prefix invariance and the training graph on a
    # real dev window. The archived PPL gate is run separately by run.py.
    _, w = inference_model(a, mesh)
    doc = Corpus(a.data).rows("dev")[0, -2049:].astype(np.int32)

    def run(w, x, y):
        def measure(p):
            h = engine.hidden(a.kind, p, x, block=a.block)
            loss = engine.ce(h, y, p[embedding(a.kind)], tile=a.tile)
            return loss, (h[:, 1023], h[:, -1])

        (value, (middle, last)), g = jax.value_and_grad(measure, has_aux=True)(w)
        alt = x.at[:, 1024:].set((x[:, 1024:] + 397) % 128000)
        twin = engine.hidden(a.kind, w, alt, remat=False, block=a.block)[:, 1023]
        diff = jnp.linalg.norm(twin - middle) / jnp.maximum(1e-8, jnp.linalg.norm(middle))
        grad_norm = jnp.sqrt(sum((v * v).sum() for v in g.values()))
        stats = jnp.stack((value, diff, grad_norm))[None, :]
        if a.parity:
            return jnp.concatenate([stats, engine.project(last, w[embedding(a.kind)])], axis=1)
        return stats

    values = np.asarray(
        distributed(run, mesh)(
            w, np.tile(doc[:-1], (mesh.size, 1)), np.tile(doc[1:], (mesh.size, 1))
        )
    )
    if (
        not np.isfinite(values).all()
        or values[:, 1].max() > 1e-4
        or values[:, 2].min() <= 0
        or np.ptp(values[:, 0]) > 1e-4
    ):
        raise RuntimeError("prefix, gradient, or device agreement failed")
    save_parity(a.parity, a.kind, doc, values[0, 0], values[0, 2], values[0, 3:])
    print(
        json.dumps(
            dict(
                nll=float(values[0, 0]),
                prefix_rel=float(values[:, 1].max()),
                grad_norm=float(values[0, 2]),
            )
        )
    )


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("train", "evaluate", "preflight", "validate"))
    p.add_argument("--kind", choices=list(WEIGHTS), required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--readout", type=int, choices=[0], default=0)
    p.add_argument("--devices", type=int)
    p.add_argument("--arm", choices=["ladder", "direct", "reset"])
    p.add_argument("--until", type=int)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--save-every", type=int, default=64)
    p.add_argument("--block", type=int, choices=[64, 128, 256], default=128)
    p.add_argument("--tile", type=int, choices=[128, 256, 512, 1024], default=512)
    p.add_argument("--micro-tokens", type=int, choices=[2048, 4096, 8192, 16384], default=8192)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--windows", type=int)
    p.add_argument("--parity", type=Path)
    for key in ("data", "val", "out", "weights", "previous", "tokenizer"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--reset", choices=("none", "ska", "mamba", "both", "last2"), default="none")
    p.add_argument("--lengths", nargs="+", type=int, default=[2048, 4096, 8192, 16384])
    p.add_argument("--pairs", type=int)
    p.add_argument("--records", type=int, default=8)
    p.add_argument("--cue", action="store_true")
    p.add_argument("--seed", type=int, default=71)
    a = p.parse_args(argv)
    required = {
        "train": ["data", "out", "arm", "until"],
        "preflight": ["data"],
        "validate": ["val"],
        "evaluate": ["out", "data", "tokenizer"],
    }
    for name in required[a.task]:
        if getattr(a, name) is None:
            p.error(f"{a.task} needs --{name}")
    if (a.weights and a.task == "train") or (a.previous and a.task != "train") or a.batch < 1:
        p.error("check batch and continuation arguments")
    return a


def main(argv=None):
    a = arguments(argv)
    if jax.default_backend() != "tpu":
        raise RuntimeError("TPU unavailable. No automatic CPU training fallback.")
    devices = jax.local_devices()
    if a.devices is not None:
        if not 1 <= a.devices <= len(devices):
            raise ValueError("requested local TPU device count is unavailable")
        devices = devices[: a.devices]
    mesh = engine.device_mesh(devices)
    print(
        json.dumps(
            dict(
                backend=jax.default_backend(),
                devices=mesh.size,
                jax=jax.__version__,
                type=devices[0].device_kind,
                task=a.task,
            )
        ),
        flush=True,
    )
    {"train": train, "evaluate": evaluate, "validate": validate, "preflight": preflight}[a.task](
        a, mesh
    )


if __name__ == "__main__":
    main()
