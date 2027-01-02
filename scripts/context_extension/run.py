"""One bounded, resumable, matched 1.5B study. A plan is the default action."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from compare import read, report
from cuda_shards import stamp
from eval_shards import dispatch
from eval_budget import estimate
from validate import TOTAL
from horizon import horizons
from identities import REFERENCE, VAL, WEIGHTS
from plan import BATCH, Corpus, STAGES, TOKENIZER, load_tokenizer, counts, digest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
KINDS = tuple(REFERENCE)
ARMS = ("reset", "direct", "ladder")
DEFAULTS = dict(
    backend="cuda", devices=8, until=64, max_length=32768, dev_pairs=64, test_pairs=256, lr=2e-5
)


def settings(user):
    c = {**DEFAULTS, **user}
    tpu = c["backend"] == "tpu"
    if c["backend"] not in ("cuda", "tpu"):
        raise ValueError("backend must be cuda or tpu")
    required = {"out", "data", "val", "tokenizer", "bases"}
    if not tpu:
        required.add("mamba_repo")
    unknown = (
        set(c)
        - required
        - DEFAULTS.keys()
        - {"parallel_evals", "readout", "avg7", "source", "mamba_repo", "original_bases"}
    )
    if not tpu:
        unknown -= {"cuda_eval_mode", "eval_batch_tokens", "ska_eval_fast"}
        # Older configs retain their previous scalar behavior until opted in.
        budget = c.setdefault("eval_batch_tokens", 0)
        if type(budget) is not int or budget < 0 or budget > 524288:
            raise ValueError("eval_batch_tokens must be between 0 and 524288")
        if type(c.setdefault("ska_eval_fast", False)) is not bool:
            raise ValueError("ska_eval_fast must be a boolean")
        if c.get("cuda_eval_mode") == "jobs" and (budget or c["ska_eval_fast"]):
            raise ValueError("batching and optimized SKA require sharded CUDA")

        if c.setdefault("cuda_eval_mode", "sharded") not in ("sharded", "jobs"):
            raise ValueError("expected cuda_eval_mode sharded or jobs")
    if tpu:
        unknown.discard("tpu_eval_mode")
        if c.setdefault("tpu_eval_mode", "sharded") not in ("sharded", "jobs"):
            raise ValueError("expected tpu_eval_mode sharded or jobs")
        options = {
            "block": (128, 64, 256),
            "tile": (512, 128, 256, 1024),
            "micro_tokens": (8192, 2048, 4096, 16384),
        }
        unknown -= options.keys()
        for key, choices in options.items():
            if c.setdefault(key, choices[0]) not in choices:
                raise ValueError(f"unexpected {key} for TPU")
    if unknown or required - c.keys():
        raise ValueError(f"missing {required - c.keys()}, unknown {unknown}")
    if set(c["bases"]) != set(KINDS):
        raise ValueError("supply all three base checkpoint directories")
    for k in ("devices", "until", "max_length", "dev_pairs", "test_pairs"):
        if type(c[k]) is not int or c[k] < 1:
            raise ValueError(f"expected a positive integer for {k}")
    c.setdefault("parallel_evals", 1 if tpu else c["devices"])
    c.setdefault("readout", 0 if tpu else 64)
    if (
        c["devices"] not in (1, 2, 4, 8)
        or type(c["parallel_evals"]) is not int
        or not 1 <= c["parallel_evals"] <= (1 if tpu else c["devices"])
        or c["readout"] not in ((0,) if tpu else (0, 64))
    ):
        raise ValueError("check device, parallel_evals and readout settings")
    n = c["max_length"]
    if (
        c["until"] not in (64, 128, 256, 512)
        or n < dict(STAGES)[c["until"]]
        or n & (n - 1)
        or min(c["dev_pairs"], c["test_pairs"]) < 2
        or not 0 < c["lr"] <= 0.001
    ):
        raise ValueError("check stage, context bound, pair counts and learning rate")

    def absolute(path):
        if not isinstance(path, str) or not Path(path).is_absolute():
            raise ValueError(f"expected an absolute path, got {path!r}")
        return str(Path(path).resolve())

    paths = ("out", "data", "val", "tokenizer", "mamba_repo", "source", "avg7")
    for k in paths:
        if k in c:
            c[k] = absolute(c[k])
    c["bases"] = {k: absolute(p) for k, p in c["bases"].items()}
    if "original_bases" in c:
        if not tpu or set(c["original_bases"]) != set(KINDS):
            raise ValueError("original_bases requires all three TPU source checkpoints")
        c["original_bases"] = {k: absolute(p) for k, p in c["original_bases"].items()}
    if len(set(c["bases"].values())) != 3:
        raise ValueError("distinct base directories required")
    protected = [REPO, *map(Path, c["bases"].values()), *(Path(c[k]) for k in paths[1:] if k in c)]
    protected.extend(map(Path, c.get("original_bases", {}).values()))
    out = Path(c["out"])
    if any(out.is_relative_to(x) or x.is_relative_to(out) for x in protected):
        raise ValueError("out must be separate from all inputs and the checkout")
    if any((path / "resume.pt").is_file() for path in (out, *out.parents)):
        raise ValueError("do not write into an existing training run")
    if "source" in c and Path(c["data"]).is_relative_to(REPO):
        raise ValueError("pack data outside the source checkout")
    return c


def check_settings(config):
    """A separate root keeps quick diagnostics out of the study's receipts."""
    target = Path(settings(config)["out"])
    opt = dict(config, out=str(target.with_name(target.name + ".check-only")))
    c = settings(opt)
    c.pop("avg7", None)
    c.update(_check=True, dev_pairs=2, test_pairs=0, until=0, max_length=8192)
    quick_pack = Path(c["out"]) / "check-pack"
    if "source" in c and (quick_pack.exists() or not Path(c["data"]).exists()):
        c["data"] = str(quick_pack)
    return c


def check_pack(src, out, tokenizer):
    """Use only four dev documents. No test or training files are needed."""
    encoder = None
    seen = set()
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".check-pack-") as tmp:
        dest = Path(tmp) / "pack"
        dest.mkdir()
        binary, index = dest / "dev.bin", dest / "dev.ids"
        with (src / "dev.jsonl").open() as lines, binary.open("xb") as f, index.open("x") as ids:
            for _ in range(4):
                line = lines.readline()
                if not line:
                    raise ValueError("check-only requires four dev documents")
                row = json.loads(line)
                doc = row["doc_id"]
                if "tokens" in row:
                    if row.get("tokenizer") != TOKENIZER or "text" in row:
                        raise ValueError("wrong tokenizer or ambiguous document")
                    tokens = np.asarray(row["tokens"])
                else:
                    if encoder is None:
                        encoder = load_tokenizer(tokenizer)
                    tokens = np.asarray(encoder.encode(row["text"], add_special_tokens=False).ids)
                if not isinstance(doc, str) or not doc.strip() or doc in seen:
                    raise ValueError("need four unique dev document IDs")
                if (
                    tokens.ndim != 1
                    or len(tokens) < 8193
                    or tokens.dtype.kind not in "iu"
                    or tokens.min() < 0
                    or tokens.max() >= 128000
                ):
                    raise ValueError(
                        "check-only needs at least 8193 ordinary tokens per dev document"
                    )
                seen.add(doc)
                tokens[:8193].astype("<u4").tofile(f)
                print(json.dumps([doc, 0]), file=ids)
        write(
            dest / "manifest.json",
            dict(
                version=1,
                steps=0,
                span=8192,
                pairs=2,
                tokenizer=TOKENIZER,
                tokenizer_sha256=digest(tokenizer / "tokenizer.json"),
                files={
                    "dev": dict(rows=4, length=8192, sha256=digest(binary), index=digest(index))
                },
            ),
        )
        dest.rename(out)


def lengths(c, stop):
    ceiling = min(c["max_length"], 4 * dict(STAGES)[stop])
    return [1 << i for i in range(11, ceiling.bit_length())]


def plan(c):
    if c.get("_check"):
        return dict(
            check_only=True,
            parallel_evals=c["parallel_evals"],
            backend=c["backend"],
            devices=c["devices"],
            models=list(KINDS),
            maximum_train_tokens=0,
            dev_lengths=[2048, 8192],
            dev_pairs=2,
            validation_windows_per_model=8,
            avg7="disabled",
            test=False,
            out=c["out"],
        )
    stops = [s for s, _ in STAGES if s <= c["until"]]
    updates = 9 * 64 + 6 * (c["until"] - 64)

    # Count logical model inputs, excluding device padding, preflights and
    # external downstream evaluations. These can far exceed the train budget.
    def probes(end, pairs, reset=False):
        lens = lengths(c, end)
        tokens = 4 * sum(lens[1:]) + sum(lens[:-1]) if reset else 4 * sum(lens) + 1024
        return 2 * pairs * tokens

    dev = lambda end: probes(end, c["dev_pairs"])
    last = stops[-1]
    eval_tokens = (
        3 * dev(64)
        + 9 * probes(16, min(c["dev_pairs"], 8))
        + 9 * dev(64)
        + 6 * sum(dev(s) for s in stops[2:])
        + (12 + int(last > 64)) * dev(last)
        + 8 * probes(last, c["dev_pairs"], True)
        + 9 * probes(last, c["test_pairs"])
    )
    extra = {}
    if c["backend"] == "cuda":
        extra["cuda_eval_mode"] = c["cuda_eval_mode"]
        if c["cuda_eval_mode"] == "sharded":
            budget = estimate(c)
            if budget["uncached_probe_input_tokens"] != eval_tokens:
                raise ValueError("inconsistent CUDA budget")
            extra["cuda_projection"] = budget
            extra["eval_batch_tokens"] = c["eval_batch_tokens"]
            extra["ska_eval_fast"] = c["ska_eval_fast"]
            if c["devices"] == c["parallel_evals"] == 8:
                from h200_target import estimate as deadline

                target = deadline(c)
                extra["target_12h"] = {
                    key: target[key]
                    for key in (
                        "required_eval_tps_per_gpu",
                        "evaluation_budget_hours",
                        "training_scenarios",
                        "assumptions",
                    )
                }
            eval_tokens = budget["probe_input_tokens"]
    else:
        extra["tpu_eval_mode"] = c["tpu_eval_mode"]
        if c["tpu_eval_mode"] == "sharded":
            from tpu_budget import estimate as tpu_estimate

            budget = tpu_estimate(c)
            if budget["uncached_probe_input_tokens"] != eval_tokens:
                raise ValueError("inconsistent TPU budget")
            extra["tpu_projection"] = budget
            eval_tokens = budget["probe_input_tokens"]
    archives = 18 + 6 * (len(stops) - 2)
    return dict(
        **extra,
        parallel_evals=c["parallel_evals"],
        backend=c["backend"],
        devices=c["devices"],
        pilot=list(ARMS),
        models=list(KINDS),
        maximum_train_tokens=updates * BATCH,
        checkpoint_count=archives,
        approximate_checkpoint_GB=18 * archives,
        validation_tokens=(12 + 6 * (len(stops) - 2)) * 9276 * 2048,
        probe_input_tokens=eval_tokens,
        train_rows=counts(c["until"]),
        dev_lengths={s: lengths(c, s) for s in stops},
        test_at_most=lengths(c, c["until"]),
        avg7="configured" if "avg7" in c else "unmeasured",
        pack_if_missing="source" in c,
        out=c["out"],
    )


def write(path, value):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def pin(path, value):
    expected = json.loads(json.dumps(value, allow_nan=False))
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError(f"{path} does not match this experiment. Use a fresh output root")
    else:
        write(path, expected)


@contextmanager
def exclusive(out):
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "run.json").exists() and any(p.name != ".lock" for p in out.iterdir()):
        raise ValueError("refusing an unrelated nonempty output directory")
    with (out / ".lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield f.fileno()


def prepare(c, out):
    data = Path(c["data"])
    if digest(Path(c["val"]) / "train.bin") != VAL:
        raise ValueError("the archived validation shard did not match its digest")
    if not data.exists() and "source" in c and c.get("_check"):
        check_pack(Path(c["source"]), data, Path(c["tokenizer"]))
    if not data.exists() and "source" in c:
        data.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=data.parent, prefix=".packing-") as d:
            tmp = Path(d) / "corpus"
            subprocess.run(
                [
                    sys.executable,
                    str(HERE / "plan.py"),
                    "--steps",
                    str(c["until"]),
                    "--span",
                    str(c["max_length"]),
                    "--pairs",
                    str(max(c["dev_pairs"], c["test_pairs"])),
                    "--src",
                    c["source"],
                    "--tokenizer",
                    c["tokenizer"],
                    "--out",
                    str(tmp),
                ],
                check=True,
            )
            tmp.rename(data)
    corpus = Corpus(data)
    tokenizer_hash = digest(Path(c["tokenizer"]) / "tokenizer.json")
    if corpus.meta.get("tokenizer_sha256", tokenizer_hash) != tokenizer_hash:
        raise ValueError("packed tokenizer and evaluation tokenizer differ")
    if (
        corpus.meta["steps"] < c["until"]
        or corpus.meta["span"] < c["max_length"]
        or corpus.meta["pairs"] < max(c["dev_pairs"], c["test_pairs"])
    ):
        raise ValueError("data pack is smaller than the configured run")
    for n, num in counts(c["until"]).items():
        rows = corpus.rows(f"train-{n}")
        if len(rows) < num or rows.shape[1] != n + 1:
            raise ValueError("incorrect training shard")
    # Verify only files and digests. Never score test rows during development.
    for split in ("dev",) if c.get("_check") else ("dev", "test"):
        if corpus.rows(split).shape != (2 * corpus.meta["pairs"], corpus.meta["span"] + 1):
            raise ValueError("invalid evaluation pack")
    inputs = [Path(c["val"]) / "train.bin", Path(c["tokenizer"]) / "tokenizer.json"]
    if "avg7" in c:
        inputs.append(Path(c["avg7"]))
    if c["backend"] == "cuda":
        inputs.append(Path(c["mamba_repo"]) / "mamba_ssm/models/mixer_seq_simple.py")
        for kind, base in c["bases"].items():
            names = (
                ("meta.pt", "model.pt") if kind == "ska" else ("config.json", "pytorch_model.bin")
            )
            inputs.extend(Path(base) / name for name in names)
    else:
        for k, base in c["bases"].items():
            target = Path(base)
            if not target.exists() and "original_bases" in c:
                if target.is_relative_to(REPO):
                    raise ValueError("export weights outside the checkout")
                target.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=target.parent, prefix=".export-") as d:
                    tmp = Path(d) / "converted"
                    env = dict(
                        os.environ,
                        PYTHONPATH=os.pathsep.join(
                            [str(REPO), str(HERE), os.environ.get("PYTHONPATH", "")]
                        ),
                    )
                    subprocess.run(
                        [
                            sys.executable,
                            str(HERE / "tpu/export.py"),
                            "--kind",
                            k,
                            "--base",
                            c["original_bases"][k],
                            "--out",
                            str(tmp),
                        ],
                        env=env,
                        check=True,
                    )
                    tmp.rename(target)
            manifest = target / "manifest.json"
            meta = json.loads(manifest.read_text())
            if (meta.get("kind"), meta.get("base_sha256"), meta.get("step")) != (k, WEIGHTS[k], 0):
                raise ValueError(f"mismatched converted checkpoint at {target}")
            inputs.append(manifest)
    files = {str(p): digest(p) for p in inputs}
    if c["backend"] == "cuda":
        for k, base in c["bases"].items():
            file = Path(base) / ("model.pt" if k == "ska" else "pytorch_model.bin")
            if files[str(file)] != WEIGHTS[k]:
                raise ValueError(f"{k} base differs from the archived checkpoint")
    pin(out / "inputs.json", dict(data=corpus.signature, files=files))
    return corpus.signature


def select_schedule(results, healthy):
    """One shared decision. Pair-resample the mean over architectures per document."""
    gains = []
    for k in KINDS:
        a, b = (results[k, arm] for arm in ("ladder", "direct"))
        report([a, b], draws=10)  # validate matched layouts
        gains.append([r["half_gain"] for r in read(a)[1] if r["length"] == 8192])
        gains.append([-r["half_gain"] for r in read(b)[1] if r["length"] == 8192])
    samples = np.sum(gains, axis=0).reshape(-1, 2).mean(1) / len(KINDS)
    rng = np.random.default_rng(987)
    delta = samples[rng.integers(len(samples), size=(5000, len(samples)))].mean(1)
    lo, hi = np.quantile(delta, [0.025, 0.975])
    chosen = None
    if healthy["reset"]:
        if healthy["ladder"] and (not healthy["direct"] or lo > 0):
            chosen = "ladder"
        elif healthy["direct"]:
            chosen = "direct"
    return dict(
        schedule=chosen,
        healthy=healthy,
        ladder_minus_direct_8k=[float(samples.mean()), float(lo), float(hi)],
    )


def has_gain(row):
    loss, acc = row["half_gain"], row["acc8"]
    return bool((loss[1] > 0 or acc[1] > 0) and loss[0] >= -0.005 and acc[0] >= -0.02)


def artifact_digest(path):
    # TPU manifests transitively pin the arrays. Check tensor checksums on
    # resume too, even if the stage will be reused without another model load.
    if not path.is_dir():
        return digest(path)
    manifest = path / "manifest.json"
    data = json.loads(manifest.read_text())
    for group in data["tensors"].values():
        for t in group.values():
            tensor = path / t["file"]
            if tensor.resolve().parent != path.resolve() or digest(tensor) != t["sha256"]:
                raise ValueError(f"changed TPU tensor {tensor}")
    return digest(manifest)


def run_process(cmd, log, env, lease):
    # Keep the lease alive in the child if the driver alone is interrupted.
    with log.open("xb") as f:
        subprocess.run(
            list(map(str, cmd)),
            env=env,
            cwd=REPO,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
            pass_fds=(lease,),
        )


def metric(log, key):
    for line in reversed(log.read_text(errors="replace").splitlines()):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict) and key in row:
            val = float(row[key])
            if math.isfinite(val) and (
                (key == "ppl" and val > 0) or (key == "avg7" and 0 <= val <= 100)
            ):
                return val
    raise ValueError(f"missing or invalid {key} in {log}")


class Study:
    def __init__(self, c, lease, signature):
        self.c, self.lease, self.signature = c, lease, signature
        self.out = Path(c["out"])
        self.tpu = c["backend"] == "tpu"
        self.weights = {}
        self.baselines = {}
        self.history = []
        self.mask = None
        if not self.tpu:
            visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            self.mask = (
                [x.strip() for x in visible.split(",")]
                if visible is not None
                else [str(i) for i in range(c["devices"])]
            )
            if len(self.mask) < c["devices"] or not all(self.mask):
                raise ValueError("fewer visible GPUs than requested")
            if len(set(self.mask)) != len(self.mask):
                raise ValueError("duplicate visible GPU identifiers")

    def environment(self, k, slot):
        env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
        paths = [str(REPO), str(HERE)]
        if self.tpu:
            if "JAX_COMPILATION_CACHE_DIR" not in env:
                cache = self.out / ".jax-cache"
                cache.mkdir(mode=0o700, exist_ok=True)
                if (
                    cache.is_symlink()
                    or cache.stat().st_mode & 0o077
                    or cache.stat().st_uid != os.getuid()
                ):
                    raise ValueError(f"require a private JAX compilation cache at {cache}")
                env["JAX_COMPILATION_CACHE_DIR"] = str(cache)
        else:
            if k != "ska":
                paths.insert(0, self.c["mamba_repo"])
            env["CUDA_VISIBLE_DEVICES"] = (
                ",".join(self.mask[: self.c["devices"]]) if slot is None else self.mask[slot]
            )
        if env.get("PYTHONPATH"):
            paths.append(env["PYTHONPATH"])
        env["PYTHONPATH"] = os.pathsep.join(paths)
        return env

    def fingerprint(self, task, path):
        return artifact_digest(path)

    def call(self, task, k, name, flags, slot=0, until=None):
        root = self.out / name / task
        root.mkdir(exist_ok=True, parents=True)
        cmd = [sys.executable]
        if task == "avg7":
            cmd = [self.c["avg7"], "--backend", self.c["backend"]]
        elif self.tpu:
            cmd.extend(
                [
                    HERE / "tpu/runner.py",
                    task,
                    "--devices",
                    self.c["devices"],
                    "--block",
                    self.c["block"],
                    "--tile",
                    self.c["tile"],
                    "--micro-tokens",
                    self.c["micro_tokens"],
                ]
            )
        else:
            if task == "train" and self.c["devices"] > 1:
                cmd.extend(
                    [
                        "-m",
                        "torch.distributed.run",
                        "--standalone",
                        "--nproc-per-node",
                        self.c["devices"],
                    ]
                )
            cmd.append(HERE / f"{task}.py")
        cmd.extend(
            [
                "--kind",
                k,
                "--base",
                self.c["bases"][k],
                "--readout",
                self.c["readout"] if k == "ska" else 0,
                *flags,
            ]
        )
        cmd = list(map(str, cmd))
        done = root / "done.json"
        parity = task == "preflight" and self.c.get("_check", False)
        artifact = task in ("train", "evaluate") or parity
        if done.is_file():
            receipt = json.loads(done.read_text())
            if receipt["command"] != cmd:
                raise ValueError(f"changed invocation for {root}")
            x = receipt["result"]
            if artifact:
                x = Path(x)
                if not x.exists() or self.fingerprint(task, x) != receipt["digest"]:
                    raise ValueError(f"missing or changed artifact at {x}")
            return x
        attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=root))
        log = attempt / "log.txt"
        extra = []
        result = None
        if parity:
            extra = ["--parity", attempt / "parity.npz"]
            result = self.out / f"{k}.npz"
        if task == "train":
            dest = attempt / "weights"
            result = dest / f"step-{until:04}.pt"
            extra = ["--out", dest]
        if task == "evaluate":
            result = attempt / "scores.jsonl"
            extra = ["--out", result]
        print(f"{name} {task} -> {log}", flush=True)
        started = time.monotonic()
        run_process(cmd + extra, log, self.environment(k, slot), self.lease)
        if parity:
            (attempt / "parity.npz").replace(result)
        if task == "train" and not result.exists():
            raise ValueError(f"checkpoint missing in {attempt}")
        if task == "evaluate":
            header, _ = read(result)
            if header["meta"]["signature"] != self.signature:
                raise ValueError("wrong evaluation data")
        if task in ("validate", "avg7"):
            result = metric(log, "ppl" if task == "validate" else "avg7")
        write(
            done,
            dict(
                command=cmd,
                result=str(result) if isinstance(result, Path) else result,
                seconds=time.monotonic() - started,
                log=str(log),
                digest=self.fingerprint(task, result) if artifact else None,
            ),
        )
        return result

    def parallel(self, jobs, fn):
        # Each slot owns a single visible GPU for the life of the worker.
        threads = min(len(jobs), self.c["parallel_evals"])

        def lane(i):
            return [(job, fn(i, *job)) for job in jobs[i::threads]]

        with ThreadPoolExecutor(threads) as pool:
            return dict(pair for pairs in pool.map(lane, range(threads)) for pair in pairs)

    def score(self, k, arm, step, slot, split="dev", control="plain"):
        period = "base" if arm == "base" else f"{arm}-{step}"
        prefix = f"{split}/{step}/{k}-{period}/{control}"
        flags = [] if arm == "base" else ["--weights", self.weights[k, arm, step]]
        lens = [2048, 8192] if self.c.get("_check") else lengths(self.c, step)
        pairs = self.c[f"{split}_pairs"]
        if step == 16:
            pairs = min(8, pairs)
        if control in ("both", "mamba", "ska", "last2"):
            lens = lens[1:]
            flags.extend(["--reset", control])
        if control == "cue":
            flags.append("--cue")
        if control == "load":
            flags.extend(["--records", 32])
        path = self.call(
            "evaluate",
            k,
            prefix,
            [
                *flags,
                "--tokenizer",
                self.c["tokenizer"],
                "--data",
                self.c["data"],
                "--pairs",
                pairs,
                "--split",
                split,
                "--lengths",
                *lens,
            ],
            slot,
        )
        hd, _ = read(path)
        meta = hd["meta"]
        expected = dict(
            kind=k,
            split=split,
            step=0 if arm == "base" else step,
            arm=arm,
            reset=control if control in ("both", "ska", "last2", "mamba") else "none",
            cue=control == "cue",
            records=32 if control == "load" else 8,
        )
        if (
            hd["lengths"] != lens
            or hd["pairs"] != pairs
            or any(meta.get(key) != value for key, value in expected.items())
        ):
            raise ValueError(f"wrong evaluation layout for {path}")
        return path

    def health_many(self, jobs):
        return self.parallel(jobs, self.health)

    def health(self, slot, k, arm, step):
        name = f"{k}/{arm}-{step}"
        flags = [] if arm == "base" else ["--weights", self.weights[k, arm, step]]
        if arm == "base":
            self.call("preflight", k, name, ["--data", self.c["data"]], slot)
        ppl = self.call("validate", k, name, [*flags, "--val", self.c["val"]], slot)
        return self.health_stats(slot, k, arm, step, ppl)

    def health_stats(self, slot, k, arm, step, ppl):
        stats = dict(ppl=ppl)
        if "avg7" in self.c:
            name = f"{k}/{arm}-{step}"
            flags = [] if arm == "base" else ["--weights", self.weights[k, arm, step]]
            stats["avg7"] = self.call(
                "avg7", k, name, [*flags, "--tokenizer", self.c["tokenizer"]], slot
            )
        if arm == "base":
            stats["healthy"] = abs(ppl / REFERENCE[k] - 1) <= 0.01
        else:
            base = self.baselines[k]
            stats["healthy"] = ppl <= base["ppl"] * 1.01 and (
                "avg7" not in stats or stats["avg7"] >= base["avg7"] - 1
            )
        return stats

    def train(self, step, previous, arms):
        # All devices participate. Never overlap with an evaluation lane.
        for arm in arms:
            for k in KINDS:
                flags = [
                    "--data",
                    self.c["data"],
                    "--arm",
                    arm,
                    "--until",
                    step,
                    "--lr",
                    self.c["lr"],
                    "--save-every",
                    step,
                ]
                if previous:
                    flags.extend(["--previous", self.weights[k, arm, previous]])
                ckpt = self.call("train", k, f"{k}/{arm}-{step}", flags, slot=None, until=step)
                self.weights[k, arm, step] = ckpt

    def dev(self, step, arms):
        jobs = [(k, arm) for arm in arms for k in KINDS]
        return self.parallel(jobs, lambda slot, k, arm: self.score(k, arm, step, slot))

    def diagnostic_scores(self, step, jobs):
        return self.parallel(
            jobs, lambda slot, k, arm, mode: self.score(k, arm, step, slot, control=mode)
        )

    def intact(self, arm, step):
        return self.score("ska", arm, step, 0)

    def diagnostics(self, step, selected):
        jobs = [
            (k, arm, mode) for k in KINDS for arm in ("base", selected) for mode in ("cue", "load")
        ]
        jobs.extend(
            ("ska", arm, mode)
            for arm in ("base", selected)
            for mode in ("ska", "mamba", "last2", "both")
        )
        # A common intact run is reused via receipts. Trim its 2K rows only
        # for the memory reset contrasts, which require a nonempty prefix.
        paths = self.diagnostic_scores(step, jobs)
        controls = {}
        for mode in ("cue", "load"):
            controls[mode] = {
                k: report([paths[k, selected, mode], paths[k, "base", mode]]) for k in KINDS
            }
        for arm in ("base", selected):
            plain = self.intact(arm, step)
            hdr, rows = read(plain)
            hdr["lengths"] = hdr["lengths"][1:]
            trim = self.out / f"{arm}-intact-above-2k.jsonl"
            with trim.open("w") as f:
                for r in (hdr, *(r for r in rows if r["length"] > 2048), dict(complete=True)):
                    print(json.dumps(r, allow_nan=False), file=f)
            controls[arm + "_intact_minus_reset"] = {
                mode: report([trim, paths["ska", arm, mode]])
                for mode in ("ska", "mamba", "last2", "both")
            }
        write(self.out / "controls.json", controls)

    def test_scores(self, step, jobs):
        return self.parallel(jobs, lambda slot, k, arm: self.score(k, arm, step, slot, "test"))

    def test(self, step, selected):
        # Lock model and endpoint before reading the first test score.
        pin(
            self.out / "endpoint.json",
            dict(
                step=step,
                schedule=selected,
                primary_comparator="mimo",
                primary_length=dict(STAGES)[step],
                primary_metric="half_gain",
                test_pairs=self.c["test_pairs"],
            ),
        )
        jobs = [(k, arm) for k in KINDS for arm in ("base", "reset", selected)]
        p = self.test_scores(step, jobs)
        return dict(
            horizon={k: horizons(p[k, "base"], p[k, selected]) for k in KINDS},
            reset_horizon={k: horizons(p[k, "base"], p[k, "reset"]) for k in KINDS},
            natural_and_retrieval={f"{k}-{a}": report([path]) for (k, a), path in p.items()},
            selected_minus_reset={k: report([p[k, selected], p[k, "reset"]]) for k in KINDS},
            interaction_vs={
                k: report([p["ska", selected], p["ska", "reset"], p[k, selected], p[k, "reset"]])
                for k in ("mimo", "siso")
            },
        )

    def check_stats(self):
        def worker(slot, k):
            self.call("preflight", k, k, ["--data", self.c["data"]], slot)
            ppl = self.call("validate", k, k, ["--val", self.c["val"], "--windows", 8], slot)
            path = self.score(k, "base", 0, slot)
            return dict(smoke_ppl=ppl, probes=report([path], draws=10))

        return self.parallel([(k,) for k in KINDS], worker)

    def check(self):
        stats = self.check_stats()
        result = dict(
            check_only=True,
            stage=0,
            schedule=None,
            stop_reason="check only",
            training_tokens=0,
            validation_windows=8,
            dev_pairs=2,
            models={k: stats[k,] for k in KINDS},
        )
        write(self.out / "summary.json", result)
        return result

    def run(self):
        base = self.health_many([(k, "base", 0) for k in KINDS])
        self.baselines = {k: base[k, "base", 0] for k in KINDS}
        write(self.out / "baselines.json", self.baselines)
        if not all(m["healthy"] for m in self.baselines.values()):
            raise ValueError("base PPL differs by over 1% from archive, training withheld")
        self.dev(64, ["base"])
        self.train(16, 0, ARMS)
        probes = self.dev(16, ARMS)
        write(self.out / "step-16.json", {f"{k}-{a}": report([p]) for (k, a), p in probes.items()})
        previous, winner, endpoint = 16, None, None
        reason = "configured cap"
        for step, n in STAGES[1:]:
            if step > self.c["until"]:
                break
            arms = ARMS if step == 64 else ("reset", winner)
            self.train(step, previous, arms)
            health = self.health_many([(k, a, step) for a in arms for k in KINDS])
            healthy = {a: all(health[k, a, step]["healthy"] for k in KINDS) for a in arms}
            block = dict(step=step, health={f"{k}-{a}": r for (k, a, _), r in health.items()})
            self.history.append(block)
            if not healthy["reset"] or not any(healthy[a] for a in arms if a != "reset"):
                reason = "short-context regression"
                write(self.out / f"step-{step}.json", block)
                break
            dev = self.dev(step, arms)
            if step == 64:
                choice = select_schedule(dev, healthy)
                block["selection"] = choice
                winner = choice["schedule"]
            side = {k: report([dev[k, winner], dev[k, "reset"]]) for k in KINDS}
            block["selected_minus_reset"] = side
            block["gain_detected"] = any(has_gain(x["by_length"][n]) for x in side.values())
            write(self.out / f"step-{step}.json", block)
            endpoint = previous = step
            if not block["gain_detected"]:
                reason = "no clear development gain over reset"
                break
        result = dict(
            stage=endpoint,
            schedule=winner,
            stop_reason=reason,
            baselines=self.baselines,
            history=self.history,
            avg7="measured" if "avg7" in self.c else "unmeasured",
            provisional="avg7" not in self.c,
            maximum_training_tokens=plan(self.c)["maximum_train_tokens"],
        )
        if endpoint is not None:
            self.diagnostics(endpoint, winner)
            result["test"] = self.test(endpoint, winner)
        else:
            result["status"] = "no eligible schedule, test withheld"
        write(self.out / "summary.json", result)
        return result


class ShardedStudy(Study):
    """Partition the work inside each evaluation barrier without moving the barrier."""

    def __init__(self, c, lease, signature):
        super().__init__(c, lease, signature)
        self.weight_stamps = {}
        self.weight_hashes = {}
        self.plain = {}

    def fingerprint(self, task, path):
        if task != "train":
            return super().fingerprint(task, path)
        if self.tpu:
            sha = artifact_digest(path)
            self.weight_hashes[str(path)] = sha
            return sha
        before = stamp(path)
        sha = artifact_digest(path)
        if stamp(path) != before:
            raise ValueError(f"training checkpoint changed while hashing {path}")
        self.weight_stamps[str(path)] = before
        self.weight_hashes[str(path)] = sha
        return sha

    def checkpoint(self, k, arm, step):
        path = None if arm == "base" else str(self.weights[k, arm, step])
        return dict(
            kind=k,
            data=self.c["data"],
            base=self.c["bases"][k],
            readout=self.c["readout"] if k == "ska" else 0,
            signature=self.signature,
            lr=self.c["lr"],
            step=0 if arm == "base" else step,
            arm=arm,
            weights=path,
            weight_hash=self.weight_hashes[path] if path else None,
        )

    def validation_job(self, k, arm, step):
        check = self.c.get("_check")
        name = k if check else f"{k}/{arm}-{step}"
        return dict(
            **self.checkpoint(k, arm, step),
            task="validate",
            root=str(self.out / name / "validate"),
            windows=8 if check else TOTAL,
            batch=2 if self.tpu else 1,
            val=self.c["val"],
        )

    def probe_job(self, k, arm, step, control="plain", *, split="dev", reuse=None):
        period = "base" if arm == "base" else f"{arm}-{step}"
        root = self.out / f"{split}/{step}/{k}-{period}/{control}/evaluate"
        lens = [2048, 8192] if self.c.get("_check") else lengths(self.c, step)
        pairs = self.c[f"{split}_pairs"]
        reset = control if control in ("ska", "both", "last2", "mamba") else "none"
        sha = None
        if reuse is not None:
            if split != "dev":
                raise ValueError("reuse is restricted to development")
            sha = json.loads((reuse.parent / "done.json").read_text())["digest"]
            if digest(reuse) != sha:
                raise ValueError(f"changed reference scores at {reuse}")
        return dict(
            **self.checkpoint(k, arm, step),
            task="evaluate",
            root=str(root),
            tokenizer=self.c["tokenizer"],
            seed=71,
            split=split,
            lengths=lens[1:] if reset != "none" else lens,
            pairs=min(8, pairs) if step == 16 else pairs,
            reset=reset,
            cue=control == "cue",
            records=32 if control == "load" else 8,
            reuse=str(reuse) if reuse else None,
            reuse_hash=sha,
        )

    def preflights(self, jobs):
        def run_one(slot, k, arm, step):
            name = k if self.c.get("_check") else f"{k}/{arm}-{step}"
            self.call("preflight", k, name, ["--data", self.c["data"]], slot)

        bases = [job for job in jobs if job[1] == "base"]
        if bases:
            self.parallel(bases, run_one)

    def health_many(self, jobs):
        self.preflights(jobs)
        ppls = dispatch(self, {j: self.validation_job(*j) for j in jobs}, run_process)
        return self.parallel(jobs, lambda slot, *j: self.health_stats(slot, *j, ppls[j]))

    def check_stats(self):
        self.preflights([(k, "base", 0) for k in KINDS])
        jobs = {}
        for k in KINDS:
            jobs[k, "ppl"] = self.validation_job(k, "base", 0)
            jobs[k, "probe"] = self.probe_job(k, "base", 0)
        res = dispatch(self, jobs, run_process)
        return {
            (k,): dict(smoke_ppl=res[k, "ppl"], probes=report([res[k, "probe"]], draws=10))
            for k in KINDS
        }

    def dev(self, step, arms):
        jobs = {(k, a): self.probe_job(k, a, step) for a in arms for k in KINDS}
        scores = dispatch(self, jobs, run_process)
        self.plain.update({(k, a, step): p for (k, a), p in scores.items()})
        return scores

    def intact(self, arm, step):
        return self.plain["ska", arm, step]

    def diagnostic_scores(self, step, jobs):
        extend = lengths(self.c, step) != lengths(self.c, 64)
        base = self.intact("base", 64)
        if extend:
            extra = self.probe_job("ska", "base", step, reuse=base)
            base = dispatch(self, {"intact": extra}, run_process)["intact"]
        self.plain["ska", "base", step] = base

        # For a longer grid the frozen Mamba-3 models have no intact rows
        # above the pilot cap. Calculate those natural scores once in cue.
        first = {}
        delayed = []
        for k, arm, mode in jobs:
            key = (k, arm, mode)
            if extend and arm == "base" and k != "ska" and mode == "load":
                delayed.append(key)
                continue
            ref_step = 64 if arm == "base" and k != "ska" else step
            first[key] = self.probe_job(k, arm, step, mode, reuse=self.plain[k, arm, ref_step])
        paths = dispatch(self, first, run_process)
        if delayed:
            last = {
                (k, a, m): self.probe_job(k, a, step, m, reuse=paths[k, a, "cue"])
                for k, a, m in delayed
            }
            paths.update(dispatch(self, last, run_process))
        return paths

    def test_scores(self, step, jobs):
        return dispatch(
            self, {(k, a): self.probe_job(k, a, step, split="test") for k, a in jobs}, run_process
        )


class CudaStudy(ShardedStudy):
    """One process per CUDA device and architecture."""

    def checkpoint(self, k, arm, step):
        job = super().checkpoint(k, arm, step)
        job.update(
            eval_batch_tokens=self.c["eval_batch_tokens"],
            ska_eval_fast=k == "ska" and self.c["ska_eval_fast"],
        )
        return job

    def update_pace(self):
        if (
            self.c.get("_check")
            or self.c.get("_bench")
            or self.c["devices"] != 8
            or self.c["parallel_evals"] != 8
        ):
            return
        if not hasattr(self, "launch_time"):
            return
        # Timing has no role in eligibility, schedule selection or stopping.
        from h200_pace import report as pace

        try:
            record = self.out / "h200-pace.json"
            if self.resumed and record.is_file() and (self.out / "summary.json").is_file():
                # A no-op invocation cannot improve a verified end-to-end clock.
                previous = json.loads(record.read_text())
                if "full_study_wall_hours" in previous:
                    return
            observed = pace(self.out)
            wall = time.monotonic() - self.launch_time
            outside = max(
                0,
                wall - observed.get("training_seconds", 0) - observed.get("evaluation_seconds", 0),
            )
            if not self.resumed:
                observed = pace(self.out, extra_hours=outside / 3600)
            else:
                observed["warnings"].append(
                    "Resumed run. Previous downtime and incomplete attempts cannot be reconstructed."
                )
                observed["under_target"] = None
            observed.update(current_invocation_seconds=wall, resumed=self.resumed)
            final = self.out / "summary.json"
            if final.is_file() and not self.resumed:
                result = json.loads(final.read_text())
                full = (
                    result.get("stage") == 512
                    and self.c["max_length"] >= 262144
                    and "test" in result
                )
                standard = (self.c["test_pairs"], self.c["dev_pairs"]) == (256, 64)
                if full and standard and observed.get("projected_hours") is not None:
                    observed["full_study_wall_hours"] = wall / 3600
                    observed["completed_full_study_under_12h"] = wall < 12 * 3600
            write(record, observed)
            if observed.get("projected_hours") is not None:
                print(
                    f"Through-cap pace {observed['projected_hours']:.2f} h. "
                    f"See {self.out / 'h200-pace.json'} for coverage and exclusions.",
                    flush=True,
                )
        except (OSError, TypeError, KeyError, ArithmeticError, ValueError) as exc:
            print(f"Pace unavailable: {exc}", flush=True)


class TpuStudy(ShardedStudy):
    """One JAX process owns the complete local mesh at each evaluation barrier."""

    def checkpoint(self, k, arm, step):
        job = super().checkpoint(k, arm, step)
        for key in ("backend", "devices", "block", "tile", "micro_tokens"):
            job[key] = self.c[key]
        if not job["weights"]:
            job["weight_hash"] = digest(Path(job["base"]) / "manifest.json")
        return job


def execute(config, check_only=False):
    launch_time = time.monotonic()
    c = check_settings(config) if check_only else settings(config)
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or "LOCAL_RANK" in os.environ:
        raise RuntimeError("launch once outside torchrun, not once per device")
    out = Path(c["out"])
    with exclusive(out) as lease:
        resumed = (out / "run.json").exists()
        source = {
            str(p.relative_to(REPO)): digest(p)
            for base in (HERE, REPO / "koopman_lm", REPO / "experimentation" / "training")
            for p in base.rglob("*.py")
        }
        pin(out / "run.json", dict(config=c, source=source))
        signature = prepare(c, out)
        driver = Study
        if c.get("cuda_eval_mode") == "sharded":
            driver = CudaStudy
        if c.get("tpu_eval_mode") == "sharded":
            driver = TpuStudy
        study = driver(c, lease, signature)
        if isinstance(study, CudaStudy):
            study.launch_time = launch_time
            study.resumed = resumed
        result = study.check() if check_only else study.run()
        if isinstance(study, CudaStudy):
            study.update_pace()
        print(
            json.dumps(
                dict(
                    stage=result["stage"],
                    schedule=result["schedule"],
                    stop_reason=result["stop_reason"],
                    summary=str(out / "summary.json"),
                )
            )
        )
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Preflight plus eight validation windows and two dev pairs only",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Run the plan on allocated devices")
    mode.add_argument("--dry-run", action="store_true", help="Plan only, the default")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    print(
        json.dumps(plan(check_settings(config) if args.check_only else settings(config)), indent=2),
        flush=True,
    )
    if args.execute:
        execute(config, check_only=args.check_only)


if __name__ == "__main__":
    main()
