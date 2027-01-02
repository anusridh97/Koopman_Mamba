"""Load real packed tiny checkpoints and run the sharded worker on CPU devices."""

import json
import re
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import checkpoints as cp
import engine
import runner
import run
import plan
import eval_shards
import tpu_shards


def test_resident_and_reloaded_scores(tmp_path, monkeypatch):
    out = tmp_path / "artifacts"
    tmp_path = tmp_path / "inputs"
    tmp_path.mkdir()
    # A fresh graph isolates the tiny backbone from tests of the real kernels.
    runner._compiled_last.cache_clear()
    runner._compiled_nll.cache_clear()
    mesh = engine.device_mesh(jax.devices("cpu")[:8])
    kind = "siso"
    table = cp.embedding(kind)
    shapes = {table: (1024, 8)}
    rng = np.random.default_rng(54)
    monkeypatch.setattr(runner, "layout", lambda k: (shapes, {}))
    monkeypatch.setitem(runner.PARAMS, kind, 8192)
    monkeypatch.setattr(engine, "hidden", lambda k, w, x, **kw: w[table][x])
    monkeypatch.setattr(engine, "project", lambda h, v: h @ v.T)

    def encode(s, **kwargs):
        pieces = re.findall(r"\d{3}|[a-zA-Z]+|[.\n]", s)
        return SimpleNamespace(ids=[int(p) if p.isdigit() else 1000 + len(p) for p in pieces])

    tokenizer = SimpleNamespace(encode=encode)
    (tmp_path / "tokenizer.json").write_text("test")
    monkeypatch.setattr(tpu_shards, "load_tokenizer", lambda path: tokenizer)
    docs = rng.integers(0, 1024, size=(10, 4097), dtype="<u4")
    docs.tofile(tmp_path / "dev.bin")
    (tmp_path / "dev.ids").write_text("fixture")
    bank = dict(
        rows=10,
        length=4096,
        sha256=plan.digest(tmp_path / "dev.bin"),
        index=plan.digest(tmp_path / "dev.ids"),
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            dict(version=1, tokenizer=plan.TOKENIZER, pairs=5, span=4096, files=dict(dev=bank))
        )
    )
    data = plan.Corpus(tmp_path)
    c = run.settings(
        dict(
            backend="tpu",
            devices=mesh.size,
            bases={k: str(tmp_path / k) for k in run.KINDS},
            data=str(tmp_path),
            tokenizer=str(tmp_path),
            val=str(tmp_path),
            out=str(out),
            dev_pairs=5,
        )
    )
    study = run.TpuStudy(c, None, data.signature)
    base = tmp_path / kind
    weights = tmp_path / "ckpt"
    meta = dict(params=8192, kind=kind, base_sha256=runner.WEIGHTS[kind])

    def save(path, **extra):
        v = rng.normal(0, 0.5, size=shapes[table]).astype(np.float32)
        cp.write_tree(path, dict(meta, **extra), dict(model=[(table, v)]))

    save(base, arm="base", step=0)
    sig = dict(
        data=data.signature,
        kind=kind,
        arm="direct",
        devices=mesh.size,
        code=runner.code_id(),
        lr=c["lr"],
        block=c["block"],
        tile=c["tile"],
        micro_tokens=c["micro_tokens"],
        base=plan.digest(base / "manifest.json"),
    )
    save(weights, arm="direct", step=64, signature=sig)
    study.weights[kind, "direct", 64] = weights
    study.fingerprint("train", weights)
    jobs = [
        dict(study.probe_job(kind, arm, 64), lengths=[2048, 4096]) for arm in ("base", "direct")
    ]
    original = runner.inference_model
    loaded = []

    def restore(a, m):
        loaded.append(a.arm)
        return original(a, m)

    monkeypatch.setattr(runner, "inference_model", restore)
    work = [dict(job=j, start=a, stop=b) for j in jobs for a, b in ((0, 4), (4, 5))]
    tpu_shards.worker(work, mesh, runner)
    assert loaded == ["base", "direct"]
    results = []
    for job in jobs:
        out = tmp_path / job["arm"]
        a = SimpleNamespace(**job, out=out)
        for k in ("base", "data", "tokenizer", "weights"):
            if getattr(a, k):
                setattr(a, k, Path(getattr(a, k)))
        runner.evaluate(a, mesh, data=data, tok=tokenizer)
        parts = [(a, b, eval_shards.verify_part(job, a, b)) for a, b in ((0, 4), (4, 5))]
        dest = out.with_suffix(".merged")
        eval_shards.merge_scores(parts, dest, job)
        assert out.read_bytes() == dest.read_bytes()
        results.append(run.read(dest)[1])
    assert results[0][0]["nll"] != results[1][0]["nll"]
    bad = dict(jobs[-1], step=128)
    with pytest.raises(ValueError, match="study arm"):
        tpu_shards.worker([dict(job=bad, start=0, stop=4)], mesh, runner)
    (weights / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="changed evaluation checkpoint"):
        tpu_shards.worker(work[-1:], mesh, runner)
    runner._compiled_last.cache_clear()
    runner._compiled_nll.cache_clear()
