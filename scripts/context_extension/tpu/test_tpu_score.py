"""Check global pair ranges, scored work and exact dev reuse on a CPU JAX mesh."""

import json
from pathlib import Path
import re
from types import SimpleNamespace
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jax.numpy as jnp

import compare
import engine
import runner


@pytest.fixture
def score(tmp_path, monkeypatch):
    mesh = engine.device_mesh(jax.devices("cpu")[:8])
    rng = np.random.default_rng(7)
    rows = rng.integers(1, 999, size=(6, 8193), dtype=np.uint32)
    (tmp_path / "tokenizer.json").write_text("fixture")
    data = SimpleNamespace(
        meta={"pairs": 3, "span": 8192}, signature="data", rows=lambda split: rows
    )

    def encode(s, **kwargs):
        parts = re.findall(r"\d{3}|[a-zA-Z]+|[.\n]", s)
        return SimpleNamespace(ids=[int(t) if t.isdigit() else 1000 + len(t) for t in parts])

    tok = SimpleNamespace(encode=encode)
    meta = dict(version=1, kind="ska", step=64, arm="ladder")
    (tmp_path / "manifest.json").write_text(json.dumps(meta))
    model = (meta, jnp.float32(0.00133))

    # Run the real distributed mapper on order-sensitive, cheap CPU functions.
    # Fractional float32 losses test the exact rounding of cached references.
    def nll(w, x, y):
        return (x[:, 0] + x[:, -1] + y[:, 0]) * w + jnp.float32(1024 / x.shape[1])

    def last(w, x, codes):
        key = jnp.sum(x[:, : x.shape[1] // 2], axis=1, keepdims=True)
        logits = jnp.mod(key * codes, 7919).astype(jnp.float32) * w
        return jnp.concatenate([logits, logits.max(1, keepdims=True), jnp.ones_like(key)], 1)

    normal = runner.distributed(nll, mesh)
    altered = runner.distributed(lambda w, x, y: nll(w, x, y) * jnp.float32(1.771), mesh)
    probe = runner.distributed(last, mesh)
    monkeypatch.setattr(
        runner, "nll_fn", lambda a, m, reset="none": normal if reset == "none" else altered
    )
    monkeypatch.setattr(runner, "last_fn", lambda a, m: probe)
    monkeypatch.setattr(runner, "inference_model", lambda a, m: model)
    monkeypatch.setattr(runner, "Corpus", lambda p: data)
    monkeypatch.setattr(runner, "load_tokenizer", lambda p: tok)
    defaults = dict(
        data=tmp_path,
        tokenizer=tmp_path,
        base=tmp_path,
        weights=tmp_path,
        kind="ska",
        block=128,
        tile=512,
        records=8,
        cue=False,
        seed=71,
        reset="none",
        split="dev",
        lengths=[2048, 4096, 8192],
        pairs=3,
    )

    def run(name, standalone=False, **opts):
        args = SimpleNamespace(out=tmp_path / name, **{**defaults, **opts})
        loaded = {} if standalone else dict(model=model, data=data, tok=tok)
        return args.out, runner.evaluate(args, mesh, **loaded)

    run.devices = mesh.size
    return run


def test_global_pair_shards_and_padding(score):
    full, stats = score("dense", standalone=True)
    header, rows = compare.read(full)
    per_doc = 4 * (2048 + 4096 + 8192) + 1024
    assert stats["input_tokens"] == 6 * per_doc
    restored = []
    for start, stop in ((0, 1), (1, 3)):
        shard, work = score(f"part-{start}", start=start, stop=stop)
        head, *body, footer = map(json.loads, shard.read_text().splitlines())
        assert header == head and footer == {"complete": True}
        restored.extend(body)
        docs = 2 * (stop - start)
        roundup = lambda x: ((x + score.devices - 1) // score.devices) * score.devices
        assert work["input_tokens"] == docs * per_doc
        assert work["padded_input_tokens"] == (
            roundup(docs) * (2 * (2048 + 4096 + 8192) + 1024)
            + roundup(2 * docs) * (2048 + 4096 + 8192)
        )
    assert restored == rows


def test_extension_and_cue_load_reuse(score):
    short, _ = score("short", lengths=[2048, 4096])
    dense, _ = score("full")
    extended, stats = score("extended", reuse=short)
    assert extended.read_bytes() == dense.read_bytes()
    assert stats["input_tokens"] == 6 * 4 * 8192
    copied, stats = score("copied", reuse=dense)
    assert copied.read_bytes() == dense.read_bytes()
    assert stats == dict(input_tokens=0, padded_input_tokens=0)

    cue, stats = score("cue", reuse=short, cue=True)
    assert stats["input_tokens"] == 6 * (2 * (2048 + 4096) + 4 * 8192)
    assert cue.read_bytes() == score("dense-cue", cue=True)[0].read_bytes()
    load, _ = score("load", records=32)
    for prior in (dense, cue):
        cached, stats = score("load-" + prior.name, reuse=prior, records=32)
        assert stats["input_tokens"] == 6 * 2 * (2048 + 4096 + 8192)
        assert cached.read_bytes() == load.read_bytes()
    with pytest.raises(ValueError, match="incompatible"):
        score("bad", reuse=cue)


def test_all_memory_interventions(score):
    plain, _ = score("plain")
    for reset in ("ska", "mamba", "last2", "both"):
        opts = dict(lengths=[4096, 8192], reset=reset)
        direct, _ = score(reset, **opts)
        cached, stats = score(reset + "-cached", reuse=plain, **opts)
        assert stats["input_tokens"] == 6 * 4 * (4096 + 8192)
        assert direct.read_bytes() == cached.read_bytes()


def test_reuse_integrity_and_ranges(score, tmp_path):
    ref, _ = score("ref")
    for opts in (dict(seed=99), dict(block=64), dict(tile=128), dict(pairs=2)):
        with pytest.raises(ValueError, match="incompatible"):
            score("bad", reuse=ref, **opts)
    with pytest.raises(ValueError, match="development"):
        score("bad", reuse=ref, split="test")
    with pytest.raises(ValueError, match="changed"):
        score("bad", reuse=ref, reuse_hash="wrong")
    for start, stop in ((-1, 1), (1, 1), (1, 4)):
        with pytest.raises(ValueError, match="shard"):
            score("bad", start=start, stop=stop)
    (tmp_path / "manifest.json").write_text(
        json.dumps(dict(version=1, kind="ska", step=128, arm="ladder"))
    )
    with pytest.raises(ValueError, match="resident checkpoint"):
        score("bad", reuse=ref)
