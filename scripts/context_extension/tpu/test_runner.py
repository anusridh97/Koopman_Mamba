"""Exercise the real training and scoring paths with a tiny tied language model.

Set XLA_FLAGS=--xla_force_host_platform_device_count=2 to cover collectives.
"""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import checkpoints as cp
import engine
import plan
import runner


def test_resume_and_score(tmp_path, monkeypatch):
    mesh = engine.device_mesh(jax.devices("cpu")[:2])
    rng = np.random.default_rng(71)
    kind = "siso"
    table = cp.embedding(kind)
    # The table crosses the sharding threshold. The bias stays replicated.
    shapes = {table: (512, 128), "bias": (128,)}
    weights = {k: rng.normal(0, 0.1, s).astype(np.float32) for k, s in shapes.items()}
    params = sum(w.size for w in weights.values())
    monkeypatch.setitem(runner.PARAMS, kind, params)
    monkeypatch.setitem(runner.WEIGHTS, kind, "tiny")
    monkeypatch.setattr(runner, "layout", lambda kind: (shapes, {}))
    monkeypatch.setattr(engine, "hidden", lambda kind, w, x, **kw: w[table][x] + w["bias"])
    base = tmp_path / "base"
    cp.write_tree(
        base,
        dict(kind=kind, arm="base", step=0, params=params, base_sha256="tiny"),
        {"model": weights.items()},
    )

    # Four independent eight-token sequences per update, one per microbatch.
    monkeypatch.setattr(plan, "bank", lambda step: 8)
    monkeypatch.setattr(plan, "BATCH", 32)
    monkeypatch.setattr(runner, "BATCH", plan.BATCH)
    for tag, rows, size in (("train-8", 8, 9), ("dev", 2, 2049), ("test", 2, 2049)):
        with (tmp_path / f"{tag}.jsonl").open("w") as stream:
            for i in range(rows):
                doc = dict(
                    doc_id=f"{tag}-{i}",
                    tokenizer=plan.TOKENIZER,
                    tokens=rng.integers(0, 512, size).tolist(),
                )
                print(json.dumps(doc), file=stream)
    data = tmp_path / "data"
    plan.pack(tmp_path, data, steps=2, span=2048, pairs=1, seed=17)

    def train(name, until, previous=None, lr=2e-5):
        out = tmp_path / name
        args = runner.arguments(
            [
                "train",
                "--kind",
                kind,
                "--base",
                str(base),
                "--data",
                str(data),
                "--arm",
                "direct",
                "--out",
                str(out),
                "--until",
                str(until),
                "--lr",
                str(lr),
            ]
        )
        args.micro_tokens = 8
        args.tile = 4
        args.previous = previous
        runner.train(args, mesh)
        log = [json.loads(line) for line in (out / "updates.jsonl").read_text().splitlines()]
        return args, out / f"step-{until:04}.pt", log

    _, full, reference = train("full", 2)
    _, first, _ = train("first", 1)
    with pytest.raises(ValueError, match="checkpoint and runtime"):
        train("changed", 2, first, lr=3e-5)
    args, resumed, updates = train("resume", 2, first)
    assert [r["step"] for r in updates] == [2]
    for field in ("nll", "grad_preclip", "global_tokens", "lr"):
        assert updates[0][field] == reference[-1][field]
    for group in ("model", "mu", "nu"):
        expected = cp.read_tree(full, group, shapes)
        restored = cp.read_tree(resumed, group, shapes)
        for key in shapes:
            np.testing.assert_array_equal(restored[key], expected[key])
            assert np.any(restored[key] != (weights[key] if group == "model" else 0))

    # Reload the partitioned training result for replicated inference. Three
    # rows force a partial final batch on a two-device mesh.
    args.weights = resumed
    meta, model = runner.inference_model(args, mesh)
    assert meta["step"] == 2
    rows = plan.Corpus(data).batch(2, 0, 1)[:3].astype(np.int32)
    x, y = rows[:, :-1], rows[:, 1:]
    scores = np.concatenate(list(runner.map_batches(runner.nll_fn(args, mesh), model, x, y, mesh)))
    local = cp.read_tree(full, "model", shapes)
    logits = engine.project(local[table][x] + local["bias"], local[table])
    ref = -np.take_along_axis(np.asarray(jax.nn.log_softmax(logits)), y[..., None], axis=2)
    np.testing.assert_allclose(scores, ref.mean(axis=(1, 2)), rtol=1e-5)


def test_preflight_records_native_comparison(tmp_path, monkeypatch):
    import jax.numpy as jnp
    from types import SimpleNamespace

    mesh = engine.device_mesh(jax.devices("cpu")[:2])
    # Exercise the entire parity-output path on a tiny causal network.
    kind = "ska"
    args = SimpleNamespace(
        kind=kind, data=tmp_path, block=128, tile=16, parity=tmp_path / "ska.npz"
    )
    rows = np.arange(2049, dtype=np.int32)[None, :] % 29
    rng = np.random.default_rng(718)
    weights = {"embed.weight": jnp.asarray(rng.normal(size=(32, 8)).astype(np.float32))}
    monkeypatch.setattr(runner, "inference_model", lambda *a: (None, weights))
    monkeypatch.setattr(runner, "Corpus", lambda p: SimpleNamespace(rows=lambda split: rows))
    monkeypatch.setattr(engine, "hidden", lambda k, p, x, **kw: p["embed.weight"][x % 32])
    monkeypatch.setattr(plan, "VOCAB", 32)
    runner.preflight(args, mesh)
    with np.load(args.parity, allow_pickle=False) as result:
        assert str(result["kind"]) == kind and float(result["grad_norm"]) > 0
        assert result["logits"].shape == (32,)
        np.testing.assert_array_equal(
            result["logits"],
            engine.project(weights["embed.weight"][rows[0, -2]], weights["embed.weight"]),
        )
