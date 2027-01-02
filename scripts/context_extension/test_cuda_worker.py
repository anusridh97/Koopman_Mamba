"""Exercise the production CUDA worker, restoration and receipts on CPU tensors."""

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import adapters
import cuda_shards
import evaluate
import validate
from compare import read
from plan import TOKENIZER, digest
from test_evaluate import TinyLM, encode


@pytest.fixture
def case(tmp_path, monkeypatch):
    # Use the real hash-checked corpus loader and a tiny deterministic vocabulary.
    rows = np.random.default_rng(7).integers(1, 1000, (4, 4097), dtype="<u4")
    rows.tofile(tmp_path / "dev.bin")
    (tmp_path / "dev.ids").write_text("0\n1\n2\n3\n")
    (tmp_path / "tokenizer.json").write_text("tiny")
    manifest = {
        "version": 1,
        "tokenizer": TOKENIZER,
        "tokenizer_sha256": digest(tmp_path / "tokenizer.json"),
        "files": {
            "dev": {
                "sha256": digest(tmp_path / "dev.bin"),
                "index": digest(tmp_path / "dev.ids"),
                "length": 4096,
                "rows": 4,
            }
        },
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    calls = Counter()

    def load(kind, path):
        assert kind == "ska" and path == tmp_path
        calls["load"] += 1
        return TinyLM()

    def tokenizer(path):
        assert path == tmp_path
        calls["tokenizer"] += 1
        return SimpleNamespace(encode=lambda s, **kw: SimpleNamespace(ids=encode(s)))

    def hidden(net, kind, ids, reset="none"):
        return net.hidden(kind, ids, reset)

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(adapters, "load", load)
    monkeypatch.setattr(adapters, "set_readout", lambda *a: None)
    monkeypatch.setattr(adapters, "hidden", hidden)
    monkeypatch.setattr(cuda_shards, "load_tokenizer", tokenizer)
    monkeypatch.setattr(evaluate, "load_tokenizer", tokenizer)
    monkeypatch.setattr(validate, "_tokens", lambda path: rows[0])
    base = {
        "kind": "ska",
        "readout": 0,
        "signature": digest(tmp_path / "manifest.json"),
        "weights": None,
        "weight_hash": None,
        "arm": "base",
        "step": 0,
        "lr": None,
        "base": str(tmp_path),
        "data": str(tmp_path),
        "tokenizer": str(tmp_path),
        "seed": 71,
        "records": 8,
        "split": "dev",
        "cue": False,
        "reset": "none",
        "reuse": None,
        "task": "evaluate",
        "pairs": 2,
        "lengths": [4096],
        "root": str(tmp_path / "base"),
    }

    def checkpoint(arm, scale):
        net = TinyLM()
        with torch.no_grad():
            net.lm_head.weight.mul_(scale)
        path = tmp_path / f"{arm}.pt"
        sig = {"kind": "ska", "data": base["signature"], "arm": arm, "lr": 2e-5, "readout": 0}
        torch.save({"model": net.state_dict(), "signature": sig, "step": 64}, path)
        return dict(
            base,
            root=str(tmp_path / arm),
            weights=str(path),
            weight_hash=digest(path),
            arm=arm,
            lr=sig["lr"],
            step=64,
        )

    return base, checkpoint("direct", 2), checkpoint("reset", -3), calls


def item(job, start=0, stop=1):
    work = {"job": job, "start": start, "stop": stop}
    if job["weights"]:
        work["weight_stamp"] = cuda_shards.stamp(job["weights"])
    return work


def dense_args(job, out):
    args = SimpleNamespace(**job, out=out)
    args.reuse = None  # Fresh loads and full rescoring independently verify worker caches.
    for key in ("base", "data", "tokenizer", "weights", "val"):
        if getattr(args, key, None):
            setattr(args, key, Path(getattr(args, key)))
    return args


def test_worker_switches_checkpoints_and_reassembles_pairs(case, tmp_path):
    base, direct, reset, calls = case
    reference = tmp_path / "reference.jsonl"
    evaluate.score(dense_args(direct, reference))
    cue = dict(
        direct,
        root=str(tmp_path / "cue"),
        cue=True,
        reuse=str(reference),
        reuse_hash=digest(reference),
    )
    validation = dict(
        direct, root=str(tmp_path / "validation"), task="validate", val=str(tmp_path), windows=2
    )
    jobs = (base, direct, validation, reset, cue)
    # Return to the first continuation after loading the second, in a single process.
    calls.clear()
    cuda_shards.worker([item(job, i, i + 1) for job in jobs for i in range(2)])
    assert calls == {"load": 1, "tokenizer": 1}
    first_loss = {}
    for job in jobs:
        root = Path(job["root"])
        paths = [(a, a + 1, cuda_shards.verify_part(job, a, a + 1)) for a in range(2)]
        done = cuda_shards.part_paths(job, 0, 1)[0]
        tokens = json.loads(done.read_text())["input_tokens"]
        if job["task"] == "validate":
            assert tokens == 2048
        elif job["reuse"]:
            assert tokens == 2 * 2 * 4096
        else:
            assert tokens == 2 * (4 * 4096 + 2048)
        dense = root / "dense.jsonl"
        if job["task"] == "validate":
            validate.run(dense_args(job, dense))
            actual = validate.merge_validation([p for _, _, p in paths], 2)
            assert actual == validate.merge_validation([dense], 2)
        else:
            result = root / "merged.jsonl"
            cuda_shards.merge_scores(paths, result, job)
            evaluate.score(dense_args(job, dense))
            assert result.read_bytes() == dense.read_bytes()
            first_loss[root.name] = read(result)[1][0]["nll"]
    assert len({first_loss[k] for k in ("base", "direct", "reset")}) == 3
    assert first_loss["cue"] == first_loss["direct"]


def test_reject_changed_checkpoint_before_loading(case):
    _, direct, _, _ = case
    work = item(direct)
    with Path(direct["weights"]).open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="checkpoint changed"):
        cuda_shards.worker([work])
    assert not cuda_shards.part_paths(direct, 0, 1)[0].exists()


def test_restore_checks_metadata_and_stamp_after_copy(case, monkeypatch):
    _, direct, _, _ = case
    expected = cuda_shards.stamp(direct["weights"])
    model = TinyLM()
    for change in ({"step": 128}, {"arm": "reset"}, {"lr": 0.1}, {"signature": "other"}):
        with pytest.raises(ValueError, match="metadata"):
            cuda_shards.restore(model, dict(direct, **change), expected)
    original = model.load_state_dict

    def copy_then_modify(*args, **kwargs):
        original(*args, **kwargs)
        with Path(direct["weights"]).open("ab") as stream:
            stream.write(b"changed")

    monkeypatch.setattr(model, "load_state_dict", copy_then_modify)
    with pytest.raises(ValueError, match="changed during load"):
        cuda_shards.restore(model, direct, expected)


def test_worker_refuses_base_after_continuation(case):
    base, direct, _, _ = case
    with pytest.raises(ValueError, match="base evaluation"):
        cuda_shards.worker([item(direct), item(base)])
    assert not cuda_shards.part_paths(base, 0, 1)[0].exists()


def test_worker_rejects_metadata_change_for_resident_model(case):
    _, direct, _, _ = case
    changed = dict(direct, step=128)
    with pytest.raises(ValueError, match="checkpoint identity"):
        cuda_shards.worker([item(direct), item(changed, 1, 2)])
    assert not cuda_shards.part_paths(changed, 1, 2)[0].exists()
