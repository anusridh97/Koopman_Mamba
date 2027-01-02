"""CPU regression tests for exact B=1 scoring and pair sharding."""

import json
import re
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import adapters
import evaluate
from compare import read


def encode(text):
    parts = re.findall(r"\d{3}|[a-zA-Z]+|[.\n]", text)
    return [int(t) if t.isdigit() else 1000 + len(t) for t in parts]


class TinyLM(torch.nn.Module):
    """Order-sensitive state, including far-prefix edits."""

    def __init__(self):
        super().__init__()
        self.calls = Counter()
        self.lm_head = torch.nn.Linear(1, 1024, bias=False)
        with torch.no_grad():
            self.lm_head.weight[:, 0] = torch.linspace(-1, 1, 1024)

    def hidden(self, kind, ids, reset):
        assert not self.training and kind == "ska" and ids.shape[0] == 1
        self.calls[reset, ids.shape[1]] += 1
        offset = ("none", "both", "ska", "mamba", "last2").index(reset)
        state = ids.cumsum(1).cumsum(1) + offset
        return (state.remainder(127).float() / 63 - 1).unsqueeze(-1)


@pytest.fixture
def run(tmp_path, monkeypatch):
    rows = np.random.default_rng(123).integers(1, 1000, (6, 8193), dtype=np.uint32)
    corpus = SimpleNamespace(rows=lambda split: rows, meta={}, signature="corpus")
    encoder = SimpleNamespace(encode=lambda s, **kw: SimpleNamespace(ids=encode(s)))
    (tmp_path / "tokenizer.json").write_text("tokenizer")
    model = TinyLM().eval()
    monkeypatch.setattr(adapters, "hidden", TinyLM.hidden)
    defaults = {
        "data": tmp_path,
        "tokenizer": tmp_path,
        "base": tmp_path,
        "weights": None,
        "split": "dev",
        "kind": "ska",
        "readout": 0,
        "reset": "none",
        "records": 8,
        "cue": False,
        "seed": 71,
        "pairs": 3,
        "lengths": [2048, 4096, 8192],
    }

    def execute(name, standalone=False, **changes):
        options = dict(defaults, out=tmp_path / name, **changes)
        model.calls.clear()
        if standalone:
            monkeypatch.setattr(evaluate, "Corpus", lambda p: corpus)
            monkeypatch.setattr(evaluate, "load_tokenizer", lambda p: encoder)
            monkeypatch.setattr(adapters, "load", lambda k, p: model)
            monkeypatch.setattr(adapters, "set_readout", lambda *a: None)
            evaluate.score(SimpleNamespace(**options))
        else:
            args = SimpleNamespace(corpus=corpus, encoder=encoder, **options)
            evaluate.score(args, model)
        return options["out"], model.calls.copy()

    return execute, rows, model


def test_partition_and_continuation_match_standalone(run, tmp_path):
    execute, rows, model = run
    ckpt = tmp_path / "step-0064.pt"
    ident = {"kind": "ska", "data": "corpus", "readout": 0, "arm": "direct", "lr": 2e-5}
    torch.save({"signature": ident, "step": 64, "model": model.state_dict()}, ckpt)
    full, calls = execute("dense", standalone=True, weights=ckpt)
    assert sum(calls.values()) == 6 * (4 * 3 + 1)
    digest = evaluate.digest(ckpt)
    ckpt.unlink()  # The preloaded path must never open the checkpoint again.
    opts = {
        "weights": ckpt,
        "weight_hash": digest,
        "weight_meta": {"step": 64, "arm": "direct", "lr": 2e-5},
    }
    header, body = read(full)
    shards = []
    for a, b in ((0, 1), (1, 3)):
        path, _ = execute(f"part{a}", start=a, stop=b, **opts)
        head, *part, tail = map(json.loads, path.read_text().splitlines())
        assert head == header and tail == {"complete": True}
        assert [r["doc"] for r in part] == [j for j in range(2 * a, 2 * b) for _ in range(3)]
        shards.extend(part)
    assert shards == body

    # Reconstruct a late shard row directly from its global seed and matched foil.
    j, n = 5, 4096
    doc = rows[j, :-1].astype(np.int64)
    x = doc[-n:]
    foil = np.r_[rows[j ^ 1, -n - 1 : -n // 2 - 1], x[-n // 2 :]]
    labels = torch.tensor(rows[j, -256:], dtype=torch.long)

    def logits(tokens, k):
        h = model.hidden("ska", torch.tensor(tokens)[None], "none")
        return model.lm_head(h[0, -k:]).detach()

    def nll(tokens):
        return torch.nn.functional.cross_entropy(logits(tokens, 256), labels).item()

    p, q, codes, lag = evaluate.probes(x, encode, [71, j], 8, 0.45, False)
    hits = evaluate.positions(torch.cat((logits(p, 1), logits(q, 1))), codes)
    assert body[-2] == dict(
        pair=2,
        doc=j,
        length=n,
        depth=0.45,
        lag=lag,
        nll=nll(x),
        half_gain=nll(x[-2048:]) - nll(x),
        short_gain=nll(x[-2048:]) - nll(x),
        swap_gain=nll(foil) - nll(x),
        **hits,
    )
    with pytest.raises(ValueError, match="incompatible"):
        execute("wrong", reuse=full, **dict(opts, weight_hash="unrelated"))


def test_partial_reference_and_controls(run):
    execute, _, _ = run
    short, _ = execute("short", lengths=[2048, 4096])
    full, _ = execute("full")
    expanded, calls = execute("expanded", reuse=short)
    assert calls == {("none", 8192): 4 * 6}
    assert expanded.read_bytes() == full.read_bytes()
    same, calls = execute("same", reuse=full)
    assert not calls and same.read_bytes() == full.read_bytes()

    cue, calls = execute("cue", cue=True, reuse=short)
    assert calls == {("none", 2048): 12, ("none", 4096): 12, ("none", 8192): 24}
    dense_cue, _ = execute("dense-cue", cue=True)
    assert cue.read_bytes() == dense_cue.read_bytes()
    dense_load, _ = execute("dense-load", records=32)
    for reference in (full, cue):
        load, calls = execute("load-" + reference.name, records=32, reuse=reference)
        assert calls == {("none", n): 12 for n in (2048, 4096, 8192)}
        assert load.read_bytes() == dense_load.read_bytes()
    with pytest.raises(ValueError, match="incompatible"):
        execute("cue-as-plain", reuse=cue)


@pytest.mark.parametrize("reset", ["ska", "mamba", "both", "last2"])
def test_resets_recompute_full_foil_and_twins(run, reset):
    execute, _, _ = run
    opts = {"reset": reset, "lengths": [4096, 8192]}
    plain, _ = execute("plain", lengths=[2048, 4096])
    dense, _ = execute("dense", **opts)
    reused, calls = execute("reused", reuse=plain, **opts)
    assert calls == {(reset, 4096): 24, (reset, 8192): 24}
    assert reused.read_bytes() == dense.read_bytes()


def test_reject_mismatches(run):
    execute, _, _ = run
    ref, _ = execute("plain", lengths=[2048])
    for changes in ({"seed": 0}, {"pairs": 2}, {"split": "test"}, {"readout": 64}):
        with pytest.raises(ValueError, match="incompatible"):
            execute("bad", reuse=ref, **changes)
    with pytest.raises(ValueError, match="shard"):
        execute("empty", start=2, stop=2)
    with pytest.raises(ValueError, match="invalid"):
        evaluate.positions(torch.full((2, 8), -torch.inf), list(range(8)))
