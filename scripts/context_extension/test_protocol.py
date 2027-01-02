import json
import re
import numpy as np
import pytest
import torch

import plan
from plan import counts, BATCH, bank, context, Corpus, pack, TOKENIZER
from train import segments, length, rate, tiled_ce
from evaluate import probes, positions
from compare import report, SAME, METRICS


def test_schedule():
    assert counts(64) == {2048: 4096, 8192: 3072}
    assert sum(k * v for k, v in counts(512).items()) == BATCH * 512
    for t in range(1, 513):
        assert bank(t) % (context(t)) == 0 and BATCH % (bank(t) * 8) == 0
    for arm in ("direct", "ladder"):
        assert sum(length(arm, t) == 2048 for t in range(1, 65)) == 16
        assert length(arm, 62) == 8192
    assert length("direct", 1) == 8192 and length("ladder", 1) == 4096
    assert rate(8, 1) == rate(480, 1) == 1 and abs(rate(512, 1) - 0.1) < 1e-7


def test_same_targets():
    rows = torch.arange(4 * 8193).reshape(4, -1)
    out = []
    for arm in ("reset", "ladder", "direct"):
        n = length(arm, 1)
        xy = list(segments(rows, n, 8192 // n))
        assert len(xy) == 4
        out.append(torch.stack([torch.stack([x.flatten(), y.flatten()]) for x, y in xy]))
    for o in out:
        assert torch.equal(o, out[0])
        assert (o[:, 1] - o[:, 0] == 1).all()


def test_tiling_gradient_tied_weights():
    torch.manual_seed(846)
    e = torch.nn.Embedding(23, 7)
    head = torch.nn.Linear(7, 23, bias=False)
    head.weight = e.weight
    ids = torch.randint(23, (3, 37))
    labels = torch.randint(23, (3, 37))
    normal = torch.nn.functional.cross_entropy(head(e(ids)).flatten(0, 1), labels.flatten())
    normal.backward()
    ref = head.weight.grad.clone()
    head.zero_grad(set_to_none=True)
    tile = tiled_ce(head, e(ids), labels, 16)
    tile.backward()
    torch.testing.assert_close(normal, tile)
    torch.testing.assert_close(ref, head.weight.grad)


def fixture(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for tag, n, r in [("train-8192", 8192, 2), ("dev", 2048, 4), ("test", 2048, 4)]:
        with (src / f"{tag}.jsonl").open("w") as f:
            for i in range(r):
                print(
                    json.dumps(
                        dict(
                            doc_id=tag + str(i),
                            tokenizer=TOKENIZER,
                            tokens=[100001 + i + (100 if tag == "dev" else 0)] * (n + 1),
                        )
                    ),
                    file=f,
                )
    return src


def test_pack_and_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(plan, "BATCH", 16384)
    src = fixture(tmp_path)
    out = tmp_path / "pack"
    pack(src, out, 1, 2048, 2, 11)
    data = Corpus(out)
    assert data.batch(1, 0, 2)[0, 0] == 100001
    assert data.batch(1, 1, 2)[0, 0] == 100002
    assert data.rows("dev")[0, 0] == 100101
    with (out / "test.bin").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError):
        data.rows("test")


def test_pack_rejects_shared_docs(tmp_path, monkeypatch):
    monkeypatch.setattr(plan, "BATCH", 16384)
    src = fixture(tmp_path)
    (src / "test.jsonl").write_text((src / "dev.jsonl").read_text())
    with pytest.raises(ValueError, match="repeated"):
        pack(src, tmp_path / "pack", 1, 2048, 2, 11)


def encode(s):
    return [int(t) if t.isdigit() else ord(t) + 1000 for t in re.findall(r"\d{3}|.", s, flags=re.S)]


@pytest.mark.parametrize("n,records", [(2048, 8), (4096, 32), (8192, 64)])
def test_swap(n, records):
    for depth in (0.05, 0.25, 0.45):
        x, y, c, lag = probes(np.zeros(n, dtype=int), encode, [71, 9], records, depth, True)
        assert len(c) == 8 and len(set(c)) == 8
        assert (x != y).sum() == 2 and sorted(x) == sorted(y)
        assert (x[n // 2 :] == y[n // 2 :]).all()
        assert x[-lag] == c[0] and y[-lag] == c[1]
        z = torch.zeros(2, 1200)
        z[0, c[0]], z[1, c[1]] = 3, 5
        assert positions(z, c) == dict(acc8=1, both=1, margin=4, top1=1)
        z[1] = z[0]
        assert positions(z, c) == dict(acc8=0.5, both=0, margin=0, top1=0.5)
        assert positions(torch.zeros_like(z), c)["acc8"] == 0


def test_cluster_bootstrap(tmp_path):
    files = []
    for i in (8, 1, 4, 2):
        f = tmp_path / str(i)
        files.append(f)
        with f.open("w") as out:
            print(
                json.dumps(dict(meta=dict.fromkeys(SAME, "same"), pairs=3, lengths=[2048, 4096])),
                file=out,
            )
            for j in range(6):
                for n in [2048, 4096]:
                    print(
                        json.dumps(
                            dict(
                                doc=j,
                                pair=j // 2,
                                length=n,
                                depth=0.25,
                                lag=2000,
                                **dict.fromkeys(METRICS, j + i),
                            )
                        ),
                        file=out,
                    )
            print(json.dumps(dict(complete=True)), file=out)
    assert report(files, draws=100)["by_length"][4096]["acc8"] == [5, 5, 5]
    assert report(files[:2], draws=43)["by_length"][2048]["margin"] == [7, 7, 7]
    files[0].write_text(files[0].read_text().replace('"seed": "same"', '"seed": "changed"'))
    with pytest.raises(ValueError):
        report(files)


def test_readout_switch():
    from adapters import set_readout
    from types import SimpleNamespace as NS

    m = NS(seq_layers=[NS(ska=NS(ska=NS(readout_block_size=0))) for _ in range(10)] + [NS()])
    set_readout(m, "ska", 64)
    assert m.seq_layers[4].ska.ska.readout_block_size == 64
    set_readout(m, "ska", 0)
    assert m.seq_layers[4].ska.ska.readout_block_size == 0
    with pytest.raises(ValueError):
        set_readout(m, "siso", 64)


def test_preflight(monkeypatch):
    from test_adapters import TinySKA
    import preflight

    monkeypatch.setattr(preflight, "set_readout", lambda *a: None)
    model = TinySKA()
    model.lm_head = torch.nn.Linear(3, 10)
    fn = model.forward
    model.forward = lambda x: {"logits": model.lm_head(fn(x))}
    s = preflight.compare(model, "ska", torch.randint(0, 10, (1, 20)), 0)
    assert s["grad_rel"] < 1e-6


def test_horizon():
    import horizon
    from unittest.mock import patch

    def read_fake(file):
        return dict(
            meta=dict(kind="ska", step=0 if file == "pre" else 64, reset="none"),
            lengths=[2048, 4096, 8192],
        ), []

    def fake(paths, **kw):
        rows = {}
        for n in (2048, 4096, 8192):
            acc = 0.6 if n == 4096 and paths[0] == "pre" else 0.9
            rows[n] = dict(
                half_gain=[0.02, 0.01, 0.03],
                swap_gain=[0.01, -0.01, 0.03],
                acc8=[acc],
                margin=[1, 0.1, 2],
            )
        return dict(by_length=rows)

    with patch.object(horizon, "report", fake), patch.object(horizon, "read", read_fake):
        result = horizon.horizons("pre", "post")
    assert result["observed_horizon_ratio"] == 4
    assert result["right_censored"] == ["after"]
    assert not result["after"]["positive_natural_lengths"]
