"""Validation sharding must preserve the original batch-one arithmetic."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

import validate


def shard(path, start, stop, losses):
    path.write_text(json.dumps(dict(start=start, stop=stop, losses=losses)))
    return path


def test_merge_uneven_ranges(tmp_path):
    losses = [32768.0] + [3e-12] * 6
    paths = [shard(tmp_path / str(i), i, j, losses[i:j]) for i, j in ((5, 7), (0, 2), (2, 5))]
    # The six small losses vanish only with sequential summation in order.
    assert validate.merge_validation(paths, 7) == math.exp(32768.0 / (7 * 2048))


@pytest.mark.parametrize(
    "bad",
    [
        (0, 2, [1.0, 2.0]),  # duplicate
        (1, 3, [1.0, 2.0]),  # overlap
        (3, 4, [1.0]),  # gap
        (2, 3, [1.0]),  # incomplete final shard
        (2, 5, [1.0, 2.0, 3.0]),  # out of bounds
        (2, 4, [1.0]),
        (2, 4, [[1.0], 2.0]),
        (2, 4, [True, 2.0]),
        (2, 4, [1.0, float("nan")]),
        (2, 4, [1.0, float("inf")]),
        (2, 4, [1.0, -1.0]),
        (2, 4, [1.0, 1e20]),
        (2.0, 4, [1.0, 2.0]),
        (2, 2, []),
    ],
)
def test_reject_bad_shard(tmp_path, bad):
    paths = [shard(tmp_path / "a", 0, 2, [5.0, 6.0]), shard(tmp_path / "b", *bad)]
    with pytest.raises(ValueError):
        validate.merge_validation(paths, 4)


def test_preloaded_model_matches_original_per_window(tmp_path, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    import adapters

    torch.manual_seed(19)
    model = torch.nn.Module()
    model.embed = torch.nn.Embedding(7, 4)
    model.lm_head = torch.nn.Linear(4, 7)
    model.eval()
    tokens = np.random.default_rng(18).integers(7, size=2048 * 7 + 1, dtype=np.uint32)
    monkeypatch.setattr(validate, "_tokens", lambda path: tokens)
    monkeypatch.setattr(adapters, "hidden", lambda net, kind, x: net.embed(x))
    args = SimpleNamespace(
        kind="siso", val=tmp_path, base=tmp_path, readout=0, batch=1, windows=7, weights=None
    )
    # Historical reference, one scalar transfer per window.
    expected = []
    with torch.no_grad():
        for i in range(7):
            z = torch.tensor(tokens[i * 2048 : (i + 1) * 2048 + 1], dtype=torch.long)
            h = model.embed(z[:-1])
            pieces = [
                torch.nn.functional.cross_entropy(model.lm_head(x), y, reduction="sum")
                for x, y in zip(h.split(512), z[1:].split(512))
            ]
            expected.append(sum(pieces).item())
    validate.run(args, model)
    full = json.loads(capsys.readouterr().out)
    assert full["ppl"] == math.exp(sum(expected) / (2048 * 7))
    paths = []
    for i, j in ((0, 2), (2, 4), (4, 7)):
        args.start, args.stop, args.out = i, j, tmp_path / f"{i}.json"
        validate.run(args, model)
        assert json.loads(args.out.read_text()) == dict(start=i, stop=j, losses=expected[i:j])
        paths.append(args.out)
    assert validate.merge_validation(reversed(paths), 7) == full["ppl"]
    args.batch = 2
    with pytest.raises(ValueError, match="batch"):
        validate.run(args, model)
