"""Equivalence checks for the TPU evaluation pipeline on local JAX devices."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import engine
import runner


@pytest.fixture
def mesh():
    return engine.device_mesh(jax.devices("cpu")[:8])


def test_pipeline_is_bounded_and_ordered(mesh):
    # The first host read must occur after two launches. No third submission
    # may happen until the first result has been consumed.
    width = mesh.size * 2
    rows = np.arange((width * 4 + 1) * 8, dtype=np.uint32).reshape(-1, 8)
    x, y = rows[:, ::2], rows[:, 1::2]
    events = []
    outstanding = 0

    class Future:
        def __init__(self, data):
            self.data = data

        def copy_to_host_async(self):
            nonlocal outstanding
            outstanding += 1
            assert outstanding <= 2
            events.append("copy")

        def __array__(self, dtype=None, copy=None):
            nonlocal outstanding
            outstanding -= 1
            events.append("consume")
            return np.asarray(self.data, dtype=dtype)

    def submit(w, a, b):
        events.append("submit")
        assert a.shape == b.shape == (width, 4)
        assert a.dtype == b.dtype == np.int32
        return Future(w + a + b)

    actual = np.concatenate(list(runner.map_batches(submit, 10, x, y, mesh, batch=2)))
    np.testing.assert_array_equal(actual, 10 + x + y)
    assert events[:5] == ["submit", "copy", "submit", "copy", "consume"]
    assert events[-2:] == ["consume", "consume"]
    assert outstanding == 0
    for bad_x, bad_y, batch in [(x, y, 0), (x[:0], y[:0], 2), (x, y[1:], 1)]:
        with pytest.raises(ValueError):
            list(runner.map_batches(submit, 10, bad_x, bad_y, mesh, batch=batch))


@pytest.fixture
def tiny_model(monkeypatch):
    # Keep these synthetic traces local to this fixture.
    runner._compiled_nll.cache_clear()
    runner._compiled_last.cache_clear()
    rng = np.random.default_rng(211)
    table = rng.normal(size=(32, 8)).astype(np.float32)

    def hidden(kind, weights, x, *, remat, reset, block):
        assert kind == "ska" and block == 128 and reset == "none" and not remat
        return weights["embed.weight"][x]

    monkeypatch.setattr(engine, "hidden", hidden)
    yield ({"kind": "ska"}, {"embed.weight": table})
    runner._compiled_nll.cache_clear()
    runner._compiled_last.cache_clear()


def test_compiled_functions_share_graph_but_not_parameters(mesh, tiny_model, monkeypatch):
    # The CPU backend lacks mixed BF16/F32 dot for these tiny last-token
    # shapes. This test checks cache invalidation. Validation uses engine.ce
    # with the production BF16 projector and 2K windows below.
    monkeypatch.setattr(engine, "project", lambda h, table: h @ table.T)
    a = SimpleNamespace(kind="ska", block=128, tile=64, reset="none")
    loss, last = runner.nll_fn(a, mesh), runner.last_fn(a, mesh)
    assert loss is runner.nll_fn(SimpleNamespace(**vars(a)), mesh)
    assert last is runner.last_fn(SimpleNamespace(**vars(a)), mesh)
    a.tile = 128
    assert loss is not runner.nll_fn(a, mesh)
    assert loss is not runner.nll_fn(a, mesh, reset="both")
    a.block, a.kind, a.reset = 64, "siso", "ska"
    assert last is not runner.last_fn(a, mesh)
    # Mutate the caller's args before first trace. Only immutable config
    # values should have been captured. The next weights must still be read.
    inputs = np.arange(72, dtype=np.int32).reshape(9, 8) % 32
    labels = (inputs + 1) % 32
    for fn in (loss, last):

        def score(w):
            return np.concatenate(list(runner.map_batches(fn, w, inputs, labels, mesh)))

        original = score(tiny_model[1])
        changed = score({"embed.weight": np.zeros((32, 8), dtype=np.float32)})
        assert not np.array_equal(original, changed)
        np.testing.assert_array_equal(original, score(tiny_model[1]))


def test_validation_ranges_exactly_reproduce_unsharded(
    mesh, tiny_model, tmp_path, monkeypatch, capsys
):
    # A sparse test file gives the archived byte size without loading the
    # unused region into RAM. Use different offsets for x and its next token.
    path = tmp_path / "train.bin"
    count = 4 * mesh.size + 5
    bank = np.random.default_rng(462).integers(0, 32, size=count * 2048 + 1, dtype="<u4")
    with path.open("wb") as f:
        f.write(bank.tobytes())
        f.truncate(19000089 * 4)
    monkeypatch.setattr(runner, "VAL", runner.digest(path))
    a = SimpleNamespace(kind="ska", val=tmp_path, windows=count, tile=128, block=128, batch=2)
    monkeypatch.setattr(runner, "inference_model", lambda *args: tiny_model)
    budget = runner.validate(a, mesh)
    nominal = json.loads(capsys.readouterr().out)
    assert budget["input_tokens"] == nominal["tokens"] == count * 2048
    width = mesh.size * 2
    assert budget["padded_input_tokens"] == 2048 * width * math.ceil(count / width)
    monkeypatch.setattr(runner, "inference_model", lambda *args: pytest.fail("unnecessary reload"))
    merged = []
    for start, stop in [(0, width), (width, count - 1), (count - 1, count)]:
        a.start, a.stop, a.out = start, stop, tmp_path / f"part-{start}.json"
        result = runner.validate(a, mesh, model=tiny_model)
        assert result["input_tokens"] == (stop - start) * 2048
        assert result["padded_input_tokens"] == 2048 * width * math.ceil((stop - start) / width)
        part = json.loads(a.out.read_text())
        assert part["start"] == start and part["stop"] == stop
        assert len(part["losses"]) == stop - start
        merged.extend(part["losses"])
    expected_nll = np.asarray(merged).mean(dtype=np.float64)
    assert nominal["nll"] == expected_nll
    assert nominal["ppl"] == math.exp(expected_nll)
    with pytest.raises(FileExistsError):
        runner.validate(a, mesh, model=tiny_model)
    with path.open("r+b") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="incorrect validation data"):
        runner.validate(a, mesh, model=tiny_model)


@pytest.mark.parametrize("start,stop", [(-1, 2), (0, 0), (3, 2), (0, 10), (1.0, 2)])
def test_invalid_validation_ranges(mesh, start, stop):
    a = SimpleNamespace(start=start, stop=stop, windows=9)
    with pytest.raises(ValueError, match="window range"):
        runner.validate(a, mesh)
