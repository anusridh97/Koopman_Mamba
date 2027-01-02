"""Check backbone batching with the historical scalar validation loss."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import validate

torch = pytest.importorskip("torch")
import adapters

W = validate.WINDOW


@pytest.fixture
def case(tmp_path, monkeypatch):
    torch.manual_seed(77)
    model = torch.nn.Module()
    model.embed = torch.nn.Embedding(11, 8)
    model.lm_head = torch.nn.Linear(8, 11)
    model.eval()
    t = np.random.default_rng(3).integers(11, size=W * 32 + 1, dtype=np.uint32)
    monkeypatch.setattr(validate, "_tokens", lambda path: t)
    calls = []
    projection_shapes = []
    model.lm_head.register_forward_pre_hook(
        lambda module, inputs: projection_shapes.append(tuple(inputs[0].shape))
    )

    def execute(name, limit=0, modify=None, count=18):
        calls.clear()
        projection_shapes.clear()

        def hidden(net, kind, x):
            calls.append(len(x))
            h = net.embed(x)
            if modify is not None:
                modify(h)
            return h

        monkeypatch.setattr(adapters, "hidden", hidden)
        path = tmp_path / name
        args = SimpleNamespace(
            val=tmp_path,
            kind="ska",
            start=3,
            stop=3 + count,
            windows=32,
            out=path,
            eval_batch_tokens=limit,
            eval_stats={},
        )
        validate.run(args, model)
        assert set(projection_shapes) == {(512, 8)}
        assert len(json.loads(path.read_text())["losses"]) == count
        return path.read_bytes(), args.eval_stats

    return execute, model, calls, projection_shapes


def test_strict_backbone_batching_and_tail(case):
    execute, _, calls, shapes = case
    dense, stats = execute("dense")
    assert calls == [1] * 18 and stats == {}
    fast, stats = execute("fast", 64 * W)
    assert dense == fast
    assert calls == [8] + [1] * 8 + [8, 1, 1]
    assert len(shapes) == 18 * 4
    assert stats["validation_batch_selected"] == 8
    assert stats["validation_audit_tokens"] == 8 * W
    assert stats["validation_batched_tokens"] == 16 * W
    assert stats["validation_single_tokens"] == 2 * W
    assert stats["validation_oom_count"] == stats["validation_mismatch_count"] == 0
    scalar, stats = execute("scalar", W)
    assert scalar == dense and calls == [1] * 18
    assert stats["validation_audit_tokens"] == 0


def test_shape_mismatch_in_last_window_rejects_batch(case):
    execute, _, calls, _ = case
    dense, _ = execute("dense")

    def mismatch(h):
        if len(h) > 1:
            h[-1, -1, -1] += 1

    fast, stats = execute("rejected", 4 * W, mismatch)
    assert fast == dense and calls == [4] + [1] * (4 + 18)
    assert stats["validation_batch_rejected"] == 4
    assert stats["validation_batch_selected"] == 1
    assert stats["validation_mismatch_count"] == 1
    assert stats["validation_single_tokens"] == 18 * W
    assert stats["validation_batched_tokens"] == 0
    assert stats["validation_audit_tokens"] == 8 * W


def test_oom_retries_and_checks_smaller_width(case):
    execute, _, calls, _ = case
    dense, _ = execute("dense")

    def oom(h):
        if len(h) > 2:
            raise torch.cuda.OutOfMemoryError("simulated")

    fast, stats = execute("reduced", 8 * W, oom)
    assert fast == dense and calls == [8, 4, 2, 1, 1] + [2] * 8
    assert stats["validation_batch_selected"] == 2
    assert stats["validation_oom_count"] == 2
    assert stats["validation_audit_tokens"] == 2 * W


def test_partial_result_discarded_on_head_oom(case):
    execute, model, calls, shapes = case
    dense, _ = execute("dense")

    # A projection fails partway through the second group, after 4 full
    # windows have already been committed and 1 more has been computed.
    def oom(module, inputs):
        if len(shapes) == 22:
            raise torch.cuda.OutOfMemoryError("simulated head allocation")

    model.lm_head.register_forward_pre_hook(oom)
    fast, stats = execute("retry", 4 * W)
    assert fast == dense
    assert calls[:9] == [4, 1, 1, 1, 1, 4, 2, 1, 1]
    assert stats["validation_oom_count"] == 1 and stats["validation_batch_selected"] == 2
    assert stats["validation_batched_tokens"] == 18 * W


def test_no_retry_on_unrelated_error_or_single_oom(case):
    execute, _, calls, _ = case

    def runtime(h):
        raise RuntimeError("broken kernel")

    with pytest.raises(RuntimeError, match="broken kernel"):
        execute("runtime", 2 * W, runtime)
    assert calls == [2]

    def oom(h):
        raise torch.cuda.OutOfMemoryError("simulated")

    with pytest.raises(torch.cuda.OutOfMemoryError):
        execute("oom", 2 * W, oom)
    assert calls == [2, 1]
    for invalid in (-1, True, 0.1):
        with pytest.raises(ValueError, match="eval_batch_tokens"):
            execute("invalid", invalid)
