"""Compare native and grouped scoring through the worker's actual scoring path."""

import json

import pytest
import torch

import adapters
import cuda_shards
from test_cuda_worker import item
from h200_eval import Prefill

pytest_plugins = ["test_evaluate", "test_cuda_worker"]


def batch_hidden(net, kind, ids, reset="none"):
    return torch.cat([net.hidden(kind, x, reset) for x in ids.split(1)])


@pytest.mark.parametrize(
    "changes,prior",
    [
        ({}, None),
        (dict(split="test", start=1, stop=3), None),
        (dict(lengths=[2048, 8192]), None),
        (dict(reset="mamba", lengths=[4096, 8192]), None),
        (dict(reset="both", lengths=[4096, 8192]), [2048, 4096]),
        (dict(reset="ska", lengths=[4096, 8192]), [2048]),
        (dict(reset="last2", lengths=[4096, 8192]), [2048, 4096, 8192]),
        (dict(cue=True), [2048, 4096]),
        (dict(records=32), [2048, 4096, 8192]),
        ({}, [2048, 4096]),
        ({}, [2048, 4096, 8192]),
    ],
)
def test_grouped_exact(run, monkeypatch, changes, prior):
    execute, _, _ = run
    opts = dict(changes)
    if prior:
        opts["reuse"], _ = execute("prior", lengths=prior)
    dense, calls = execute("dense", **opts)
    monkeypatch.setattr(adapters, "hidden", batch_hidden)
    stats = {}
    grouped, seen = execute("grouped", eval_batch_tokens=524288, eval_stats=stats, **opts)
    assert dense.read_bytes() == grouped.read_bytes()
    logical = sum(n * count for (_, n), count in calls.items())
    physical = sum(n * count for (_, n), count in seen.items())
    assert sum(x["input_tokens"] for x in stats["lengths"].values()) == logical
    assert stats["probe_single_tokens"] + stats["probe_batched_tokens"] == logical
    assert stats["probe_audit_tokens"] == physical - logical
    assert not logical or stats["probe_batched_tokens"] > 0


@pytest.mark.parametrize("failure", ["mismatch", "oom", "unrelated", "scalar_oom"])
def test_guarded_batches(run, monkeypatch, failure):
    execute, _, _ = run
    dense, _ = execute("dense")

    def fail(net, kind, ids, reset="none"):
        if failure == "unrelated":
            raise RuntimeError("kernel problem")
        if failure == "scalar_oom" or (failure == "oom" and len(ids) > 2):
            raise torch.cuda.OutOfMemoryError("simulated")
        h = batch_hidden(net, kind, ids, reset)
        if len(ids) > 1 and failure == "mismatch":
            h[-1, -1] += 1
        return h

    monkeypatch.setattr(adapters, "hidden", fail)
    stats = {}

    def compare():
        return execute("candidate", eval_batch_tokens=524288, eval_stats=stats)

    if failure == "scalar_oom":
        with pytest.raises(torch.cuda.OutOfMemoryError):
            compare()
    elif failure == "unrelated":
        with pytest.raises(RuntimeError, match="kernel problem"):
            compare()
    else:
        fast, _ = compare()
        assert dense.read_bytes() == fast.read_bytes()
        if failure == "mismatch":
            assert stats["probe_mismatches"] and not stats["probe_batched_tokens"]
        else:
            assert stats["probe_oom_count"] and stats["probe_batched_tokens"]


def test_worker_rechecks_after_weight_load(case, monkeypatch):
    base, direct, _, _ = case
    monkeypatch.setattr(adapters, "hidden", batch_hidden)
    jobs = [dict(x, eval_batch_tokens=524288, ska_eval_fast=True) for x in (base, base, direct)]
    work = [item(job, i % 2, i % 2 + 1) for i, job in enumerate(jobs)]
    cuda_shards.worker(work)
    audits = []
    for w in work:
        done, _ = cuda_shards.part_paths(w["job"], w["start"], w["stop"])
        stats = json.loads(done.read_text())["optimization"]
        audits.append(stats["probe_audit_tokens"])
        assert stats["probe_batched_tokens"] == 2 * (4 * 4096 + 2048)
    assert audits[0] == audits[2] > 0 and audits[1] == 0


def test_cap_per_kind(run):
    from types import SimpleNamespace

    _, _, model = run
    for kind, expected in (("ska", [8, 2, 1, 1]), ("mimo", [8, 8, 4, 2]), ("siso", [8, 8, 4, 2])):
        engine = Prefill(SimpleNamespace(kind=kind, eval_batch_tokens=524288), model)
        assert [engine.width(n, "none") for n in [4096, 65536, 131072, 262144]] == expected


def test_length_rate_uses_device_seconds():
    def receipt(seconds, n, kind):
        row = dict(input_tokens=n, seconds=seconds)
        return dict(
            job=dict(kind=kind), optimization=dict(lengths={"4096": row}), peak_allocated_bytes=3
        )

    rates = cuda_shards.performance(
        [receipt(2, 20, "mimo"), receipt(3, 80, "mimo"), receipt(3, 90, "ska")]
    )
    profile = rates["probes_by_model_and_length"]
    assert profile["mimo"]["4096"]["logical_tokens_per_worker_second"] == 20
    assert profile["ska"]["4096"]["logical_tokens_per_worker_second"] == 30


def test_sharded_flags_and_planner():
    from pathlib import Path
    import run as driver

    cfg = json.loads(Path(__file__).with_name("cuda-full.example.json").read_text())
    plan = driver.plan(driver.settings(cfg))
    assert plan["target_12h"]["required_eval_tps_per_gpu"] == 150739
    for option in (
        dict(eval_batch_tokens=-1),
        dict(eval_batch_tokens=True),
        dict(eval_batch_tokens=524289),
        dict(ska_eval_fast=1),
        dict(cuda_eval_mode="jobs"),
    ):
        with pytest.raises(ValueError):
            driver.settings(dict(cfg, **option))
    del cfg["eval_batch_tokens"], cfg["ska_eval_fast"]
    legacy = driver.settings(cfg)
    assert legacy["eval_batch_tokens"] == 0 and not legacy["ska_eval_fast"]
    for key in ("maximum_train_tokens", "validation_tokens", "probe_input_tokens", "dev_lengths"):
        assert plan[key] == driver.plan(legacy)[key]
