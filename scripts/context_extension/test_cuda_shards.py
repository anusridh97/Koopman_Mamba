"""CPU integration checks for the eight-lane scheduler, controls and recovery."""

from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import pytest

import cuda_shards as cuda
import run
from test_run import config

pytest_plugins = ["test_run"]


def cfg(tmp_path):
    c = config(tmp_path)
    del c["cuda_eval_mode"], c["parallel_evals"]
    return dict(c, dev_pairs=8, test_pairs=9, max_length=65536, avg7=str(tmp_path / "avg7"))


def test_defaults_and_distinct_masks(tmp_path, monkeypatch):
    c = run.settings(cfg(tmp_path))
    assert c["cuda_eval_mode"] == "sharded" and c["parallel_evals"] == 8
    for item in (dict(cuda_eval_mode="other"), dict(parallel_evals=9), dict(backend="tpu")):
        with pytest.raises(ValueError):
            run.settings(dict(c, **item))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,2,1,0,1,4,6,5")
    with pytest.raises(ValueError, match="duplicate"):
        run.CudaStudy(c, 0, "abc")
    for path in Path(__file__).parent.glob("cuda*.example.json"):
        plan = run.plan(run.settings(json.loads(path.read_text())))
        assert plan["parallel_evals"] == 8
        projection = plan["cuda_projection"]
        assert plan["probe_input_tokens"] == projection["probe_input_tokens"]
        assert projection["sharded"]["workers"] == 8
        assert projection["sharded"]["total_hours"] < projection["whole_jobs"]["total_hours"]


def test_balanced_ranges_and_bounded_retries():
    for n in [2, 8, 15, 64, 256, 509]:
        parts = list(
            cuda.slices(dict(task="evaluate", pairs=n, lengths=[2**i for i in range(11, 19)]), 8)
        )
        assert [p for _, start, stop in parts for p in range(start, stop)] == list(range(n))
        assert all(1 <= b - a <= 4 for _, a, b in parts)
        counts = Counter(s for s, a, b in parts for _ in range(a, b))
        assert len(counts) == min(n, 8)
        assert max(counts.values()) - min(counts.values()) <= 1


class FakeGPUs:
    def __init__(self, other):
        self.other = other
        self.devices = defaultdict(set)
        self.work = []
        self.pause = True

    def __call__(self, cmd, log, env, lease):
        if Path(cmd[1]).name != "cuda_shards.py":
            return self.other(cmd, log, env, lease)
        slot = env["CUDA_VISIBLE_DEVICES"]
        tasks = json.loads(Path(cmd[2]).read_text())
        weights = [t["job"]["weights"] or "" for t in tasks]
        assert weights == sorted(weights)
        assert len({t["job"]["kind"] for t in tasks}) == 1
        for t in tasks:
            job = t["job"]
            k = job["kind"]
            self.devices[job["root"]].add(slot)
            a, b = t["start"], t["stop"]
            done, dest = cuda.part_paths(job, a, b)
            assert not done.exists()
            done.parent.mkdir(parents=True, exist_ok=True)
            if job["weights"]:
                assert job["weight_hash"] == run.digest(job["weights"])
                assert t["weight_stamp"] == cuda.stamp(job["weights"])
            if job["task"] == "validate":
                loss = 2048 * math.log(run.REFERENCE[k])
                cuda.publish(dest, dict(start=a, stop=b, losses=[loss] * (b - a)))
            else:
                if job["split"] == "test":
                    root = next(p for p in log.parents if p.name == "study")
                    assert json.loads((root / "endpoint.json").read_text())["schedule"] == "ladder"
                    assert not job["reuse"]
                    if self.pause and slot == "2" and k == run.KINDS[0]:
                        self.pause = False
                        raise RuntimeError("lost GPU")
                if job["reuse"]:
                    prior = Path(job["reuse"])
                    assert job["reuse_hash"] == run.digest(prior)
                    hdr = run.read(prior)[0]
                    assert hdr["meta"]["arm"] == job["arm"]
                    if k != "ska" and job["arm"] == "base" and job["records"] == 32:
                        assert hdr["meta"]["cue"] and hdr["lengths"] == job["lengths"]
                simulate_scores(dest, job, a, b)
            self.work.append((job, a, b))
            cuda.publish(
                done,
                dict(
                    job=job,
                    start=a,
                    stop=b,
                    digest=run.digest(dest),
                    input_tokens=1,
                    peak_allocated_bytes=0,
                ),
            )
        log.touch()


def simulate_scores(dest, job, a, b):
    meta = {
        key: job[key]
        for key in (
            "kind",
            "readout",
            "signature",
            "seed",
            "split",
            "records",
            "cue",
            "arm",
            "step",
            "reset",
            "weight_hash",
            "lr",
        )
    }
    meta.update(tokenizer_hash="tok", script="s", adapter="a")
    gain = dict(base=0, reset=0, direct=0.01, ladder=0.03)[job["arm"]]
    with dest.open("w") as f:
        print(json.dumps(dict(meta=meta, lengths=job["lengths"], pairs=job["pairs"])), file=f)
        for j in range(2 * a, 2 * b):
            for n in job["lengths"]:
                row = dict(
                    doc=j,
                    pair=j // 2,
                    length=n,
                    nll=2.0,
                    depth=0.25,
                    lag=n // 2,
                    short_gain=0.1,
                    half_gain=gain,
                    swap_gain=0.2,
                    acc8=0.8,
                    both=0.7,
                    top1=0.2,
                    margin=0.75,
                )
                print(json.dumps(row), file=f)
        print(json.dumps(dict(complete=True)), file=f)


def scientific_output(obj):
    if isinstance(obj, dict):
        return {k: scientific_output(v) for k, v in obj.items() if k != "files"}
    if isinstance(obj, list):
        return [scientific_output(v) for v in obj]
    if isinstance(obj, float):
        return round(obj, 10)
    return obj


def test_recovery_and_decisions_match_reference(sim, tmp_path, monkeypatch):
    c = cfg(tmp_path)
    legacy = tmp_path / "old" / "study"
    expected = run.execute(dict(c, cuda_eval_mode="jobs", parallel_evals=3, out=str(legacy)))
    trained = sim.training.copy()
    sim.training.clear()
    hw = FakeGPUs(sim)
    monkeypatch.setattr(run, "run_process", hw)
    with pytest.raises(RuntimeError, match="lost GPU"):
        run.execute(c)
    result = run.execute(c)
    assert sim.training == trained
    assert scientific_output(result) == scientific_output(expected)
    out = Path(c["out"])

    def controls(p):
        return scientific_output(json.loads((p / "controls.json").read_text()))

    assert controls(out) == controls(legacy)
    slots = set("23456789")
    assert all(devices == slots for devices in hw.devices.values())
    assert all(
        job["reuse"]
        for job, _, _ in hw.work
        if job.get("cue") or job.get("records") == 32 or job.get("reset", "none") != "none"
    )
    assert len({(job["root"], a, b) for job, a, b in hw.work}) == len(hw.work)
    assert sum(b - a for j, a, b in hw.work if j.get("split") == "test") == 9 * 9
    assert sum(b - a for j, a, b in hw.work if j["task"] == "validate") == 18 * 9276
    assert list((out / "cuda-workers").glob("*/timing.json"))
    calls = (len(hw.work), sim.calls)
    assert result == run.execute(c)
    assert calls == (len(hw.work), sim.calls)
    path = next((out / "test").glob("*/*/plain/evaluate/scores.jsonl"))
    path.write_text("corrupted")
    with pytest.raises(ValueError, match="modified evaluation"):
        run.execute(c)


def test_check_only_and_invalid_shards(sim, tmp_path, monkeypatch):
    hw = FakeGPUs(sim)
    monkeypatch.setattr(run, "run_process", hw)
    c = cfg(tmp_path)
    check = run.execute(c, check_only=True)
    assert not sim.training and not sim.tests
    assert set(check["models"]) == set(run.KINDS)
    assert sum(b - a for j, a, b in hw.work if j["task"] == "validate") == 24
    assert sum(b - a for j, a, b in hw.work if j["task"] == "evaluate") == 6
    job = next(j for j, _, _ in hw.work if j["task"] == "evaluate")
    parts = [(a, b, cuda.verify_part(job, a, b)) for _, a, b in cuda.slices(job, 8)]
    dest = tmp_path / "bad.jsonl"
    for invalid in [parts[:1], parts[::-1], parts[:1] * 2]:
        with pytest.raises(ValueError):
            cuda.merge_scores(invalid, dest, job)
        assert not dest.exists()
    with pytest.raises(ValueError, match="identity"):
        cuda.merge_scores(parts, dest, dict(job, seed=72))
    path = parts[1][2]
    rows = path.read_text().splitlines()
    rows[1] = rows[2]
    path.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="row order"):
        cuda.merge_scores(parts, dest, job)
    with pytest.raises(ValueError, match="changed shard"):
        cuda.verify_part(job, 1, 2)
