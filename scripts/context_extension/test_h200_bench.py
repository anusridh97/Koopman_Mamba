"""No CUDA, paid work, or training files required to exercise the A/B driver."""

import json
from pathlib import Path

import numpy as np
import pytest

import eval_shards
import h200_bench as bench
import run
from test_cuda_shards import simulate_scores
from test_run import config

pytest_plugins = ["test_run"]


def template(tmp_path):
    return dict(
        config(tmp_path),
        cuda_eval_mode="sharded",
        parallel_evals=8,
        until=64,
        max_length=8192,
        eval_batch_tokens=32768,
        ska_eval_fast=True,
    )


def test_offline_plan_and_guards(tmp_path, capsys):
    cfg = template(tmp_path)
    p = tmp_path / "config.json"
    p.write_text(json.dumps(cfg))
    bench.main(["--config", str(p)])
    result = json.loads(capsys.readouterr().out)
    assert result["lengths"] == [4096, 8192]
    assert result["logical_inputs_per_phase"] == 16 * 3 * (4 * (4096 + 8192) + 2048)
    assert not Path(result["out"]).exists()
    for kw in [
        dict(devices=4, parallel_evals=4),
        dict(parallel_evals=3),
        dict(ska_eval_fast=False, eval_batch_tokens=0),
        dict(cuda_eval_mode="jobs"),
        dict(data=str(tmp_path / "study.bench")),
    ]:
        with pytest.raises(ValueError):
            bench.settings(dict(cfg, **kw))
    full = bench.plan(bench.settings(dict(cfg, until=512, max_length=262144)))
    assert full["lengths"] == [131072, 262144]
    assert full["logical_inputs_per_phase"] == 16 * 3 * (4 * (131072 + 262144) + 65536 + 2048)


@pytest.fixture
def trial(tmp_path, sim, monkeypatch):
    c = bench.settings(template(tmp_path))
    data = Path(c["data"])
    data.mkdir()
    np.zeros((16, 8193), dtype="<u4").tofile(data / "dev.bin")
    (data / "dev.ids").write_text("fixture")
    dev = dict(
        rows=16,
        length=8192,
        sha256=run.digest(data / "dev.bin"),
        index=run.digest(data / "dev.ids"),
    )
    (data / "manifest.json").write_text(
        json.dumps(dict(version=1, tokenizer=run.TOKENIZER, files=dict(dev=dev)))
    )
    for dest in [
        Path(c["tokenizer"]) / "tokenizer.json",
        Path(c["mamba_repo"]) / "mamba_ssm/models/mixer_seq_simple.py",
    ]:
        dest.parent.mkdir(parents=True)
        dest.write_text("{}")
    for kind, name in c["bases"].items():
        path = Path(name)
        path.mkdir()
        for filename in (
            ("meta.pt", "model.pt") if kind == "ska" else ("config.json", "pytorch_model.bin")
        ):
            (path / filename).write_text(kind)
        monkeypatch.setitem(run.WEIGHTS, kind, run.digest(path / filename))
    state = dict(fail=None, reference=[], optimized=[])

    def launch(cmd, log, env, lease):
        if Path(cmd[1]).name == "preflight.py":
            return sim(cmd, log, env, lease)
        assert Path(cmd[1]).name == "cuda_shards.py"
        (item,) = json.loads(Path(cmd[2]).read_text())
        job = item["job"]
        assert job["split"] == "dev" and job["arm"] == "base" and job["pairs"] == 8
        opt = bool(job["eval_batch_tokens"])
        assert bool(job["ska_eval_fast"]) == opt
        state["optimized" if opt else "reference"].append(env["CUDA_VISIBLE_DEVICES"])
        if opt and state["fail"] == "interrupt":
            raise RuntimeError("interrupt")
        a, b = item["start"], item["stop"]
        assert b == a + 1
        done, dest = eval_shards.part_paths(job, a, b)
        dest.parent.mkdir(parents=True)
        simulate_scores(dest, job, a, b)
        if opt and state["fail"] == "parity":
            dest.write_text(dest.read_text().replace('"nll": 2.0', '"nll": 3.0'))
        eval_shards.publish(
            done,
            dict(
                job=job,
                start=a,
                stop=b,
                digest=run.digest(dest),
                optimization=dict(probe_batched_tokens=123 if opt else 0, lengths={}),
                seconds=0.00001,
                input_tokens=2 * (4 * (4096 + 8192) + 2048),
                peak_allocated_bytes=138,
            ),
        )
        log.touch()

    monkeypatch.setattr(run, "run_process", launch)
    return c, state


def test_interruption_and_resume(trial, sim):
    c, state = trial
    state["fail"] = "interrupt"
    with pytest.raises(RuntimeError, match="interrupt"):
        bench.execute(c)
    state["fail"] = None
    state["optimized"].clear()
    output = bench.execute(c)
    assert output["exact_parity"] and output["phase_speedup"] > 0
    assert output["optimized"]["by_model"]["ska"]["optimization"]["probe_batched_tokens"] == 8 * 123
    assert len(state["reference"]) == len(state["optimized"]) == 24
    assert len(set(state["optimized"])) == 8
    assert bench.execute(c) == output
    assert len(state["reference"]) == len(state["optimized"]) == 24
    assert not sim.training and not sim.tests
    Path(output["optimized"]["timing"]).unlink()
    with pytest.raises(ValueError, match="timing"):
        bench.execute(c)


def test_reject_different_scores(trial):
    c, state = trial
    state["fail"] = "parity"
    with pytest.raises(ValueError, match="speed comparison withheld"):
        bench.execute(c)
    assert not (Path(c["out"]) / "summary.json").exists()


def test_reject_invalid_timings():
    for value in [None, True, 0, -1, float("nan"), float("inf")]:
        with pytest.raises(ValueError, match="timing"):
            bench.seconds({"seconds": value})


def test_extrapolation_preserves_full_config(trial):
    import h200_target

    c, _ = trial
    result = bench.execute(c)
    full = dict(c, dev_pairs=64, test_pairs=256)
    rates = h200_target.calibrated_rates(full, result)
    estimate = h200_target.estimate(full, **rates)
    assert estimate["by_phase"]["test"]["input_tokens"] == 9 * 2 * 256 * (
        4 * (2048 + 4096 + 8192) + 1024
    )
    assert rates["ska_tps"] == result["optimized"]["by_model"]["ska"]["slowest_lane_tps"]
    for update in (
        dict(exact_parity=False),
        dict(lengths=[131072, 262144]),
        dict(readout=0),
        dict(test=True),
    ):
        with pytest.raises(ValueError):
            h200_target.calibrated_rates(full, dict(result, **update))
