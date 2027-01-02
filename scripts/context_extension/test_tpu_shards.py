"""Exercise one-mesh dispatch, interruption recovery and study gates without a TPU."""

from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import pytest

import run
from eval_shards import part_paths, publish
from test_cuda_shards import scientific_output, simulate_scores
from test_run import config
import tpu_shards

pytest_plugins = ["test_run"]


def test_options_and_padding(tmp_path):
    c = config(tmp_path, "tpu")
    del c["tpu_eval_mode"]
    assert run.settings(c)["tpu_eval_mode"] == "sharded"
    for changes in (
        dict(parallel_evals=2),
        dict(tpu_eval_mode="other"),
        dict(cuda_eval_mode="jobs"),
    ):
        with pytest.raises(ValueError):
            run.settings(dict(c, **changes))
    for p in Path(__file__).parent.glob("tpu*.example.json"):
        plan = run.plan(run.settings(json.loads(p.read_text())))
        assert plan["tpu_projection"]["devices"] == 8
        assert plan["probe_input_tokens"] == plan["tpu_projection"]["probe_input_tokens"]
    for width in (1, 2, 4, 8):
        for job, n, divisor in [
            (dict(task="validate", windows=9276, batch=2), 9276, width * 2),
            (
                dict(task="evaluate", pairs=258, lengths=[2**j for j in range(11, 19)]),
                258,
                max(width // 2, 1),
            ),
        ]:
            parts = list(tpu_shards.slices(job, width))
            assert all(s == 0 and a % divisor == 0 for s, a, b in parts)
            assert [i for _, a, b in parts for i in range(a, b)] == list(range(n))
            assert len(parts) > 1


def test_validation_matches_tpu_mean(tmp_path):
    losses = np.random.default_rng(1).uniform(1, 3, 9276).astype(np.float32)
    paths = []
    for _, a, b in tpu_shards.slices(dict(task="validate", windows=9276, batch=2), 8):
        path = tmp_path / str(a)
        publish(path, dict(start=a, stop=b, losses=losses[a:b].tolist()))
        paths.append(path)
    assert tpu_shards.merge_validation(paths, 9276) == math.exp(
        float(losses.mean(dtype=np.float64))
    )
    for bad in (paths[::-1], paths[:-1], paths[:1] + paths):
        with pytest.raises(ValueError):
            tpu_shards.merge_validation(bad, 9276)
    paths[0].write_text('{"start":0,"stop":1,"losses":[NaN]}')
    with pytest.raises(ValueError):
        tpu_shards.merge_validation(paths[:1], 1)


def test_mesh_phase_recovery_preserves_decisions(tmp_path, sim, monkeypatch):
    sim.tpu = True
    c = dict(config(tmp_path, "tpu"), max_length=65536, avg7=str(tmp_path / "avg7"))
    for p in c["bases"].values():
        Path(p).mkdir()
        (Path(p) / "manifest.json").write_text("{}")
    reference = run.execute(dict(c, out=str(tmp_path / "reference" / "study")))
    trained = sim.training.copy()
    sim.training.clear()
    del c["tpu_eval_mode"]
    out = Path(c["out"])
    parts = Counter()
    launches = []
    paused = False

    def process(cmd, log, env, lease):
        nonlocal paused
        if Path(cmd[1]).name != "tpu_shards.py":
            return sim(cmd, log, env, lease)
        work = json.loads(Path(cmd[2]).read_text())
        launches.append(log)
        assert Path(env["JAX_COMPILATION_CACHE_DIR"]).is_dir()
        keys = [(w["job"]["kind"], w["job"]["weights"] or "") for w in work]
        assert keys == sorted(keys)
        for w in work:
            job, a, b = w["job"], w["start"], w["stop"]
            done, dest = part_paths(job, a, b)
            assert not done.exists() and job["devices"] == 8
            assert (
                run.digest(Path(job["weights"] or job["base"]) / "manifest.json")
                == job["weight_hash"]
            )
            done.parent.mkdir(parents=True, exist_ok=True)
            if job["task"] == "validate":
                assert job["batch"] == 2 and a % 16 == 0
                if not paused and a > 0:
                    paused = True
                    raise RuntimeError("interrupt")
                loss = math.log(run.REFERENCE[job["kind"]])
                publish(dest, dict(start=a, stop=b, losses=[loss] * (b - a)))
            else:
                if job["split"] == "test":
                    assert (out / "endpoint.json").is_file() and not job["reuse"]
                if job["reuse"]:
                    assert run.digest(job["reuse"]) == job["reuse_hash"]
                simulate_scores(dest, job, a, b)
                lines = dest.read_text().splitlines()
                header = json.loads(lines[0])
                header["meta"].update(adapter="jax-128", tile=512)
                dest.write_text("\n".join([json.dumps(header), *lines[1:]]) + "\n")
            parts[dest] += 1
            publish(
                done,
                dict(
                    job=job,
                    start=a,
                    stop=b,
                    digest=run.digest(dest),
                    input_tokens=1,
                    padded_input_tokens=2,
                    peak_bytes_in_use=17,
                ),
            )
        log.touch()

    monkeypatch.setattr(run, "run_process", process)
    with pytest.raises(RuntimeError, match="interrupt"):
        run.execute(c)
    assert not sim.training
    result = run.execute(c)
    assert sim.training == trained
    assert scientific_output(result) == scientific_output(reference)
    assert max(parts.values()) == 1
    timings = list((out / "tpu-workers").glob("*/timing.json"))
    # One invocation owns all three architectures at each completed phase.
    assert len(timings) + 1 == len(launches) == 12
    for path in timings:
        stats = json.loads(path.read_text())
        assert stats["workers"] == 1 and stats["devices"] == 8
        assert stats["padded_input_tokens"] == 2 * stats["input_tokens"]
        assert stats["peak_bytes_in_use_per_device"] == 17
    calls = len(launches), sim.calls
    assert run.execute(c) == result and (len(launches), sim.calls) == calls
    smoke = run.execute(c, check_only=True)
    assert smoke["check_only"] and smoke["training_tokens"] == 0
    assert len(launches) == calls[0] + 1
