import importlib.util
import json
from pathlib import Path
import subprocess

import pytest

spec = importlib.util.spec_from_file_location(
    "publish_results", Path(__file__).resolve().parents[1] / "scripts/publish_results.py")
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def write(path, data):
    path.write_text(json.dumps(data) + "\n")


def evaluation(tmp_path):
    out = tmp_path / "eval"
    out.mkdir()
    write(out / "manifest.json", {"checkpoint": {"step": 58000, "model_path": "/private"},
                                 "data": {"sequences": 2, "path": "/private"},
                                 "gpu": {"uuid": "private", "device": "H200"}})
    return out


def test_partial_and_complete(tmp_path):
    out = evaluation(tmp_path)
    path = out / "losses.jsonl"
    path.write_text('{"case":"baseline","sequence":0,"loss":2.0}\n{"torn":')
    status, files = p.eval_snapshot(out)
    assert status["scored_sequences"] == {"baseline": 1}
    assert "private" not in files["manifest.json"] and "torn" not in files["losses.jsonl"]
    write(out / "complete.json", {"seconds": 1})
    with pytest.raises(ValueError):
        p.eval_snapshot(out)
    rows = [{"case": case, "sequence": i, "loss": 2.0}
            for case in p.CASES for i in range(2)]
    rows += [{"case": "baseline_replay", "sequence": 0, "loss": 2.0}]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    write(out / "summary.json", {"cases": {case: {} for case in p.CASES}})
    (out / "report.md").write_text("## Results\n")
    state, files = p.eval_snapshot(out)
    assert state["state"] == "complete" and "report.md" in files


def test_failure_and_training(tmp_path):
    out = evaluation(tmp_path)
    write(out / "failure.json", {"kind": "evaluation_exception"})
    state, _ = p.eval_snapshot(out)
    assert state["failure"] == "evaluation_exception"
    (tmp_path / "train.log").write_text(
        "secret /private\nTraceback (most recent call last):\n"
        "step     42/100 | loss 2.1234 | ppl 8.4 | lr 2.00e-04 | 17.5K tok/s\n"
        "  [ska-health] step 42: radius~1.010 gate~1.00e-03 resid_ratio~2.00e-01 lmin/ridge~0.12\n")
    state, _ = p.training_snapshot(tmp_path)
    assert state["step"] == 42 and state["per_rank_tokens_per_second_estimate"] == 17500
    assert state["ska_health"]["radius"] == 1.01 and "failure" not in state
    assert "private" not in p.dumps(state)
    with (tmp_path / "train.log").open("a") as f:
        f.write("CUDA out of memory\n")
    assert p.training_snapshot(tmp_path)[0]["failure"] == "out_of_memory"


def test_slurm_failure(tmp_path):
    (tmp_path / "job.txt").write_text("123;cluster\n")
    write(tmp_path / "submission.json", {})
    (tmp_path / "eval-123.log").write_text("slurmstepd: job CANCELLED\n")
    s, _ = p.eval_snapshot(tmp_path)
    assert s["state"] == "failure_observed" and s["failure"] == "scheduler_cancelled"


def test_git_publication(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_AUTHOR_NAME", "Test")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "test@example.invalid")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "Test")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "test@example.invalid")
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True)
    run = "example"
    progress = {"status.json": p.dumps({"state": "incomplete", "step": 42})}
    final = {"status.json": p.dumps({"state": "complete", "step": 42}),
             "report.md": "result\n"}
    assert p.publish(str(remote), {run: progress})
    assert not p.publish(str(remote), {run: progress})
    assert p.publish(str(remote), {run: final})
    assert not p.publish(str(remote), {run: progress})
    assert not p.publish(str(remote), {run: final})
    assert p.publish(str(remote), {"another": progress})
    changed = dict(final, **{"report.md": "different\n"})
    with pytest.raises(ValueError, match="Conflicting"):
        p.publish(str(remote), {run: changed})
    text = subprocess.check_output(["git", "--git-dir", str(remote), "show",
                                    "results:published/example/report.md"], text=True)
    assert text == "result\n"


def test_unavailable_and_unsafe(tmp_path):
    with pytest.raises(ValueError):
        p.collect({"runs": {"../escape": {"kind": "training", "path": str(tmp_path)}}})
    with pytest.raises(ValueError):
        p.collect({"runs": {"missing": {"kind": "training", "path": str(tmp_path / "missing")}}})
