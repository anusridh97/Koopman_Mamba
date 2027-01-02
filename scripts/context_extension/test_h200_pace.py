"""Synthetic training and evaluation receipts, no accelerator or data access."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

import h200_pace
from h200_target import estimate
from plan import BATCH, STAGES


def save(path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(item))


def output(phase, until):
    names = {
        "dev_base": "dev/64/ska-base/plain/evaluate",
        "ska_extension": f"dev/{until}/ska-base/plain/evaluate",
        "controls": f"dev/{until}/ska-base/mamba/evaluate",
        "mamba_base_load": f"dev/{until}/siso-base/load/evaluate",
        "test": f"test/{until}/siso-base/plain/evaluate",
        "validation_base": "ska/base-0/validate",
    }
    if phase in names:
        return names[phase]
    name, s = phase.split("_")
    if name == "validation":
        return f"mimo/direct-{s}/validate"
    assert name == "dev"
    return f"dev/{s}/mimo-direct-{s}/plain/evaluate"


def populate(out, until=512, complete=False):
    cfg = dict(backend="cuda", devices=8, parallel_evals=8, until=until, max_length=262144)
    save(out / "run.json", dict(config=cfg))
    plan = estimate(cfg)
    for step, _ in STAGES:
        if step > (until if complete else 16):
            break
        for k in ("ska", "siso", "mimo"):
            for arm in ("direct", "reset", "ladder") if step <= 64 else ("reset", "direct"):
                folder = out / k / f"{arm}-{step}" / "train"
                save(
                    folder / "done.json",
                    dict(result=f"step-{step:04}.pt", seconds=20 if k == "ska" else 10),
                )
    for i, (name, counts) in enumerate(plan["by_phase"].items()):
        if not complete and name not in ("validation_base", "dev_base", "dev_16"):
            continue
        folder = out / "cuda-workers" / ("phase-" + name)
        save(
            folder / "timing.json",
            dict(
                seconds=10 * (i + 1),
                devices=8,
                workers=8,
                roots=[str(out / output(name, until))],
                input_tokens=counts["input_tokens"],
            ),
        )
    return cfg, plan


def test_partial_projection_and_cli(tmp_path):
    _, plan = populate(tmp_path)
    got = h200_pace.report(tmp_path, extra_hours=1.5)
    assert got["training_tokens"] == 9 * 16 * BATCH
    assert got["training_seconds"] == 120
    assert got["observed_training_tps"] == 9 * 16 * BATCH / 120
    assert got["observed_max_probe_length"] == 32768
    phase_tokens = [
        plan["by_phase"][k]["input_tokens"] for k in ("validation_base", "dev_base", "dev_16")
    ]
    assert got["evaluation_tokens"] == sum(phase_tokens)
    assert got["evaluation_seconds"] == 60
    assert got["observed_evaluation_tps_per_gpu"] == sum(phase_tokens) / 60 / 8
    total = (
        plan["training_tokens"] * 120 / (9 * 16 * BATCH) + 17616896000 * 60 / sum(phase_tokens)
    ) / 3600 + 1.5
    assert got["projected_hours"] == pytest.approx(total)
    assert got["under_target"] == (total < 12)
    assert any("longest" in w for w in got["warnings"])
    cli = subprocess.check_output(
        [
            sys.executable,
            str(Path(h200_pace.__file__)),
            "--out",
            str(tmp_path),
            "--hours",
            "12",
            "--extra-hours",
            "1.5",
        ],
        text=True,
    )
    assert json.loads(cli) == got


@pytest.mark.parametrize("until", [64, 128, 256, 512])
def test_all_through_cap_receipts_and_strict_deadline(tmp_path, until):
    _, plan = populate(tmp_path, until=until, complete=True)
    save(tmp_path / "summary.json", dict(stage=until, test={}))
    save(tmp_path / "endpoint.json", dict(step=until))
    got = h200_pace.report(tmp_path, extra_hours=1)
    assert got["training_tokens"] == plan["training_tokens"]
    assert got["by_phase"].keys() == plan["by_phase"].keys()
    assert got["evaluation_tokens"] == got["planned_evaluation_tokens"]
    actual = 1 + (got["training_seconds"] + got["evaluation_seconds"]) / 3600
    assert got["projected_hours"] == pytest.approx(actual)
    assert got["warnings"] == [] and got["under_target"]
    assert h200_pace.report(tmp_path, extra_hours=1, hours=1)["under_target"] is False
    assert h200_pace.report(tmp_path, extra_hours=0)["warnings"]


@pytest.mark.parametrize(
    "issue",
    [
        "missing",
        "interrupted",
        "retry",
        "partial",
        "late",
        "short",
        "check",
        "invalid",
        "duplicate",
        "workers",
    ],
)
def test_incomplete_timing_suppresses_projection(tmp_path, issue):
    cfg, _ = populate(tmp_path)
    workers = tmp_path / "cuda-workers"
    phase = workers / "phase-dev_16" / "timing.json"
    t = json.loads(phase.read_text())
    if issue == "missing":
        phase.unlink()
    elif issue == "interrupted":
        (workers / "phase-running").mkdir()
    elif issue == "retry":
        for i in (1, 2):
            (tmp_path / "ska" / "direct-16" / "train" / f"attempt-{i}").mkdir()
    elif issue == "partial":
        save(phase, dict(t, input_tokens=t["input_tokens"] - 1))
    elif issue == "late":
        save(tmp_path / "summary.json", dict(stage=64, test={}))
    elif issue == "short":
        save(tmp_path / "endpoint.json", dict(step=128))
    elif issue == "check":
        save(tmp_path / "run.json", dict(config=dict(cfg, _check=True)))
    elif issue == "invalid":
        save(phase, dict(t, seconds=float("nan")))
    elif issue == "duplicate":
        save(workers / "phase-duplicate" / "timing.json", t)
    elif issue == "workers":
        save(phase, dict(t, workers=3))
    got = h200_pace.report(tmp_path)
    assert got["projected_hours"] is got["under_target"] is None and got["warnings"]
    json.dumps(got, allow_nan=False)


def test_unavailable_or_untimed(tmp_path):
    assert h200_pace.report(tmp_path)["projected_hours"] is None
    save(tmp_path / "run.json", dict(config=dict(backend="cuda", devices=8)))
    got = h200_pace.report(tmp_path)
    assert got["observed_training_tps"] is got["observed_evaluation_tps_per_gpu"] is None
    assert got["training_tokens"] == got["evaluation_tokens"] == 0
    with pytest.raises(ValueError):
        h200_pace.report(tmp_path, hours=-1)
    with pytest.raises(ValueError):
        h200_pace.report(tmp_path, extra_hours=float("nan"))


def test_missing_earlier_phase_and_training_stage(tmp_path):
    populate(tmp_path)
    folder = tmp_path / "cuda-workers" / "phase-validation_base"
    (folder / "timing.json").unlink()
    folder.rmdir()
    (tmp_path / "ska" / "ladder-16" / "train" / "done.json").unlink()
    got = h200_pace.report(tmp_path)
    assert got["projected_hours"] is None
    assert any("earlier" in w for w in got["warnings"])
    assert any("training stage" in w for w in got["warnings"])


@pytest.mark.parametrize("seconds", [43199, 43200, 43201])
def test_wall_clock_one_shot_vs_restart(tmp_path, monkeypatch, seconds):
    import run

    cfg, _ = populate(tmp_path, complete=True)
    cfg.update(out=str(tmp_path), dev_pairs=64, test_pairs=256)
    study = run.CudaStudy(cfg, 0, "fixture")
    monkeypatch.setattr(run.time, "monotonic", lambda: seconds)
    study.launch_time = 0
    study.resumed = False
    save(tmp_path / "endpoint.json", dict(step=512))
    save(tmp_path / "summary.json", dict(stage=512, test={}))
    path = tmp_path / "h200-pace.json"
    study.update_pace()
    data = json.loads(path.read_text())
    assert data["completed_full_study_under_12h"] is (seconds < 43200)
    assert data["full_study_wall_hours"] == seconds / 3600
    assert data["projected_hours"] == pytest.approx(seconds / 3600)
    study.resumed = True
    study.update_pace()
    assert json.loads(path.read_text()) == data
    path.unlink()
    study.update_pace()
    resumed = json.loads(path.read_text())
    assert resumed["under_target"] is None
    assert "completed_full_study_under_12h" not in resumed
    study.resumed = False
    save(tmp_path / "summary.json", dict(stage=128, test={}))
    study.update_pace()
    assert "completed_full_study_under_12h" not in json.loads(path.read_text())
