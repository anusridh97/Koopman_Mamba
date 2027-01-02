"""CPU-only accounting checks for the full CUDA study and a strict wall-time target."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

import eval_budget
from h200_target import estimate

FULL = dict(until=512, max_length=262144)


def test_full_target_and_dominant_phases():
    result = estimate(FULL)
    assert result["critical_path_eval_tokens"] == 2_202_142_720
    assert result["total_hours"] == 23.2346
    assert not result["under_target"]
    assert result["required_eval_tps_per_gpu"] == 150_739
    assert result["evaluation_budget_hours"] == 4.0581
    assert len(result["by_phase"]) == 15
    assert result["by_phase"]["test"]["input_tokens"] == 9 * 2 * 256 * (
        4 * (2 * 262144 - 2048) + 1024
    )
    assert result["by_task"]["validation"]["input_tokens"] == 30 * 9276 * 2048
    models = result["by_model"]
    assert models["ska"]["input_tokens"] == 7_371_063_296
    assert models["siso"] == models["mimo"]
    assert result["by_length"][131072]["critical_path_eval_tokens"] == 536_870_912
    assert result["by_length"][262144]["critical_path_eval_tokens"] == 973_078_528
    for row in result["training_scenarios"]:
        required = row["required_eval_tps_per_gpu"]
        rate = row["training_tps_all_devices"]
        assert estimate(FULL, train_tps=rate, eval_tps=required)["under_target"]
        assert not estimate(FULL, train_tps=rate, eval_tps=required - 1)["under_target"]


def test_pilot_and_unreachable_target():
    result = estimate({})
    assert len(result["by_phase"]) == 7
    assert result["total_hours"] == 4.0097 and result["under_target"]
    assert max(result["by_length"]) == 32768
    assert "ska_extension" not in result["by_phase"]
    assert "mamba_base_load" not in result["by_phase"]
    # Exactly one second training, one second evaluation. Two seconds is
    # not below the requested two-second target.
    tokens = result["critical_path_eval_tokens"]
    boundary = estimate(
        {}, hours=2 / 3600, overhead_hours=0, train_tps=result["training_tokens"], eval_tps=tokens
    )
    assert boundary["required_eval_tps_per_gpu"] == tokens + 1 and not boundary["under_target"]
    impossible = estimate(FULL, hours=6)
    assert impossible["required_eval_tps_per_gpu"] is None
    assert impossible["evaluation_budget_hours"] < 0
    json.dumps(impossible, allow_nan=False)


@pytest.mark.parametrize(
    "until,cap", [(64, 8192), (128, 16384), (128, 65536), (256, 131072), (512, 65536)]
)
@pytest.mark.parametrize("workers", [1, 3, 8])
def test_uneven_shards_and_early_caps(until, cap, workers):
    c = dict(until=until, max_length=cap, parallel_evals=workers, dev_pairs=7, test_pairs=11)
    target = estimate(c, eval_tps=61_500, train_tps=98_000)
    expected = eval_budget.estimate(c, eval_tps=61_500, train_tps=98_000)
    assert target["total_hours"] == expected["sharded"]["total_hours"]
    assert target["by_task"]["probes"]["input_tokens"] == expected["probe_input_tokens"]
    for key in ("by_phase", "by_task", "by_model", "by_length"):
        rows = target[key].values()
        assert (
            sum(r["critical_path_eval_tokens"] for r in rows)
            == expected["sharded"]["critical_path_eval_tokens"]
        )
        assert (
            sum(r["input_tokens"] for r in rows)
            == expected["probe_input_tokens"] + expected["validation_tokens"]
        )


def test_independent_rates_and_cli():
    c = Path(__file__).with_name("cuda-full.example.json")
    data = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                str(c.with_name("h200_target.py")),
                "--config",
                str(c),
                "--hours",
                "11",
                "--train-tps",
                "120000",
                "--eval-tps",
                "85000",
                "--mimo-tps",
                "120000",
                "--ska-tps",
                "90000",
                "--overhead-hours",
                "0.5",
            ]
        )
    )
    assert data["eval_tps_per_gpu_by_model"] == {"ska": 90_000, "mimo": 120_000, "siso": 85_000}
    seconds = 921393152 / 90_000 + 640374784 / 120_000 + 640374784 / 85_000
    assert data["total_hours"] == round((1711276032 / 120_000 + seconds) / 3600 + 0.5, 4)
    assert data["under_target"] == (data["total_hours"] < 11)
    assert data["effective_eval_tps_per_gpu"] == round(2202142720 / seconds, 2)


def test_invalid_inputs():
    for bad in [
        dict(train_tps=0),
        dict(eval_tps=-1),
        dict(ska_tps=float("nan")),
        dict(siso_tps=0),
        dict(mimo_tps=float("inf")),
        dict(hours=0),
        dict(overhead_hours=-1),
    ]:
        with pytest.raises(ValueError):
            estimate(FULL, **bad)
    with pytest.raises(ValueError):
        estimate(dict(cuda_eval_mode="jobs"))
    assert estimate({"backend": "tpu"}) == estimate({"_check": True}) == {}
