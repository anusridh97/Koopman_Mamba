"""CPU-only checks for single-host costs and JAX final-batch padding."""

import json
from pathlib import Path

import pytest

from tpu_budget import estimate


@pytest.mark.parametrize(
    "name,checks,probes,hours,old_hours,cost,gpu_hours,gpu_cost,threshold",
    [
        ("tpu", 12, 2031108096, 7.2604, 7.5839, 78.41, 4.0097, 96.23, 13.2543),
        ("tpu-full", 30, 17046978560, 40.6388, 43.0075, 438.9, 23.2346, 557.63, 13.7216),
    ],
)
def test_example(name, checks, probes, hours, old_hours, cost, gpu_hours, gpu_cost, threshold):
    config = json.loads(Path(__file__).with_name(name + ".example.json").read_text())
    b = estimate(config, hourly=10.8, h200_hourly=24)
    assert b["probe_input_tokens"] == b["padded_probe_input_tokens"] == probes
    assert b["validation_tokens"] == checks * 9276 * 2048
    assert b["padded_validation_tokens"] == checks * 9280 * 2048
    assert b["total_hours"] == hours
    assert b["uncached"]["total_hours"] == old_hours
    assert b["cost_usd"] == cost
    assert b["h200"]["total_hours"] == gpu_hours
    assert b["h200"]["cost_usd"] == gpu_cost
    assert b["break_even_tpu_hourly_usd"] == threshold


@pytest.mark.parametrize("devices", [1, 2, 4, 8])
def test_partial_batches_for_documents_and_twins(devices):
    # This capped grid never grows after the pilot. Reset references and
    # the duplicate SKA plain base at the later endpoint disappear.
    c = dict(
        devices=devices, parallel_evals=1, dev_pairs=5, test_pairs=7, until=128, max_length=16384
    )
    b = estimate(c)
    lens = [2048, 4096, 8192, 16384]

    def processed(pairs):
        # Simulate the two prompts per document, including the final device batch.
        docs = twins = 0
        for first in range(0, 2 * pairs, devices):
            docs += devices
            remaining = 2 * min(devices, 2 * pairs - first)
            twins += len(range(0, remaining, devices)) * devices
        return docs, twins

    def plain(pairs):
        docs, twins = processed(pairs)
        return sum((2 * docs + twins) * n for n in lens) + 1024 * docs

    docs, twins = processed(5)
    ctrl = 12 * sum(twins * n for n in lens)
    reset = 8 * sum((2 * docs + twins) * n for n in lens[1:])
    dev = 27 * plain(5)
    test = 9 * plain(7)
    assert b["padded_probe_input_tokens"] == dev + test + ctrl + reset
    old_reset = reset + 8 * docs * sum(lens[:-1])
    assert b["uncached"]["padded_probe_input_tokens"] == dev + test + 13 * plain(5) + old_reset
    windows = 9276 if devices <= 2 else 9280
    assert b["padded_validation_tokens"] == 18 * windows * 2048
    assert "cost_usd" not in b and "cost_usd" not in b["h200"]


def test_rates_and_overhead():
    c = dict(until=256, max_length=131072, dev_pairs=9, test_pairs=17)
    b = estimate(
        c,
        train_tps=30_000,
        eval_tps=125_000,
        overhead_hours=0.5,
        hourly=16,
        h200_train_tps=70_000,
        h200_eval_tps=35_000,
        h200_overhead_hours=0,
        h200_hourly=0,
    )
    hours = (
        0.5
        + (
            b["training_tokens"] / 30_000
            + (b["padded_validation_tokens"] + b["padded_probe_input_tokens"]) / 125_000
        )
        / 3600
    )
    assert b["total_hours"] == round(hours, 4)
    assert b["cost_usd"] == round(16 * hours, 2)
    assert b["h200"]["cost_usd"] == b["break_even_tpu_hourly_usd"] == 0
    assert b["h200"]["training_hours"] == round(b["training_tokens"] / 70_000 / 3600, 4)
    assert b["h200"]["evaluation_tps_per_worker"] == 35_000
    for bad in (
        {"train_tps": 0},
        {"eval_tps": -1},
        {"hourly": float("inf")},
        {"overhead_hours": -1},
        {"h200_hourly": float("nan")},
    ):
        with pytest.raises(ValueError):
            estimate(c, **bad)
    with pytest.raises(ValueError):
        estimate(dict(c, parallel_evals=8))
    assert estimate({"backend": "cuda"}) == estimate({"_check": True}) == {}
