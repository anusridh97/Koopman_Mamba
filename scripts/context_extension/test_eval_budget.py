"""CPU accounting checks for the CUDA scenarios, independent of checkpoint files."""

import pytest

from eval_budget import estimate


@pytest.mark.parametrize(
    "until,cap,uncached,old_three,old_eight,optimized,critical",
    [
        (64, 32768, 2259173376, 840843264, 520626176, 2031108096, 282396672),
        (512, 262144, 18716966912, 6707183616, 3925196800, 17046978560, 2202142720),
    ],
)
def test_reference_schedules(until, cap, uncached, old_three, old_eight, optimized, critical):
    b = estimate({"until": until, "max_length": cap})
    assert b["uncached_probe_input_tokens"] == uncached
    assert b["probe_input_tokens"] == optimized
    assert b["saved_probe_tokens"] == sum(b["savings_by_source"].values()) == uncached - optimized
    assert b["legacy"]["critical_path_eval_tokens"] == old_three
    assert b["whole_jobs"]["critical_path_eval_tokens"] == old_eight
    assert b["sharded"]["critical_path_eval_tokens"] == critical
    # All the pair counts divide by eight. Only validation has a partial shard.
    assert critical == optimized // 8 + (12 if until == 64 else 30) * 1160 * 2048
    assert b["sharded"]["total_hours"] == (4.0097 if until == 64 else 23.2346)


@pytest.mark.parametrize("workers", [1, 3, 5, 8])
def test_uneven_shards_and_a_capped_grid(workers):
    # All stages from 16 through 128 have the same 16K evaluation ceiling.
    c = {
        "until": 128,
        "max_length": 16384,
        "dev_pairs": 7,
        "test_pairs": 13,
        "parallel_evals": workers,
    }
    result = estimate(c)
    grid = [2048, 4096, 8192, 16384]
    plain = sum(4 * n for n in grid) + 1024
    control = sum(2 * n for n in grid)
    reset = sum(4 * n for n in grid[1:])
    # Three base models, nine at 16, nine at 64 and six at 128. The original
    # extra SKA baseline is fully reused. All 7 dev pairs also run at step 16.
    dev = 2 * ((3 + 9 + 9 + 6) * plain + 12 * control + 8 * reset)
    test = 2 * 9 * plain

    def per_worker(x):
        return max(len(range(i, x, workers)) for i in range(workers))

    expected = dev * per_worker(7) + test * per_worker(13) + 18 * 2048 * per_worker(9276)
    assert result["probe_input_tokens"] == 7 * dev + 13 * test
    assert result["savings_by_source"]["ska_base"] == 7 * 2 * plain
    assert result["sharded"]["critical_path_eval_tokens"] == expected
    assert result["sharded"]["workers"] == workers


def test_extra_baselines_and_rate_override():
    cfg = {"devices": 1, "until": 256, "max_length": 65536}
    b = estimate(cfg, eval_tps=25_000, train_tps=60_000, overhead_hours=0)
    # Only two frozen Mamba-3 models need natural + foil for the new 64K row.
    natural = 1024 + 2 * sum([2048, 4096, 8192, 16384, 32768, 65536])
    assert b["savings_by_source"]["cue_and_load"] == 128 * (12 * natural - 4 * 65536)
    assert b["legacy"] == b["whole_jobs"]
    cost = (
        b["training_tokens"] / 60_000 + (b["probe_input_tokens"] + b["validation_tokens"]) / 25_000
    )
    assert b["sharded"]["total_hours"] == round(cost / 3600, 4)
    for kw in ({"train_tps": 0}, {"eval_tps": float("nan")}, {"overhead_hours": -1}):
        with pytest.raises(ValueError):
            estimate(cfg, **kw)
    assert estimate({"_check": True}) == estimate({"backend": "tpu"}) == {}
