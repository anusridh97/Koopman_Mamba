"""CPU checks of offline diagnostics against independent operator formulas."""
import json

import pytest
import torch

from koopman_lm.kernels.chol_stats import CholStats
from koopman_lm.modules.seq.ska import SKAModule
from scripts.ska30b.ops import _counts, _guard_codes, _token_metrics, probe_operators

pytestmark = pytest.mark.correctness


@pytest.mark.parametrize("size", (4, 8, 16))
def test_guard_partition(size):
    # Clean, energy alone, trace product alone, both. The last tile is partial.
    keys = torch.zeros(4, 65, 1, 2)
    keys[:, 0, 0, 0] = torch.tensor([2., 0., 20., 20.])
    keys[:, 1, 0, 1] = torch.tensor([2., 0., 2., 0.])
    codes = _guard_codes(keys, .008, size)
    assert codes.flatten().tolist() == [0, 1, 2, 3]
    assert _counts(codes) == dict(blocks=4, fallback_blocks=3, chol_fail=0,
                                  energy_only=1, condition_only=1, both_guards=1)
    assert _counts(_guard_codes(keys[:, :64], .008, size))["blocks"] == 0
    assert _counts(_guard_codes(keys, .008, 0))["blocks"] == 0


def test_analytic_gain_and_expansion():
    x = torch.ones(1, 128, 1, 1)
    t = [64, 127]
    metrics = _token_metrics(x, x, 2 * x, .008, t, 1.05)
    for j, n in enumerate(t):
        gram = n + .0081
        rho = (n - 1) / gram
        for key, expected in dict(token_rho_unscaled=rho, token_rho_exact=1.05 * rho,
                                  token_rho_gt1=1., whiten_gain=gram ** -.5,
                                  operator_gain=1.05 * rho, unwhiten_gain=gram ** -.5,
                                  value_gain=2 * n, query_to_value_gain=2 * n * 1.05 * rho / gram).items():
            assert metrics[key][0, j, 0].item() == pytest.approx(expected, rel=1e-10)


def test_offline_probe_uses_true_beta_and_preserves_state():
    ska = SKAModule(64, 2, rank=32, power_K=1, gamma_value=1.05,
                    inverse_cholesky=True, chol_block_size=8, beta_policy="head_scalar",
                    ridge_eps=.008, layerscale_init=.0046).eval()
    with torch.no_grad():
        ska.beta_logit.copy_(torch.tensor([-8., 8.]))
    hidden = torch.randn(2, 199, 64)
    state = torch.get_rng_state()
    stats = CholStats()
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16), stats.capture():
        record = probe_operators(ska, hidden, max_batch=1, sample_chunks=3)
    json.dumps(record, allow_nan=False)
    assert stats.total_calls == 0
    assert torch.equal(state, torch.get_rng_state())
    assert record["blocks"] == 34
    assert sum(w["blocks"] for w in record["guard_windows"]) == 34
    assert record["sample_positions"] == [64, 127, 128, 191, 192, 198]
    assert record["sample_count"] == len(record["samples"]) == 12
    assert record["beta_sd_token"] == 0
    assert record["beta_lt_001"] == record["beta_gt_099"] == .5
    assert record["per_head"][0]["beta_mean"] < .01
    assert record["per_head"][1]["beta_mean"] > .99
    assert record["token_rho_exact"] == pytest.approx(1.05 * record["token_rho_unscaled"])
    assert record["boundary_abs_error"] < .001
    assert record["sigma_max_unscaled"] <= 1 + 1e-10
    assert record["samples"][-1]["t"] == 198
    assert record["samples"][-1]["beta"] > .99


@pytest.mark.gpu
def test_live_cuda_guard_counts_match_reconstruction():
    ska = SKAModule(1440, 8, rank=32, power_K=1, gamma_value=1.05,
                    inverse_cholesky=True, chol_block_size=8, readout_block_size=64,
                    norm_clip_c=32 ** .5, ridge_eps=.008).cuda().eval()
    for x in (torch.zeros(1, 2048, 1440, device="cuda"),
              torch.randn(1, 2048, 1440, device="cuda")):
        stats = CholStats()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            before = ska(x)
            with stats.capture():
                row = probe_operators(ska, x)
                after = ska(x)
        assert torch.equal(before, after)
        assert stats.total_blocks == row["blocks"] == 1984
        assert stats.fallback_blocks == row["fallback_blocks"]
        assert stats.total_calls == 1
