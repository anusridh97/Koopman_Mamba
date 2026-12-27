"""CPU coverage of the bitwise checker's full and default CUDA test plans."""
from itertools import product

import pytest

from scripts import check_chol_bitwise as check


@pytest.mark.parametrize("argv", [[], ["--sweep"], ["--remaining"]])
def test_shape_plan(monkeypatch, argv):
    observed = {}

    def collect(label, run, before, after, mixed=None):
        assert label not in observed
        observed[label] = (run, mixed)

    monkeypatch.setattr(check, "compare", collect)
    monkeypatch.setattr(check, "fp32", lambda size, mixed, seed, batch: (batch, size, mixed, seed))
    monkeypatch.setattr(check, "bf16", lambda batch, size: (batch, size))
    args = check._parse_args(argv)
    check._run_shapes(None, None, sweep=args.sweep, remaining=args.remaining)

    expected = {}
    for b, s in product((2, 4, 8) if argv else (2,), (4, 8, 16)):
        for seed in (17, 43, 72):
            expected[f"FP32 B{b} T2048 H8 S{s} seed={seed}"] = ((b, s, False, seed), False)
        expected[f"FP32 mixed B{b} T139 H3 S{s}"] = ((b, s, True, 17), True)
        if argv or s == 8:
            expected[f"BF16 SKABlock B{b} T2048 S{s}"] = ((b, s), None)
    if args.remaining:
        expected = {k: v for k, v in expected.items()
                    if not k.startswith(("FP32 B2 ", "FP32 mixed B2 ", "BF16 SKABlock B2 T2048 S8"))}
        assert len(expected) == 32
    assert observed == expected
