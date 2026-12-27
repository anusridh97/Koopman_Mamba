"""CPU replay of the mandatory single-H200 benchmark and its audit."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import bench_one_h200 as bench
from scripts import check_chol_bitwise, probe_pdbs
from koopman_lm.kernels.chol_stats import CholStats


@pytest.mark.parametrize("remaining", [True, False])
def test_complete_screen_and_audit(tmp_path, monkeypatch, remaining):
    # Use the real model/config paths and parity plan, stub only the expensive operations.
    monkeypatch.setattr(check_chol_bitwise, "copy_baseline", lambda path: None)
    bench.prepare(tmp_path, remaining)
    monkeypatch.setattr(check_chol_bitwise, "fp32", lambda *args: None)
    monkeypatch.setattr(check_chol_bitwise, "bf16", lambda *args: None)
    labels = [] if remaining else ["PASS jitter retry"]
    monkeypatch.setattr(check_chol_bitwise, "compare", lambda label, *a, **kw: labels.append(f"PASS {label} |"))
    check_chol_bitwise._run_shapes(None, None, sweep=not remaining, remaining=remaining)
    seen = []

    def fake_run(cmd, stdout, stderr):
        if "scripts/check_chol_bitwise.py" in cmd:
            assert ("--remaining" if remaining else "--sweep") in cmd
            print(*labels, sep="\n", file=stdout)
        elif "pytest" in cmd:
            assert not remaining
            print("95 passed", file=stdout)
        elif "scripts/analyze_h200_launches.py" in cmd:
            print(*cmd[3:], file=stdout)
        elif cmd[:2] == ["nsys", "stats"]:
            print("forward,1,2\nbackward,1,2\noptimizer,1,2", file=stdout)
        else:
            index = next(i for i, a in enumerate(cmd) if a.endswith("probe_pdbs.py"))
            args = probe_pdbs._parse_args(cmd[index+1:], 1)
            cfg = probe_pdbs._model_config(args)
            (b, accum), = args.plans
            s, r = cfg.ska_chol_block_size, cfg.ska_readout_block_size
            assert b * accum == 32 and args.seq == 2048 and args.deterministic and args.warmup == 5
            pinned = "reference" in Path(cmd[index]).parts
            seen.append((b, r, s, pinned, args.nsys, len(cfg.ska_layer_indices)))
            if args.nsys:
                assert args.steps == 2 and cmd[:2] == ["nsys", "profile"]
                out = next(v.split("=", 1)[1] for v in cmd if v.startswith("--output="))
                Path(out + ".nsys-rep").write_bytes(b"trace")
            else:
                assert args.steps == 20
            if (b, s) == (8, 4):
                print("  8  OOM", file=stdout)
                return SimpleNamespace(returncode=0)
            print("world=1 precision=bf16 seq=2048 params=1,501,551,805", file=stdout)
            print(f"d_model={cfg.d_model} layers={cfg.n_layers} ska_layers={len(cfg.ska_layer_indices)} "
                  f"readout_block_size={r} chol_block_size={s}", file=stdout)
            print(f"deterministic=True warmup=5 steps={args.steps}", file=stdout)
            if s:
                counters = CholStats(total_blocks=32 * 8 * 10 * (1984 // s) * args.steps,
                                     total_calls=accum * 10 * args.steps)
                print(f"[ska-chol] timed pdbs={b} {counters.summary()}", file=stdout)
            print(f"{b} {accum} 32 45.94 48.00 46.00 4.0000 16,384 16,384", file=stdout)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    bench.Suite(tmp_path, False, remaining).execute()
    expected = set(bench.SHAPES) - ({(2, 8)} if remaining else set())
    assert {(b, s) for b, r, s, old, trace, _ in seen if s and not old and not trace} == expected
    assert seen.count((2, 64, 0, False, False, 10)) == (0 if remaining else 3)
    assert seen.count((2, 0, 0, False, False, 10)) == (0 if remaining else 3)
    assert seen.count((2, 0, 0, False, False, 0)) == 3
    for pinned in (True, False):
        assert seen.count((2, 64, 8, pinned, False, 10)) == (0 if remaining else 3)
        assert seen.count((2, 64, 8, pinned, True, 10)) == (0 if remaining else 1)
    if remaining:
        assert (2, 0, 0, False, True, 0) in seen
        assert (4, 64, 8, False, True, 10) in seen
        assert (8, 64, 8, False, True, 10) in seen
        assert not (tmp_path / "reference").exists()
    csv = (tmp_path / "timings.csv").read_text()
    assert "trace" not in csv and "screen-b8-s4-1,8,64,4,OOM" in csv
    assert len(seen) == (16 if remaining else 27)
    bench.Suite(tmp_path, True, remaining).execute()
    assert len(seen) == (16 if remaining else 27)
    trace = "trace-b8-s8" if remaining else "trace-current"
    for file in ("mamba2-1.log", "screen-b8-s16-1.log", trace + ".nsys-rep",
                 trace + "-cuda_api_sum.log", "launches.log"):
        path = tmp_path / file
        content = path.read_bytes()
        path.unlink()
        with pytest.raises(RuntimeError, match="missing"):
            bench.Suite(tmp_path, True, remaining).execute()
        path.write_bytes(content)


@pytest.mark.parametrize("log", ["", "2 OOM", "nan", "RuntimeError: kernel fault"])
def test_incomplete_probe_is_not_a_pass(log):
    with pytest.raises(RuntimeError):
        bench.parse_probe(log, 8, 64, 8, 20)


def test_failed_checks_cannot_unlock_ddp():
    with pytest.raises(RuntimeError):
        bench.parity("95 passed, 1 skipped")
    with pytest.raises(RuntimeError):
        bench.bitwise("PASS jitter retry")
    with pytest.raises(RuntimeError):
        bench.stats("forward,1,2\noptimizer,1,2", "nvtx_gpu_proj_sum")
