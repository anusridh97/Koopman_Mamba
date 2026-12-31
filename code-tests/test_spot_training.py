"""Spot-specific checkpoints and coordinated stops on the real CPU trainer."""
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experimentation import atomic_io
from experimentation.training import loop, train
from experimentation.training.data.pretokenize import write_synthetic_corpus
from experimentation.training.resume import load_resume_state
from test_ddp_efficiency import _run
from test_train_preemption_handler import (
    _write_offline_tokenizer, _write_tiny_all_ska_model_config,
)

pytestmark = pytest.mark.correctness


def test_spot_settings_are_opt_in(monkeypatch):
    monkeypatch.delenv("KOOPMAN_SPOT_STOP_FILE", raising=False)
    monkeypatch.delenv("KOOPMAN_SPOT_SAVE_SECONDS", raising=False)
    assert train.spot_settings() == (None, None)
    for value in ("0", "-1", "", "nan", "1.5"):
        monkeypatch.setenv("KOOPMAN_SPOT_SAVE_SECONDS", value)
        with pytest.raises(ValueError, match="positive integer"):
            train.spot_settings()
    monkeypatch.setenv("KOOPMAN_SPOT_SAVE_SECONDS", "900")
    assert train.spot_settings() == (900, None)
    monkeypatch.setenv("KOOPMAN_SPOT_STOP_FILE", "relative")
    with pytest.raises(ValueError, match="absolute"):
        train.spot_settings()


def test_timer_starts_again_after_slow_write(monkeypatch):
    # Loop start, update one due, save completes, update two not due.
    clock = iter([0, 11, 60, 61])
    monkeypatch.setattr(loop, "time", SimpleNamespace(
        time=time.time, monotonic=clock.__next__))
    saves = []
    result = _run(torch.nn.Linear(2, 1), spot_save_seconds=10, saves=saves)
    assert not result.preempted and result.step == 2
    assert [entry[:3] for entry in saves] == [(1, 0, 3)]


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("requester", [0, 1])
def test_one_rank_notice_stops_all_once(monkeypatch, tmp_path, rank, requester):
    flag = train.PreemptionFlag()
    stop = tmp_path / "stop"
    flag.enable_spot(stop_file=stop if rank == 0 else None, ddp_device="cpu")
    if requester == 0:
        stop.touch()
    elif rank == 1:
        flag.set()
    votes = []

    def vote(tensor, op):
        assert op == torch.distributed.ReduceOp.MAX
        votes.append(tensor.item())
        tensor.fill_(1)  # One rank requested shutdown.

    monkeypatch.setattr(torch.distributed, "all_reduce", vote)
    saves = []
    result = _run(torch.nn.Linear(2, 1), rank=rank, preempt_flag=flag,
                  spot_save_seconds=10, save_steps=1, saves=saves)
    assert votes == [int(rank == requester)]
    assert result.preempted and result.step == 1
    assert len(saves) == int(rank == 0)


def test_prune_protects_committed_pair_despite_future_orphans(tmp_path):
    for step in (10, 15, 20, 30):
        (tmp_path / f"step_{step}").mkdir()
    train.prune_step_checkpoints(tmp_path, current_step=15)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["step_10", "step_15"]


def test_writeback_failure_preserves_previous_resume(tmp_path, monkeypatch):
    target = tmp_path / "resume.pt"

    def fail_sync(path):
        assert path.name.startswith("resume.pt.tmp")
        raise OSError("writeback failed")

    (tmp_path / "resume.pt.tmp-spot").write_bytes(b"prior interrupted write")
    monkeypatch.setattr(atomic_io, "fsync_path", fail_sync)
    atomic_io.atomic_torch_save(target, {"step": 1})  # Non-spot saves do not fsync.
    with pytest.raises(OSError, match="writeback failed"):
        atomic_io.atomic_torch_save(target, {"step": 2}, durable=True)
    assert load_resume_state(target)["step"] == 1
    assert list(tmp_path.iterdir()) == [target]


def test_spot_resume_through_last_update_and_interrupted_final(monkeypatch, tmp_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(train, "install_sigusr1_handler", lambda flag: None)
    stop = tmp_path / "stop"
    monkeypatch.setenv("KOOPMAN_SPOT_STOP_FILE", str(stop))
    monkeypatch.setenv("KOOPMAN_SPOT_SAVE_SECONDS", "900")
    data = write_synthetic_corpus(str(tmp_path / "data"), n_tokens=2000, vocab_size=64, seed=0)
    argv = [
        "--data_dir", data,
        "--tokenizer", _write_offline_tokenizer(str(tmp_path / "tok")),
        "--model_size", _write_tiny_all_ska_model_config(tmp_path / "cfg.json"),
        "--max_seq_len", "16", "--per_device_train_batch_size", "2",
        "--gradient_accumulation_steps", "1", "--num_workers", "0",
        "--max_steps", "2", "--warmup_steps", "1",
        "--no_bf16", "--no_compile", "--no_gradient_checkpointing",
    ]
    control = tmp_path / "control"
    train.train(train.parse_args(argv + ["--output_dir", str(control)]))
    run = tmp_path / "interrupted"
    synced = []

    def record_sync(path):
        synced.append(Path(path))
        atomic_io.fsync_path(path)

    monkeypatch.setattr(train, "fsync_path", record_sync)
    argv += ["--output_dir", str(run), "--resume_if_available"]
    stop.touch()
    for step in (1, 2):
        train.train(train.parse_args(argv))
        state = load_resume_state(run / "resume.pt")
        assert (state["step"], state["samples_consumed"]) == (step, 2 * step)
        assert run / f"step_{step}/model.pt" in synced
        assert run / f"step_{step}/meta.pt" in synced
        assert synced[-2:] == [run / f"step_{step}", run]
        assert not (run / "final").exists()
    stop.unlink()
    with monkeypatch.context() as patch:
        def fail_rename(*args):
            raise OSError("failure during final publication")

        patch.setattr(train.os, "replace", fail_rename)
        with pytest.raises(OSError, match="failure during final publication"):
            train.train(train.parse_args(argv))
    assert not (run / "final").exists()
    train.train(train.parse_args(argv))
    assert run / ".spot-final.pending/model.pt" in synced
    assert synced[-1] == run
    assert (run / "final/meta.pt").is_file()
    actual = torch.load(run / "final/model.pt", weights_only=True)
    expected = torch.load(control / "final/model.pt", weights_only=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
