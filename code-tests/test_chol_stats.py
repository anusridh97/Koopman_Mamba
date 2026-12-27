"""Windowed fallback telemetry without CUDA or a networked process group."""
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from experimentation.training.loop import run_training_loop
from experimentation.training.task import TrainTask
from koopman_lm.kernels.chol_stats import CholStats, record_fallback
from scripts import probe_pdbs as probe

pytestmark = pytest.mark.correctness


def test_scope_is_nested_and_restored_after_error():
    outer, inner = CholStats(), CholStats()
    with outer.capture():
        record_fallback(0, 6)
        with pytest.raises(ValueError), inner.capture():
            record_fallback(3, 8)
            raise ValueError
        record_fallback(1, 2)
    record_fallback(9, 9)
    assert outer == CholStats(1, 8, 1, 2)
    assert inner == CholStats(3, 8, 1, 1)
    assert outer.flush("cpu", False) == CholStats(1, 8, 1, 2)
    assert outer == CholStats()
    assert outer.metrics()["ska/chol_fallback_rate"] == 0


class _Task(TrainTask):
    def iter_batches(self, dataset, args, ctx):
        return iter(dataset)

    def step_loss(self, model, batch):
        record_fallback(1, 8)
        record_fallback(0, 4)
        loss = model(batch[0]).square().mean()

        def backward_hook(grad):
            record_fallback(9, 9)

        loss.register_hook(backward_hook)
        return loss

    def in_loop_eval(self, model, step):
        record_fallback(7, 7)


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("enabled", [True, False])
def test_logging_windows_all_ranks_and_only_training_forward(rank, enabled, capsys, monkeypatch):
    model = torch.nn.Linear(1, 1)
    model.cfg = SimpleNamespace(ska_chol_block_size=8 if enabled else 0)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(opt, step_size=1)
    reduced, logged = [], {}

    def all_reduce(tensor, op):
        assert op == dist.ReduceOp.SUM and tensor.dtype == torch.int64
        reduced.append(tensor.tolist())
        # A peer with zero fallbacks must still participate in the sum.
        tensor += torch.tensor([0, 12, 0, 2])

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(
        log=lambda data, step: logged.update({step: data})))
    args = SimpleNamespace(max_steps=3, gradient_accumulation_steps=2,
                           per_device_train_batch_size=1, max_seq_len=1,
                           max_grad_norm=1., save_steps=100, logging_steps=2,
                           wandb_project="test")
    batch = (torch.ones(1, 1), torch.ones(1, 1))
    run_training_loop(task=_Task(), model=model, raw_model=model, optimizer=opt,
                      scheduler=scheduler, args=args, device="cpu", train_ds=[batch] * 6,
                      autocast_ctx=nullcontext(), is_ddp=True, world_size=2,
                      is_main=rank == 0, _save_all=None)
    output = capsys.readouterr().out
    assert reduced == ([[4, 48, 4, 8], [2, 24, 2, 4]] if enabled else [])
    if enabled and rank == 0:
        assert "[ska-chol] step 2 fallback blocks=4/60" in output
        assert "[ska-chol] step 3 fallback blocks=2/36" in output
        assert "loss" in logged[2] and "loss" not in logged[3]
        assert logged[2]["ska/chol_fallback_rate"] == pytest.approx(4 / 60)
        assert logged[2]["ska/chol_call_rate"] == pytest.approx(4 / 10)
        assert logged[3]["ska/chol_total_calls"] == 6
    else:
        assert "[ska-chol]" not in output
        assert all("ska/chol_fallback_blocks" not in entry for entry in logged.values())


def test_empty_rank_participates(monkeypatch):
    def all_reduce(tensor, op):
        assert tensor.tolist() == [0, 0, 0, 0]
        tensor += torch.tensor([1, 24, 1, 2])

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    assert CholStats().flush("cpu", True) == CholStats(1, 24, 1, 2)


def test_probe_counts_timed_forwards_only(monkeypatch, capsys):
    args = SimpleNamespace(seq=8, warmup=2, steps=3, no_sync=False)
    cfg = SimpleNamespace(vocab_size=32, ska_chol_block_size=8)
    model = torch.nn.Linear(1, 1)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    for fn in ("reset_peak_memory_stats", "synchronize", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, fn, lambda device: 0)
    monkeypatch.setattr(probe, "_shard_batches", lambda *a: [(torch.ones(1, 1), None)] * 2)
    probe._measure(args, cfg, model, opt, _Task(), nullcontext(), 2, 2, 0, 1, "cpu")
    output = capsys.readouterr().out
    assert "[ska-chol] timed pdbs=2 fallback blocks=6/72" in output
    assert "layer_calls=6/12" in output
