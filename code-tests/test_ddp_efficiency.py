"""CPU checks for DDP gradient accumulation and checkpoint-only scalar reads."""
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from experimentation.training.loop import run_training_loop
from experimentation.training.task import TrainTask


class _Regression(TrainTask):
    def iter_batches(self, dataset, args, ctx):
        return iter(dataset[ctx.skip_samples:])

    def step_loss(self, model, batch):
        x, y = batch
        return (model(x) - y).square().mean()


def _run(model, rank=0, accum=3, *, saves=None, save_steps=100, ddp_no_sync=None,
         **kwargs):
    # Four batches per epoch so the second three-microbatch update spans epochs.
    data = [(torch.tensor([[i + 0.5, rank - 0.25]]), torch.tensor([[rank + 0.5]]))
            for i in range(4)]
    args = SimpleNamespace(
        max_steps=2, gradient_accumulation_steps=accum,
        per_device_train_batch_size=1, max_seq_len=2, max_grad_norm=1.0,
        save_steps=save_steps, logging_steps=10, wandb_project=None,
    )
    if ddp_no_sync is not None:
        args.ddp_no_sync = ddp_no_sync
    if saves is None:
        saves = []
    distributed = isinstance(model, DDP)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.8)
    return run_training_loop(
        task=_Regression(), model=model, raw_model=model.module if distributed else model,
        optimizer=optimizer, scheduler=scheduler, args=args, device=torch.device("cpu"),
        train_ds=data, autocast_ctx=nullcontext(), is_ddp=distributed,
        is_main=rank == 0, world_size=2 if distributed else 1,
        _save_all=lambda *snapshot: saves.append(snapshot), **kwargs)


def _count_and_average(state, bucket):
    # Our tiny Linear fits in exactly one DDP bucket per synchronized backward.
    state["calls"] += 1
    grad = bucket.buffer()
    dist.all_reduce(grad)
    grad.div_(dist.get_world_size())
    result = torch.futures.Future()
    result.set_result(grad)
    return result


@pytest.mark.parametrize("enabled,expected", [(False, [True] * 3), (True, [False, False, True])])
def test_sync_context_covers_forward_and_backward(enabled, expected):
    # Exercise the real DDP.no_sync context without constructing a process group.
    forward, backward = [], []

    class RecordingDDP(DDP):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.module = torch.nn.Linear(2, 1)
            self.require_backward_grad_sync = True

        def forward(self, x):
            forward.append(self.require_backward_grad_sync)
            output = self.module(x)
            output.register_hook(lambda grad: backward.append(self.require_backward_grad_sync))
            return output

    _run(RecordingDDP(), ddp_no_sync=enabled)
    assert forward == backward == expected * 2


def _check_updates(rank):
    for accum in (3, 1):
        weights = []
        for no_sync in (None, True):
            module = torch.nn.Linear(2, 1, bias=False)
            torch.nn.init.constant_(module.weight, 0.25)
            model = DDP(module)
            counts = {"calls": 0}
            model.register_comm_hook(counts, _count_and_average)
            result = _run(model, rank, accum, ddp_no_sync=no_sync)
            assert result.step == 2
            assert counts["calls"] == (2 if no_sync else 2 * accum)
            weights.append(module.weight.detach().clone())
        torch.testing.assert_close(weights[1], weights[0], rtol=1e-6, atol=1e-7)


def _check_two_ranks(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=45))
    try:
        _check_updates(rank)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(),
                    reason="requires PyTorch with Gloo")
def test_two_rank_ddp_reduction_count_and_update_parity(tmp_path):
    try:
        torch.multiprocessing.spawn(_check_two_ranks, args=((tmp_path / "store").as_uri(),),
                                    nprocs=2, join=True)
    except torch.multiprocessing.ProcessRaisedException as exc:
        if "gloo/transport/tcp" in str(exc) and "Operation not permitted" in str(exc):
            pytest.skip("sandbox prohibits Gloo TCP transport")
        raise


@pytest.mark.parametrize("rank", [0, 1])
def test_no_loss_read_on_ordinary_steps(monkeypatch, rank):
    def unexpected_read(_):
        pytest.fail("ordinary updates must not read the loss on the host")

    model = torch.nn.Linear(2, 1)
    monkeypatch.setattr(torch.Tensor, "item", unexpected_read)
    result = _run(model, rank, ddp_no_sync=True)
    assert result.step == 2


@pytest.mark.parametrize("save_steps", [1, 100])
@pytest.mark.parametrize("rank", [0, 1])
def test_preemption_keeps_partial_log_window_and_writes_once(save_steps, rank):
    model = torch.nn.Linear(2, 1, bias=False)
    torch.nn.init.zeros_(model.weight)
    saves = []
    result = _run(model, rank, saves=saves, save_steps=save_steps,
                  preempt_flag=SimpleNamespace(is_set=lambda: True),
                  log_window={"running_loss": 1.25, "loss_count": 2})
    assert result.preempted and result.step == 1
    if rank == 0:
        # Three microbatches at loss 0.25, plus the saved partial window.
        assert saves == [(1, 0, 3, {"running_loss": 2.0, "loss_count": 5}, 0)]
    else:
        assert saves == []
