"""The training loop, once.

Extracted from `train.py` unchanged. Its three callers -- `train.py`,
`mqar_finetune.py` and `table2.py` -- previously each carried their own copy, and
only train.py's had gradient accumulation, an `on_final` objective, DDP,
preemption handling or an RNG-restoring resume. That is why this is not tidying:
the other two produce no `quick_eval.json`, which is what
`sweep/search/metrics.py::read_quick_eval_objective` reads, so **neither can be
driven by the adaptive search at all**. `run/train_argv.py` says so outright when
it refuses `data.kind='synthetic'`.

What is a task's and what is the loop's is `training/task.py`'s question; see the
design doc's ownership table. Briefly: the task owns the loss, the data and its
iteration order; the loop owns accumulation, DDP, resume, amp, checkpointing and
the log line.

**The log format is load-bearing.** `scripts/compare_golden_curve.py` and
`sweep/search/metrics.py::parse_progress` both parse `loss %.4f` out of it -- the
golden comparator and the search pruner share one regex. Changing the line breaks
both, silently, because each just stops matching.

This extraction keeps every identifier byte-identical to the block it came from,
so it is auditable as a move rather than a rewrite. Verified against all four
goldens rather than by inspection.
"""
from __future__ import annotations

import math
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Optional

import torch

from experimentation.training.task import IterContext
from koopman_lm.kernels.chol_stats import CholStats

__all__ = ["LoopResult", "run_training_loop"]


def _to_device(batch, device):
    """`(ids, labels, loss_weights, batch_for_the_task)` for either batch shape.

    The shard path yields a dict with `loss_weights`; mqar and table2 yield
    `(inputs, labels)` tuples. The loop needs `ids` for its own bookkeeping
    (tokens_seen, samples_consumed, the SKA diagnostics) but must not care which
    task it is serving, so the shape is normalised here and the task is handed
    back exactly the shape its `step_loss` expects.
    """
    if isinstance(batch, dict):
        ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        lw = batch.get("loss_weights")
        if lw is not None:
            lw = lw.to(device, non_blocking=True)
        return ids, labels, lw, {"input_ids": ids, "labels": labels,
                                 "loss_weights": lw}
    ids, labels = batch
    ids = ids.to(device, non_blocking=True)
    labels = labels.to(device, non_blocking=True)
    return ids, labels, None, (ids, labels)


@dataclass
class LoopResult:
    """What the caller needs after the loop, and nothing more."""

    step: int
    epoch: int
    tokens_seen: int
    #: True if SIGUSR1 arrived and resume.pt was written. The caller owns DDP
    #: teardown, because the caller owns DDP setup.
    preempted: bool


def run_training_loop(
    *,
    task,
    model,
    raw_model,
    optimizer,
    scheduler,
    args,
    device,
    train_ds,
    autocast_ctx,
    _save_all,
    start_step: int = 0,
    start_epoch: int = 0,
    start_samples_consumed: int = 0,
    log_window: Optional[dict] = None,
    is_main: bool = True,
    is_ddp: bool = False,
    world_size: int = 1,
    local_rank: int = 0,
    #: GLOBAL rank. Defaults to None -> falls back to local_rank, so a
    #: single-node caller behaves exactly as before (the two are equal there).
    global_rank: Optional[int] = None,
    sampler: Any = None,
    monitor: Any = None,
    grad_monitor: Any = None,
    preempt_flag: Any = None,
    t_start: Optional[float] = None,
    applier: Any = None,
    start_epoch_start_step: int = 0,
    scaler: Any = None,
) -> LoopResult:
    """Run to `args.max_steps`, or until preempted.

    Keyword-only on purpose: twenty-one positional arguments is how a caller
    silently swaps `start_epoch` for `start_step`.

    `_save_all` keeps its underscore because it is the caller's closure, moved
    here unrenamed -- it writes both the archival `step_<N>/` checkpoint and
    `resume.pt`, which must be written together or a resume finds a step number
    with no weights.
    """
    # The counters the loop owns. `log_window` is restored rather than zeroed so
    # the first progress line after a resume averages over the SAME window an
    # uninterrupted run would -- without it the two disagree at exactly one step
    # (measured 0.0011 in job 440211) while training is bit-identical.
    step = start_step
    micro_step = 0
    tokens_seen = 0
    _win = log_window or {}
    running_loss = torch.tensor(float(_win.get("running_loss", 0.0)), device=device)
    loss_count = int(_win.get("loss_count", 0))
    # Start a fresh telemetry window on resume. Restrict counting to the
    # training forward so checkpoint replay and diagnostics never double count.
    chol = None
    step_loss = task.step_loss
    if getattr(getattr(raw_model, "cfg", None), "ska_chol_block_size", 0):
        chol = CholStats()
        step_loss = chol.capture()(step_loss)

    def checkpoint_window():
        # Reading a CUDA scalar synchronizes the host. Only the writer needs
        # this snapshot, and only when it is actually saving resume state.
        return {"running_loss": float(running_loss.item()), "loss_count": int(loss_count)}

    defer_reductions = (
        is_ddp and getattr(args, "ddp_no_sync", False)
        and args.gradient_accumulation_steps > 1
        and isinstance(model, torch.nn.parallel.DistributedDataParallel)
    )
    if t_start is None:
        t_start = time.time()
    # §6.5: keyed on the step the EPOCH began, never the current step. An
    # uninterrupted run holds one seq_len for a whole epoch, so a mid-epoch
    # resume must not pick up a value from a breakpoint its epoch already
    # crossed -- that rebuilds the dataset at a different length than its
    # uninterrupted twin and desyncs the resume index arithmetic.
    epoch_start_step = start_epoch_start_step
    sched_values: dict = {}
    last_loss = None
    effective_seq_len = getattr(train_ds, "max_seq_len", None)

    if is_main:
        eff = args.per_device_train_batch_size * args.gradient_accumulation_steps * world_size
        # Flushed because this is the run's first sign of life. In job 439754 it
        # was the only line that survived 21 minutes -- and only by accident, a
        # DataLoader fork calling _flush_std_streams just after it.
        print(f"\nTraining: {args.max_steps} steps, eff_batch={eff}, "
              f"tok/step={eff*args.max_seq_len:,}", flush=True)
    optimizer.zero_grad(set_to_none=True)

    epoch = start_epoch
    preempted = False
    while step < args.max_steps:
        if hasattr(train_ds, 'set_epoch'): train_ds.set_epoch(epoch)
        # §5.2's explicit index arithmetic (no implicit shuffle=True) and the
        # required `generator=` now live in TrainTask.iter_batches, unchanged --
        # see its docstring for why each is load-bearing. Moved rather than
        # rewritten so the one loop can serve table2, whose batches are a
        # function of the step counter and have no epoch permutation at all.
        # §6.5: a data.seq_len curriculum is consumed HERE, at the epoch
        # boundary where the loader is rebuilt anyway -- seq_len lives on the
        # DATASET, not on a module, so it cannot be a setattr target like every
        # other schedule. Guarded on `seq_len_at`, so a run with no seq_len
        # schedule never rebuilds and stays bit-identical; that guard is also
        # what keeps this inert for the synthetic and step-keyed tasks, which
        # have no data_dir to rebuild from.
        if applier is not None and applier.seq_len_at(epoch_start_step) is not None:
            from experimentation.training.data.dataset import MemmapPackedDataset
            from experimentation.training.train import epoch_seq_len

            want = epoch_seq_len(applier, epoch_start_step, args.max_seq_len)
            if want != getattr(train_ds, "max_seq_len", want):
                train_ds = MemmapPackedDataset(args.data_dir, want, seed=args.seed)
                if is_ddp:
                    # The old sampler still points at the old dataset length.
                    sampler = torch.utils.data.distributed.DistributedSampler(
                        train_ds, num_replicas=world_size,
                        rank=(local_rank if global_rank is None else global_rank),
                        shuffle=True)
                if is_main:
                    print(f"  [schedule] epoch {epoch}: seq_len -> {want} "
                          f"({len(train_ds):,} samples)", flush=True)
            effective_seq_len = want

        samples_consumed = start_samples_consumed if epoch == start_epoch else 0
        epoch_loader = task.iter_batches(train_ds, args, IterContext(
            epoch=epoch, start_step=step, skip_samples=samples_consumed,
            sampler=sampler if is_ddp else None,
            is_ddp=is_ddp, local_rank=local_rank))
        for batch in epoch_loader:
            if step >= args.max_steps: break
            ids, labels, lw, task_batch = _to_device(batch, device)
            update_due = (micro_step + 1) % args.gradient_accumulation_steps == 0
            # DDP prepares its reducer in forward. Both forward and backward
            # must be inside no_sync until the final microbatch of the update.
            sync_ctx = model.no_sync() if defer_reductions and not update_due else nullcontext()
            with sync_ctx:
                with autocast_ctx:
                    if applier is not None:
                        sched_values = applier.apply(step)
                    raw_loss = step_loss(model, task_batch)
                    scaled_loss = raw_loss / args.gradient_accumulation_steps
                # Backward stays outside autocast, including on the fp16 path.
                (scaler.scale(scaled_loss) if scaler is not None else scaled_loss).backward()
            if is_main:
                running_loss += raw_loss.detach()
                loss_count += 1
                last_loss = raw_loss.detach()
            tokens_seen += ids.numel(); micro_step += 1
            samples_consumed += ids.size(0)
            if update_due:
                # unscale_ BEFORE the clip, or the gradients are clipped while
                # still scaled and the effective threshold silently becomes
                # max_grad_norm * scale. It also may be called at most once per
                # optimizer per step, which is why it lives in this branch rather
                # than beside every backward.
                if scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                if scaler is not None:
                    # scaler.step may SKIP the update when it finds infs; the
                    # schedule advances regardless, matching what table2 has
                    # always done.
                    scaler.step(optimizer); scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True); step += 1
                # All ranks enter the same collective, even with zero fallbacks.
                # Keep the loss log cadence unchanged on a final partial window.
                chol_metrics = {}
                if chol is not None and (step % args.logging_steps == 0 or step == args.max_steps):
                    window = chol.flush(device, is_ddp)
                    if is_main:
                        print(f"  [ska-chol] step {step} {window.summary()}", flush=True)
                        chol_metrics = window.metrics()
                        if args.wandb_project and step % args.logging_steps != 0:
                            import wandb
                            wandb.log(chol_metrics, step=step)
                if is_main and step % args.logging_steps == 0:
                    window_avg = running_loss.item() / max(loss_count, 1)
                    avg, task_tail = task.progress_fields(
                        window_avg=window_avg,
                        last_loss=(float(last_loss) if last_loss is not None
                                   else window_avg))
                    lr = optimizer.param_groups[0]["lr"]; el = time.time() - t_start
                    tps = tokens_seen / el; ppl = math.exp(min(avg, 20))
                    # flush=True is load-bearing, not tidiness. When stdout is
                    # a FILE rather than a tty -- which it is for every
                    # non-blocking local launch, and for sbatch -- CPython
                    # block-buffers at 8 KB. A 200-step trial at logging_steps 10
                    # emits ~1.4 KB, so without this the log stays EMPTY until the
                    # process exits and then flushes everything at once.
                    #
                    # Two things break on that. A cancelled run loses its output
                    # entirely (job 439754 showed 21 minutes of nothing, and was
                    # not hung -- ~70 steps had run). And pruning becomes
                    # decorative: wait_for_objective tails this log, so every
                    # report lands after training already finished. Job 439883
                    # recorded "20 reported steps" per trial and every one of them
                    # arrived too late to prune anything.
                    # §6.4: log every scheduled value. Without it you cannot
                    # distinguish "the schedule ran" from "the schedule was
                    # silently a no-op". The seq_len reported is the one ACTUALLY
                    # in force for this epoch, not the schedule's value at this
                    # step -- those differ until the next epoch boundary rebuilds
                    # the dataset.
                    logged = dict(sched_values)
                    if (applier is not None
                            and applier.seq_len_at(epoch_start_step) is not None):
                        logged["data.seq_len"] = effective_seq_len
                    sched_txt = "".join(
                        f" | {k.rsplit('.', 1)[-1]} {v:g}"
                        for k, v in sorted(logged.items()))
                    print(f"step {step:>6d}/{args.max_steps} | loss {avg:.4f} | "
                          f"ppl {ppl:.1f} | lr {lr:.2e} | {tps/1e3:.1f}K tok/s"
                          f"{sched_txt}{task_tail}",
                          flush=True)
                    if args.wandb_project:
                        import wandb
                        wandb.log({"loss": avg, "ppl": ppl, "lr": lr,
                                   "tokens_per_sec": tps,
                                   **chol_metrics,
                                   **{f"sched/{k}": v
                                      for k, v in logged.items()}}, step=step)
                    running_loss = torch.tensor(0.0, device=device); loss_count = 0

                # The task owns its own cadence -- only it knows what its eval
                # costs -- so the loop offers every step and asks nothing about
                # the result beyond letting the task print it. MQAR accuracy
                # lives here; without this call, migrating mqar onto the shared
                # loop would silently drop the one number it exists to produce.
                task.in_loop_eval(model, step)

                # ---- SKA health diagnostics (separate cheap fwd, amortized) ----
                if monitor is not None and step % args.diag_every == 0:
                    was_training = raw_model.training
                    with torch.no_grad(), monitor.capture():
                        raw_model(input_ids=ids)        # labels=None -> no loss
                    if was_training:
                        raw_model.train()
                    health = monitor.collect()
                    scal = {k: v for k, v in health.items()
                            if isinstance(v, (int, float))}
                    radii = [v for k, v in scal.items()
                             if k.endswith("/spectral_radius_mean")]
                    gates = [v for k, v in scal.items() if k.endswith("/gate_mag")]
                    rad_avg = sum(radii) / len(radii) if radii else float("nan")
                    gate_avg = sum(gates) / len(gates) if gates else float("nan")
                    rr = scal.get("ska/residual_ratio", float("nan"))
                    lmr = min((v for k, v in scal.items()
                               if k.endswith("/lambda_min_over_ridge")), default=float("nan"))
                    print(f"  [ska-health] step {step}: radius~{rad_avg:.3f} "
                          f"gate~{gate_avg:.2e} resid_ratio~{rr:.2e} "
                          f"lmin/ridge~{lmr:.2f}")
                    if args.wandb_project:
                        import wandb
                        wandb.log(health, step=step)

                # ---- SKA gradient-flow diagnostics (extra fwd+bwd, amortized) ----
                if grad_monitor is not None and step % args.diag_every == 0:
                    # dedicated fwd+bwd on the current micro-batch; grads are
                    # cleared afterwards so the next accumulation window starts
                    # clean (we are right after optimizer.zero_grad anyway).
                    with grad_monitor.capture():
                        gout = raw_model(input_ids=ids, labels=labels, loss_weights=lw)
                        gout["loss"].backward()
                    raw_model.zero_grad(set_to_none=True)
                    gflow = grad_monitor.collect()
                    if gflow:
                        gr = gflow.get("ska/grad_norm_ratio", float("nan"))
                        print(f"  [ska-grad] step {step}: grad_norm_ratio~{gr:.2e}")
                        if args.wandb_project:
                            import wandb
                            wandb.log(gflow, step=step)

                scheduled_save = is_main and step > 0 and step % args.save_steps == 0
                if scheduled_save:
                    _save_all(step, epoch, samples_consumed, checkpoint_window(),
                              epoch_start_step)
                if preempt_flag is not None and preempt_flag.is_set():
                    # EVERY rank must leave the loop, not just the main one.
                    # The agent delivers SIGUSR1 to all workers, so all of them
                    # have the flag set -- but gating the `break` on is_main
                    # left ranks 1..N-1 running into the next allreduce, where
                    # they blocked forever waiting for a rank 0 that had already
                    # stopped. torchrun then SIGKILLed them after its 30s
                    # shutdown timeout and the job was recorded FAILED (15:0)
                    # even though resume.pt had been written correctly.
                    # Observed in the 2-node resume smoke at step 61.
                    #
                    # Only rank 0 writes; the rest just exit. No collective runs
                    # inside _save_all, so the others leaving first is safe.
                    if is_main:
                        if not scheduled_save:
                            _save_all(step, epoch, samples_consumed, checkpoint_window(),
                                      epoch_start_step)
                        print(f"  SIGUSR1 received -- wrote resume.pt at step {step}, exiting cleanly")
                    preempted = True
                    break
        if preempted:
            break
        epoch_start_step = step
        epoch += 1

    return LoopResult(step=step, epoch=epoch, tokens_seen=tokens_seen,
                      preempted=preempted)
