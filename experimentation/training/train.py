"""
train_fast.py -- Optimized training for Koopman LM and baselines.

440M-rewrite changes (vs original):
  * Uses the dual-stream weighted dataset (dataset_weighted.MemmapPackedDataset):
    reads train.bin + weights.bin and yields per-token loss_weights.
  * Passes loss_weights into model.forward -> recall-weighted CE (up-weights
    SCROLLS answer spans). Baseline behavior is recovered when weights are all
    ones (no weights.bin) -- identical to the original mean CE.
  * Tokenizer default -> meta-llama/Llama-2-7b-hf (use NousResearch mirror if gated).
  * For model_type==koopman the SKA fast-patch is OPTIONAL now (the custom

Everything else (bf16 autocast, targeted torch.compile, gradient checkpointing,
fused AdamW, DDP, checkpointing) is unchanged.
"""

import os
import sys
import math
import json
import time
import signal
import argparse
import dataclasses
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
from koopman_lm.config import build_config, config_hash, CONFIG_FACTORIES
from experimentation.atomic_io import fsync_path
from experimentation.training.repro import seed_everything, enable_determinism
from experimentation.training.optim import param_groups as _param_groups
from experimentation.training.amp import amp_for
from experimentation.training.loop import run_training_loop
from experimentation.training.optim import parse_group_specs
from experimentation.training.schedules import ScheduleApplier, validate_schedules
from experimentation.training.task import ShardTask
from experimentation.run.provenance import git_commit, git_dirty_paths
from koopman_lm.models.koopman_lm import KoopmanLM
from koopman_lm.modules.seq.mamba import Mamba2Block
from koopman_lm.modules.seq.ska_block import SKABlock, MambaSKAParallelBlock
from koopman_lm.modules.seq.attention import CausalAttentionBlock
from koopman_lm.models.baselines import (
    build_mamba_attention, build_mamba_only, build_mamba_ska_swiglu,
    build_mamba_ska_koopman,
)
from experimentation.training.data.dataset import MemmapPackedDataset
from experimentation.training.resume import (
    apply_resume_state, load_resume_state, save_resume_state,
)


class PreemptionFlag:
    """Set from inside a signal handler, read from the training loop.
    Plain attribute (not threading.Event) -- train.py's loop is
    single-threaded; this only needs to survive a signal handler write."""

    def __init__(self):
        self._flag = False
        self._stop_file = None
        self._vote = None

    def enable_spot(self, *, stop_file=None, ddp_device=None):
        """Only rank zero polls the watchdog. Any rank may receive SIGUSR1."""
        self._stop_file = stop_file
        if ddp_device is not None:
            self._vote = torch.empty((), device=ddp_device, dtype=torch.int32)

    def set(self):
        self._flag = True

    def is_set(self) -> bool:
        stop = self._flag or (self._stop_file is not None and os.path.exists(self._stop_file))
        if self._vote is None:
            return stop
        # Exactly once per completed optimizer update, never per microbatch.
        # All workers must leave on the SAME step, even during staggered notice.
        self._vote.fill_(int(stop))
        torch.distributed.all_reduce(self._vote, op=torch.distributed.ReduceOp.MAX)
        return bool(self._vote.item())


def spot_settings():
    """Deployment policy, independent of the experiment's scientific identity."""
    interval = os.environ.get("KOOPMAN_SPOT_SAVE_SECONDS")
    stop_file = os.environ.get("KOOPMAN_SPOT_STOP_FILE")
    if interval is None and stop_file is None:
        return None, None
    if not interval or not interval.isdecimal() or int(interval) <= 0:
        raise ValueError("KOOPMAN_SPOT_SAVE_SECONDS must be a positive integer")
    if stop_file is not None and not os.path.isabs(stop_file):
        raise ValueError("KOOPMAN_SPOT_STOP_FILE must be absolute")
    return int(interval), stop_file


#: How many step_<N>/ archival checkpoints a run retains. Retention used to be
#: unbounded, which was harmless while save_steps was max_steps//3 (three dirs
#: per run). Capping save_steps to a clock-like cadence makes a 100B-token run
#: save ~95 times, and a 1.5B resume.pt is ~20 GB, so unbounded retention would
#: be ~2 TB against 1.5 TB of free scratch.
KEEP_CHECKPOINTS = 2


def prune_step_checkpoints(output_dir, keep: int = KEEP_CHECKPOINTS, *,
                           current_step=None) -> list:
    """Keep newest step_<N>/ dirs, preferring steps at or below current_step.

    Module level rather than a closure because it calls rmtree, and a
    destructive operation should be unit-testable without a GPU or a trainer.

    Two kept, not one: the newest may be mid-write when a node dies, and
    train.py hard-exits on resume if the step resume.pt names has no weights.

    Ordering matters and is the caller's job -- this runs AFTER resume.pt is
    rewritten. Pruning first could delete the checkpoint resume.pt is about to
    name, leaving a run unable to resume from its own last save.

    Only exact `step_<digits>` names are considered, so `final/`, `eval/` and
    anything else in the run dir are never touched.
    """
    import re
    import shutil
    steps = []
    for name in os.listdir(output_dir):
        if re.fullmatch(r"step_\d+", name):
            steps.append((int(name[5:]), name))
    removed = []
    # Successive interruptions can leave incomplete directories ahead of our
    # wall-clock save. Keep the committed step and its predecessor first.
    steps.sort(key=lambda pair: (current_step is None or pair[0] <= current_step, pair),
               reverse=True)
    for _, name in steps[keep:]:
        shutil.rmtree(os.path.join(output_dir, name), ignore_errors=True)
        removed.append(name)
    return removed


def install_sigusr1_handler(flag: PreemptionFlag) -> None:
    """§5.4: SlurmLauncher's --signal=B:USR1@300 fires 300s before a
    preemption/timeout kill. The handler only flips a flag -- it does no I/O
    itself -- so the actual resume.pt write happens on the main thread at the
    next safe point in the training loop, never inside signal-handler
    context."""
    def _handler(signum, frame):
        flag.set()
    signal.signal(signal.SIGUSR1, _handler)


def enable_gradient_checkpointing(model):
    """Checkpoint sequence blocks without losing nested parallel branches."""
    layers = model.seq_layers if hasattr(model, 'seq_layers') else []
    for layer in layers:
        # Checkpoint the whole parallel adapter once rather than wrapping its
        # Mamba child and then recomputing part of the block twice.
        if isinstance(layer, (Mamba2Block, MambaSKAParallelBlock)):
            original_forward = layer.forward

            def make_ckpt_forward(orig_fn):
                def ckpt_forward(x):
                    return grad_checkpoint(orig_fn, x, use_reentrant=False)
                return ckpt_forward

            layer.forward = make_ckpt_forward(original_forward)


# _param_groups moved to experimentation.training.optim.param_groups (imported
# above) so table2.py / mqar_finetune.py can share the same decay policy
# without pulling in this module's transformers/DDP-heavy imports.


def _load_init_weights(model, path):
    """Weights-only warm start for continued pretraining.

    Loads a base checkpoint's ``state_dict`` into a freshly built model (before
    any gradient checkpointing / compile). This is a WARM START, not a resume: the
    optimizer, LR schedule, and step counter are all fresh, so training runs a
    new cosine schedule over the continued-pretraining token budget. Loaded with
    strict=False so a mismatched head (e.g. a different tokenizer vocab) surfaces
    as a clear error rather than a raw RuntimeError, and benign missing/unexpected
    keys are reported instead of aborting.
    """
    if not os.path.exists(path):
        raise SystemExit(f"--init_from checkpoint not found: {path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    # _save_checkpoint writes a raw state_dict; tolerate a {'state_dict': ...} wrap.
    if isinstance(state, dict) and "state_dict" in state and \
            not any(k.endswith(".weight") for k in state):
        state = state["state_dict"]
    model_sd = model.state_dict()
    mismatched = [(k, tuple(v.shape), tuple(model_sd[k].shape))
                  for k, v in state.items()
                  if k in model_sd and tuple(v.shape) != tuple(model_sd[k].shape)]
    if mismatched:
        lines = "\n".join(f"    {k}: ckpt{a} vs model{b}"
                          for k, a, b in mismatched[:10])
        raise SystemExit(
            "--init_from shape mismatch (wrong --model_size, or a tokenizer with "
            "a different vocab than the base checkpoint?):\n" + lines)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"  Warm-started (weights only) from {path}")
    if missing:
        print(f"    [init_from] {len(missing)} missing keys kept at init, "
              f"e.g. {list(missing)[:3]}")
    if unexpected:
        print(f"    [init_from] {len(unexpected)} unexpected keys ignored, "
              f"e.g. {list(unexpected)[:3]}")


def build_model(args, tokenizer):
    # frozen config: derive runtime fields via dataclasses.replace, not assignment
    cfg = build_config(args.model_size)
    cfg = dataclasses.replace(
        cfg, vocab_size=len(tokenizer), max_seq_len=args.max_seq_len)

    n_ska = len(cfg.ska_layer_indices)
    n_mamba = cfg.n_layers if cfg.ska_mode == 'parallel' else cfg.n_layers - n_ska

    if args.model_type == "koopman":
        relation = "parallel adapters" if cfg.ska_mode == 'parallel' else "replacement layers"
        print(f"Building Koopman LM ({args.model_size}): {n_mamba} Mamba-2 + "
              f"{n_ska} SKA {relation}")
        model = KoopmanLM(cfg)
    elif args.model_type == "mamba_attn":
        model = build_mamba_attention(cfg)
    elif args.model_type == "mamba_only":
        model = build_mamba_only(cfg)
    elif args.model_type == "mamba_ska_swiglu":
        model = build_mamba_ska_swiglu(cfg)
    elif args.model_type == "mamba_ska_koopman":
        model = build_mamba_ska_koopman(cfg)
    else:
        raise ValueError(f"Unknown model_type: {args.model_type}")

    # Warm start BEFORE gradient checkpointing / compile, so
    # weights load into the plain module the checkpoint was saved from.
    if getattr(args, "init_from", None):
        _load_init_weights(model, args.init_from)


    if args.gradient_checkpointing:
        enable_gradient_checkpointing(model)

    total = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total:,} ({total/1e6:.1f}M)")
    if hasattr(model, 'param_summary'):
        model.param_summary()
    return model, cfg


def train(args):
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    # GLOBAL rank, which is a different number from local_rank the moment a run
    # spans more than one node: torchrun numbers LOCAL_RANK within a node and
    # RANK across the whole job. Every use below that identifies a REPLICA --
    # who writes checkpoints, which data shard to read, which seed offset to
    # take -- needs the global one. Only device placement
    # (torch.cuda.set_device, DDP device_ids) wants local_rank.
    #
    # Passing local_rank to DistributedSampler was silently catastrophic on
    # multiple nodes: with 8 nodes x 8 GPUs the ranks are {0..7} repeated eight
    # times, so every node reads the SAME eighth of the shard, 7/8 of the data
    # is never trained on, and each sample is seen 8 times in what is supposed
    # to be a single epoch. It never showed up because every completed run so
    # far was single-node, where the two numbers are equal -- which is also why
    # nothing already measured is affected.
    global_rank = int(os.environ.get("RANK", local_rank))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_ddp = args.ddp and world_size > 1
    # Global, so exactly ONE process across the job writes resume.pt and
    # step_<N>/. With local_rank this was true per NODE, so an 8-node 1.5B run
    # would have had eight processes each writing a ~20 GB resume.pt on every
    # save -- 160 GB of redundant I/O, and two writers racing os.replace on the
    # same path.
    is_main = global_rank == 0

    # §5.4: install the SIGUSR1 handler FIRST, before any of the setup below
    # (tokenizer load, model construction, torch.compile, DDP init, dataset
    # indexing, optimizer/scheduler construction) -- all of which can take
    # anywhere from seconds to minutes. The handler used to be installed only
    # after all of that, deep in this function; a SIGUSR1 landing during
    # setup hit Python's default disposition (terminate) instead of being
    # caught, and the process died raw instead of writing resume.pt and
    # exiting cleanly. That's exactly what build 415208's e2e run hit: its
    # SIGUSR1 arrived ~3s after the subprocess spawned, well inside the old
    # setup window, and `subprocess.CalledProcessError` reported the child
    # "died with <Signals.SIGUSR1: 10>". Installing here first means the
    # worst case is now "the flag is set before there's a model to
    # checkpoint," which the training loop below still exits cleanly from
    # (no raw signal death) -- not "the process is killed outright."
    preempt_flag = PreemptionFlag()
    install_sigusr1_handler(preempt_flag)
    spot_seconds, stop_file = spot_settings()
    if is_main:
        print("  SIGUSR1 handler installed", flush=True)

    if is_ddp:
        torch.distributed.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if spot_seconds:
        preempt_flag.enable_spot(stop_file=stop_file if is_main else None,
                                 ddp_device=device if is_ddp else None)
        if is_main:
            print(f"  Spot checkpoint interval: {spot_seconds}s", flush=True)
    # deterministic seeding (per-rank offset so DDP replicas differ but are
    # reproducible). GLOBAL rank: with local_rank, node 0 rank 0 and node 1
    # rank 0 drew the identical stream.
    data_gen = seed_everything(args.seed + global_rank)
    if args.deterministic:
        enable_determinism(warn_only=True)
        if is_main:
            print("  Determinism mode ON (cudnn.benchmark off; throughput will drop)")
    else:
        torch.backends.cudnn.benchmark = True

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model, cfg = build_model(args, tokenizer)
    model = model.to(device)
    raw_model = model

    if args.compile:
        layers = raw_model.seq_layers if hasattr(raw_model, 'seq_layers') else []
        n_compiled = 0
        for i, layer in enumerate(layers):
            ska_block = (layer.ska if isinstance(layer, MambaSKAParallelBlock)
                         else layer if isinstance(layer, SKABlock) else None)
            if ska_block is not None:
                # The exact CUDA prefix scan is already a fused custom autograd
                # operator. Compiling its Python/JIT wrapper adds graph breaks and
                # can trigger redundant tracing without optimizing the kernel.
                if (getattr(ska_block.ska, "prefix_scan", False)
                        and getattr(ska_block.ska, "backend", "") in {"cuda", "cuda_prefix"}):
                    if is_main:
                        print("    SKA cuda_prefix left eager around the fused custom op")
                    continue
                try:
                    ska_block.ska = torch.compile(ska_block.ska, mode="max-autotune")
                    n_compiled += 1
                except Exception as e:
                    if is_main: print(f"    SKA compile failed: {e}")
            elif isinstance(layer, CausalAttentionBlock):
                try:
                    layers[i] = torch.compile(layer, mode="max-autotune"); n_compiled += 1
                except Exception:
                    pass
        if is_main: print(f"    Compiled {n_compiled} modules")

    # SKA health instrumentation (Phase 1). Hooks live on the raw model's
    # sequence blocks; cheap when inactive. Only meaningful for model types
    # that actually build SKA layers -- koopman plus the two SKA baselines
    # (mamba_ska_swiglu, mamba_ska_koopman) share the same SKABlock /
    # MambaSKAParallelBlock seq layout, just a different MLP. mamba_only and
    # mamba_attn have no SKA layers, so there is nothing for the monitor to
    # report there. Opt-in via --diag_enable.
    monitor = None
    grad_monitor = None
    if (args.diag_enable and is_main
            and args.model_type in {"koopman", "mamba_ska_swiglu", "mamba_ska_koopman"}):
        from experimentation.training.diagnostics import SKAHealthMonitor, GradFlowMonitor
        try:
            monitor = SKAHealthMonitor(raw_model)
            print(f"  SKA health monitor attached: {monitor.n_ska} SKA layers, "
                  f"diag_every={args.diag_every}")
        except Exception as e:
            print(f"  SKA health monitor disabled: {e}")
            monitor = None
        if args.diag_grad:
            if is_ddp:
                # rank-0-only backward would desync the DDP reducer
                print("  SKA grad-flow monitor skipped under DDP")
            else:
                grad_monitor = GradFlowMonitor(raw_model)
                print("  SKA grad-flow monitor attached")

    if is_ddp:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], find_unused_parameters=False,
            gradient_as_bucket_view=args.ddp_gradient_as_bucket_view)
        if is_main:
            print(f"  DDP: no_sync={args.ddp_no_sync}, "
                  f"gradient_as_bucket_view={args.ddp_gradient_as_bucket_view}, "
                  f"SKA readout block={cfg.ska_readout_block_size}", flush=True)

    if not args.data_dir:
        raise SystemExit("Run pretokenize.py first and pass --data_dir (dual-stream).")
    train_ds = MemmapPackedDataset(args.data_dir, args.max_seq_len, seed=args.seed)
    if is_main:
        has_w = train_ds.weights is not None
        print(f"  Data: {len(train_ds):,} samples, {train_ds.n_tokens/1e9:.2f}B tokens, "
              f"recall-weights={'on' if has_w else 'off (all ones)'}")

    sampler = None
    if is_ddp:
        # rank=GLOBAL. DistributedSampler would default to dist.get_rank()
        # (already global) if we passed nothing; passing local_rank actively
        # overrode it with the wrong value.
        sampler = torch.utils.data.distributed.DistributedSampler(
            train_ds, num_replicas=world_size, rank=global_rank, shuffle=True)

    # §6/§7: both sections come off the materialized spec.yaml, which the run
    # layer has already written into run_dir by the time this process starts.
    # The applier is built BEFORE the optimizer for two reasons: a freeze
    # schedule decides whether the optimizer must cover frozen parameters
    # (§6.5), and binding against the live model is where an empty match becomes
    # a startup error rather than a silent no-op (§6.4).
    group_specs, schedule_specs = read_spec_extensions(args.spec)
    applier = ScheduleApplier(raw_model, schedule_specs)
    if is_main and schedule_specs:
        print(f"  Schedules active: {sorted(schedule_specs)}", flush=True)
    if is_main and group_specs:
        print(f"  optim.groups: {[g.match for g in group_specs]}", flush=True)

    optimizer = torch.optim.AdamW(
        _param_groups(raw_model, args.weight_decay, groups=group_specs,
                      lr=args.learning_rate,
                      include_frozen=applier.freezes_parameters),
        lr=args.learning_rate, betas=(0.9, 0.95),
        weight_decay=args.weight_decay, fused=True)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=args.warmup_steps,
        num_training_steps=args.max_steps)
    # dtype from the config, --bf16 still only switches autocast off. A scaler
    # appears iff compute_precision is fp16 (derived, never configured).
    autocast_ctx, grad_scaler = amp_for(cfg, 'cuda', enabled=args.bf16)

    if is_main and args.wandb_project:
        import wandb
        ch = config_hash(cfg)
        # group runs by experiment so seeds/replicas of one config cluster
        # together, e.g. "p2a-rank-440m-c64c424d" (see scaling plan Phase 0).
        group = args.wandb_group or f"{args.phase_tag}-{args.model_size}-{ch[:8]}"
        wandb.init(project=args.wandb_project,
                   name=f"{args.model_type}-{args.model_size}-seed{args.seed}",
                   group=group,
                   config={**vars(args), "cfg_hash": ch})

    # §5: exact resume. resume.pt is a rolling file holding optimizer +
    # scheduler + RNG + epoch + samples-consumed, always written together
    # with the matching step_<N>/ archival checkpoint (see _save_all below)
    # so resume.pt's named step always has real weights to pair with.
    # (preempt_flag/install_sigusr1_handler moved to the top of this
    # function -- see the comment there.)
    start_step, start_epoch, start_samples_consumed = 0, 0, 0
    start_epoch_start_step = 0
    log_window = None
    # Promote --resume_if_available to --resume once, here, so exactly one code
    # path below reads resume state. Announced loudly because "did this job
    # continue or restart?" is the first question to ask of a requeued run, and
    # guessing it from a loss curve after the fact is how 33,000 wasted steps
    # go unnoticed.
    if args.resume_if_available and not args.resume:
        _rp = os.path.join(args.output_dir, "resume.pt")
        if os.path.exists(_rp):
            args.resume = True
            if is_main:
                print(f"  --resume_if_available: found {_rp}, RESUMING", flush=True)
        elif is_main:
            print("  --resume_if_available: no resume.pt, starting FRESH", flush=True)
    if args.resume:
        resume_path = os.path.join(args.output_dir, "resume.pt")
        if not os.path.exists(resume_path):
            raise SystemExit(f"--resume given but no resume.pt at {resume_path}")
        # On a spot restart all local ranks can share the same file-backed
        # pages while restoring instead of allocating a CPU copy per rank.
        resume_state = load_resume_state(resume_path, mmap=bool(spot_seconds))
        ckpt_dir = os.path.join(args.output_dir, f"step_{resume_state['step']}")
        model_path = os.path.join(ckpt_dir, "model.pt")
        if not os.path.exists(model_path):
            raise SystemExit(
                f"resume.pt names step {resume_state['step']} but {model_path} "
                f"is missing -- archival checkpoint and resume.pt must be "
                f"written together")
        raw_model.load_state_dict(
            torch.load(model_path, map_location="cpu", weights_only=True,
                       mmap=bool(spot_seconds)))
        start_step, start_epoch, start_samples_consumed = apply_resume_state(
            resume_state, optimizer=optimizer, scheduler=scheduler)
        # §6.5: the step the interrupted epoch BEGAN at, so a seq_len curriculum
        # resumes the epoch at the length its uninterrupted twin was using.
        # `.get` so a resume.pt written before this key existed still loads -- it
        # falls back to the resumed step, which is exactly right for the only
        # case that can produce such a file (no seq_len schedule, where the value
        # is unused anyway).
        start_epoch_start_step = resume_state.get("epoch_start_step", start_step)
        log_window = resume_state.get("log_window")
        # Release the CPU copy of Adam's moments on every rank after restore.
        del resume_state
        if is_main:
            print(f"  Resumed from {ckpt_dir} at step {start_step}, "
                  f"epoch {start_epoch}, samples_consumed {start_samples_consumed}")

    def _save_all(step, epoch, samples_consumed, log_window=None,
                  epoch_start_step=0, dirname=None):
        _save_checkpoint(raw_model, cfg, tokenizer, step, args, dirname=dirname,
                         durable=bool(spot_seconds))
        resume_path = os.path.join(args.output_dir, "resume.pt")
        # The logging window travels with the resume state, and is PASSED IN
        # because the loop owns those counters -- reading them from an enclosing
        # scope here is what broke when the loop moved out (NameError on the
        # preempt path, caught by test_module_import_health).
        #
        # Without it, the first
        # progress line after a resume averages over a SHORT window -- the run
        # that stopped at 266 reports steps 267..270 while an uninterrupted run
        # reports 261..270 -- so the two logs disagree at exactly one step even
        # though training is bit-identical. Measured at 0.0011 in job 440211,
        # with every later step at 0.000000.
        #
        # Fixed here rather than excused in the comparator: "ignore the delta at
        # the first post-resume log" is a standing exemption at the one step a
        # real resume bug would show up first.
        save_resume_state(resume_path, step=step, epoch=epoch,
                           samples_consumed=samples_consumed,
                           optimizer=optimizer, scheduler=scheduler,
                           durable=bool(spot_seconds),
                           # Schedules themselves need nothing checkpointed --
                           # they are pure functions of global step (§6.2). The
                           # one exception is which step the current epoch began
                           # at, which the seq_len curriculum needs and cannot
                           # recompute after a mid-epoch restart.
                           extra={"log_window": dict(log_window or {}),
                                  "epoch_start_step": int(epoch_start_step)})
        # Last, so a crash anywhere above leaves MORE history, not less.
        prune_step_checkpoints(args.output_dir, current_step=step if spot_seconds else None)

    model.train()
    # step/micro_step/running_loss/loss_count/tokens_seen are the LOOP's
    # counters now and are initialised there; t_start stays because the
    # post-training summary below prints against it.
    t_start = time.time()
    # Which loss convention this loop is running. ShardTask means "the dataset
    # already offset input_ids/labels, so score positionally, inside the model,
    # carrying loss_weights" -- exactly what this file did inline. Naming it makes
    # the convention explicit at the top of the loop rather than implicit in the
    # forward call, and it is the seam SyntheticTask attaches to next.
    task = ShardTask()
    result = run_training_loop(
        task=task, model=model, raw_model=raw_model, optimizer=optimizer,
        scheduler=scheduler, args=args, device=device, train_ds=train_ds,
        autocast_ctx=autocast_ctx, _save_all=_save_all,
        start_step=start_step, start_epoch=start_epoch,
        start_samples_consumed=start_samples_consumed,
        log_window=log_window, spot_save_seconds=spot_seconds,
        applier=applier, start_epoch_start_step=start_epoch_start_step,
        is_main=is_main, is_ddp=is_ddp, world_size=world_size,
        local_rank=local_rank, global_rank=global_rank,
        sampler=sampler, monitor=monitor,
        grad_monitor=grad_monitor, preempt_flag=preempt_flag, t_start=t_start)
    step, tokens_seen = result.step, result.tokens_seen
    if result.preempted:
        # Teardown stays here because setup does. The loop reports; it does not
        # dismantle a process group it did not create.
        if is_ddp:
            torch.distributed.destroy_process_group()
        return

    if is_main:
        # The spot supervisor treats final/ as terminal. A power loss while
        # writing its contents must leave that directory absent on restart.
        dirname = ".spot-final.pending" if spot_seconds else "final"
        _save_checkpoint(raw_model, cfg, tokenizer, step, args, dirname=dirname,
                         durable=bool(spot_seconds))
        if spot_seconds:
            os.replace(os.path.join(args.output_dir, dirname),
                       os.path.join(args.output_dir, "final"))
            fsync_path(args.output_dir)
        print(f"\nDone in {(time.time()-t_start)/3600:.1f}h, {tokens_seen/1e9:.2f}B tokens")
        if args.eval_on_final:
            _write_final_quick_eval(raw_model, cfg, args, device)
    if is_ddp:
        torch.distributed.destroy_process_group()


def _write_final_quick_eval(model, cfg, args, device):
    """Score the finished model and leave the result where the searcher reads it.

    This closes the adaptive search's one hard dependency. Optuna reads a trial's
    objective from ``run_dir/eval/<ckpt>/quick_eval.json``, and until now NOTHING
    in the launch path wrote it -- not this file, not the sbatch template. The only
    caller anywhere was scripts/verify_search_and_provenance.sbatch, by hand. So a
    study trained N models successfully and recorded N FAILs, having paid for all
    of them.

    Opt-in, and that matters in both directions. Ordinary runs and static sweeps
    stay byte-identical by default, so nothing already on record moves; and a
    search-launched run gets its score on the GPU node where the model already
    lives, rather than shipping the eval to a driver that may have no GPU.

    Deliberately non-fatal. A run that trained for hours and then hit a missing
    val shard should not be thrown away over its score -- the searcher already
    treats an unreadable objective as FAIL, which is the correct outcome, and it
    reaches that conclusion from the absent file rather than from a crash. So this
    warns and returns.

    Runs on the main rank only (its caller is inside `if is_main`), since two
    ranks writing one JSON is a race for no benefit.
    """
    from experimentation.evaluation.quick_eval import run_quick_eval, write_quick_eval

    val_dir = args.eval_data_dir or args.data_dir
    if not val_dir:
        print("  [eval_on_final] no --eval_data_dir or --data_dir; skipping")
        return
    checkpoint = os.path.join(args.output_dir, "final", "model.pt")
    try:
        was_training = model.training
        model.eval()
        metrics = run_quick_eval(
            model, device, data_dir=val_dir,
            max_seq_len=min(args.max_seq_len, 1024),
            batch_size=max(1, args.per_device_train_batch_size // 2),
            max_batches=args.eval_on_final_batches, ska_ablation=True)
        written = write_quick_eval(checkpoint, metrics)
        full = metrics.get("full", {})
        print(f"  [eval_on_final] loss {full.get('loss'):.4f} "
              f"ppl {full.get('ppl'):.2f} -> {written}")
        if was_training:
            model.train()
    except Exception as exc:                       # noqa: BLE001
        # See the docstring: a lost score must not lose the training run.
        print(f"  [eval_on_final] FAILED ({type(exc).__name__}: {exc}); "
              f"the run's checkpoints are intact and the searcher will read "
              f"this trial as FAIL")


def checkpoint_meta(cfg, step, model_type, model_size):
    """Metadata dict saved alongside every checkpoint.

    Includes the content-addressed ``cfg_hash`` so a checkpoint can always be
    traced back to its exact config (scaling plan Phase 0, reproducibility infra).

    ``code_id`` and ``dirty`` answer the other half of "what did this run do?"
    (run-provenance design 4.1). ``cfg_hash`` pins the *config*; nothing here
    pinned the *code*, so a checkpoint separated from its run directory was
    unattributable -- and separation is routine, since evaluation/evaluate.py
    takes a bare ``--checkpoint <path>`` and evaluation/harness.py rebuilds all
    its provenance from this dict alone. Results carried ``git_commit`` in
    evaluation/result.py's envelope while the checkpoints they scored did not.

    ``dirty`` travels with ``code_id`` because a commit hash recorded from an
    uncommitted tree does not describe the code that ran, and after the fact
    there is no way to tell the two cases apart.

    meta.pt is not hashed into any identity, so this is purely additive.
    """
    return {
        "step": step,
        "cfg": cfg,
        "cfg_hash": config_hash(cfg),
        "model_type": model_type,
        "model_size": model_size,
        "torch_version": torch.__version__,
        "code_id": git_commit(),
        "dirty": bool(git_dirty_paths()),
    }


def _save_checkpoint(model, cfg, tokenizer, step, args, dirname=None, *, durable=False):
    dirname = dirname or f"step_{step}"
    ckpt_dir = os.path.join(args.output_dir, dirname)
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(ckpt_dir, "model.pt"))
    torch.save(checkpoint_meta(cfg, step, args.model_type, args.model_size),
               os.path.join(ckpt_dir, "meta.pt"))
    tokenizer.save_pretrained(ckpt_dir)
    if durable:
        # Persist the weights, metadata and directory entries before the
        # rolling resume file (or the final directory rename) refers to them.
        with os.scandir(ckpt_dir) as entries:
            for entry in entries:
                if entry.is_file(follow_symlinks=False):
                    fsync_path(entry.path)
        fsync_path(ckpt_dir)
        fsync_path(args.output_dir)
    print(f"  Saved checkpoint to {ckpt_dir}  (cfg_hash={config_hash(cfg)[:8]})")


def read_spec_extensions(spec_path):
    """Read the two optional sections of a materialized spec.yaml that are too
    structured for CLI flags: `optim.groups` (§7) and `schedules` (§6).

    Returns ``(groups, schedules)``, both empty when `spec_path` is None -- so a
    bare `python -m experimentation.training.train` invocation is completely
    unaffected by either mechanism.

    Reads the file raw rather than going through
    `experimentation.run.resolve.load_materialized_spec` on purpose: that would
    make the training layer depend on the run layer, and would re-validate the
    whole model key-set here, turning any spec.yaml written by an older schema
    into a trainer crash. Both sections are still validated -- an unknown
    schedule target or a malformed group raises here, at startup, rather than
    becoming a silent no-op (§6.4).
    """
    import yaml

    if spec_path is None:
        return (), {}
    path = os.fspath(spec_path)
    if not os.path.exists(path):
        raise SystemExit(f"--spec given but no spec.yaml at {path}")
    raw = yaml.safe_load(open(path).read()) or {}
    groups = parse_group_specs((raw.get("optim") or {}).get("groups"))
    schedules = raw.get("schedules") or {}
    # Construction validates; ScheduleApplier re-validates against the live
    # model (empty match -> raise), which needs the model and so happens later.
    validate_schedules(schedules)
    return groups, schedules


def epoch_seq_len(applier, epoch_start_step, default):
    """The sequence length this epoch should run at (§6.5).

    Keyed on the step the EPOCH BEGAN, never on the current step. An
    uninterrupted run holds one seq_len for a whole epoch, so a run resumed
    mid-epoch must not pick up a value from a breakpoint its epoch already
    crossed -- that would rebuild the dataset at a different length than its
    uninterrupted twin and desync the resume index arithmetic. `epoch_start_step`
    is checkpointed into resume.pt for exactly this reason.

    `default` is the CLI/config max_seq_len, used both as the fallback and as the
    ceiling: the model is built once for model.max_seq_len, so a curriculum that
    walks past it must fail here, at the epoch boundary, rather than deep in the
    forward on a compute node.
    """
    scheduled = applier.seq_len_at(epoch_start_step)
    if scheduled is None:
        return default
    if scheduled > default:
        raise ValueError(
            f"data.seq_len schedule reaches {scheduled} at step "
            f"{epoch_start_step}, but the model was built for "
            f"max_seq_len={default}. Raise model.max_seq_len to the "
            f"curriculum's maximum, or lower the schedule.")
    if scheduled <= 0:
        raise ValueError(f"data.seq_len schedule produced {scheduled}; must be > 0")
    return scheduled


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model_type", type=str, default="koopman",
                   choices=["koopman", "mamba_attn", "mamba_only",
                            "mamba_ska_swiglu", "mamba_ska_koopman"])
    p.add_argument("--model_size", type=str, default="50m",
                   help="model size name (a CONFIG_REGISTRY key, e.g. 50m or "
                        "180m) or path to a custom YAML config")
    p.add_argument("--init_from", type=str, default=None,
                   help="path to a base checkpoint model.pt for a WEIGHTS-ONLY "
                        "warm start (continued pretraining). Loads weights only; "
                        "optimizer/schedule/step are fresh (new cosine over "
                        "--max_steps). Must match --model_size architecture and "
                        "the tokenizer vocab of the base checkpoint.")
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--tokenizer", type=str, default="meta-llama/Llama-2-7b-hf")
    p.add_argument("--max_seq_len", type=int, default=2048)
    p.add_argument("--per_device_train_batch_size", type=int, default=8)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)
    p.add_argument("--max_steps", type=int, default=100000)
    p.add_argument("--learning_rate", type=float, default=6e-4)
    p.add_argument("--warmup_steps", type=int, default=2000)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no_bf16", action="store_false", dest="bf16")
    p.add_argument("--compile", action="store_true", default=True)
    p.add_argument("--no_compile", action="store_false", dest="compile")
    p.add_argument("--gradient_checkpointing", action="store_true", default=True)
    p.add_argument("--no_gradient_checkpointing", action="store_false", dest="gradient_checkpointing")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--ddp", action="store_true", default=False)
    p.add_argument("--ddp_no_sync", action="store_true",
                   help="only synchronize gradients on the last microbatch of each update")
    p.add_argument("--ddp_gradient_as_bucket_view", action="store_true",
                   help="let DDP use its all-reduce buckets as gradient storage")
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--diag_enable", action="store_true", default=False,
                   help="emit SKA health metrics (spectral radius, lambda_min, "
                        "gap, write-gate, residual ratio) to console/wandb")
    p.add_argument("--diag_every", type=int, default=500,
                   help="SKA health diagnostics cadence (steps). 100 for 50M, "
                        "500 for 440M+.")
    p.add_argument("--diag_grad", action="store_true", default=False,
                   help="also track SKA vs Mamba gradient-norm flow (one extra "
                        "fwd+bwd per diagnostic step; skipped under DDP)")
    p.add_argument("--save_steps", type=int, default=5000)
    p.add_argument("--output_dir", type=str, default="./koopman-440m-fast")
    p.add_argument("--wandb_project", type=str, default=None)
    p.add_argument("--wandb_group", type=str, default=None,
                   help="override the wandb group (default: <phase_tag>-<model_size>-<cfg_hash[:8]>)")
    p.add_argument("--phase_tag", type=str, default="run",
                   help="experiment tag used in the default wandb group name")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval_on_final", action="store_true", default=False,
                   help="after the final checkpoint, run quick_eval and write "
                        "run_dir/eval/final/quick_eval.json -- the file the "
                        "adaptive searcher reads a trial's objective from. Off by "
                        "default so ordinary runs and static sweeps stay "
                        "byte-identical; set by build_train_argv for "
                        "search-launched runs")
    p.add_argument("--eval_data_dir", type=str, default=None,
                   help="held-out shard for --eval_on_final (default: --data_dir)")
    p.add_argument("--eval_on_final_batches", type=int, default=8,
                   help="batches to score for --eval_on_final. Small on purpose: "
                        "this runs once per trial across a whole study")
    p.add_argument("--deterministic", action="store_true", default=False,
                   help="enable torch deterministic algorithms + seeded dataloader "
                        "(reproducible loss curves; lower throughput)")
    p.add_argument("--resume", action="store_true", default=False,
                   help="resume from <output_dir>/resume.pt + its matching "
                        "step_<N>/model.pt (optimizer, scheduler, RNG, and "
                        "dataloader position restored exactly; §5)")
    p.add_argument("--resume_if_available", action="store_true", default=False,
                   help="resume exactly as --resume when <output_dir>/resume.pt "
                        "exists, and start fresh when it does not. This is the "
                        "flag a REQUEUED job needs: Slurm re-runs the original "
                        "sbatch verbatim, so a requeue-safe launch line cannot "
                        "use --resume (which hard-exits on the first attempt, "
                        "when no resume.pt exists yet) and cannot omit it "
                        "(which silently restarts a multi-day run at step 0).")
    p.add_argument("--spec", type=str, default=None,
                   help="path to the materialized spec.yaml written by "
                        "experimentation.run. Supplies the two sections too "
                        "structured for flags: optim.groups (per-group "
                        "lr_mult/weight_decay, design §7) and schedules "
                        "(time-varying values, design §6). Omit for a plain CLI "
                        "run -- both are then inert.")
    return p.parse_args(argv)


def main():
    train(parse_args())


if __name__ == "__main__":
    main()
