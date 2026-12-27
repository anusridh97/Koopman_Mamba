"""Map a RunSpec onto experimentation.training.train's CLI.

Split out of launch.py, whose name said "where to run it" while most of its lines
were "what command to run". This half is pure -- no subprocess, no sbatch, no
filesystem except write_model_config -- and it is where the load-bearing
knowledge lives: the grad-accum exactness check, the --no_compile /
--no_gradient_checkpointing cudagraph interaction, and save_steps scaling.
train.py itself is frozen and is not modified by this design (§3.4).
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import List, Optional, Tuple

from experimentation.atomic_io import atomic_write_json
from experimentation.run.spec import RunSpec, ShardDataSpec

__all__ = ["ddp_grad_accum", "batch_plans", "write_model_config",
           "build_train_argv"]


def ddp_grad_accum(effective_batch: int, per_device_batch_size: int,
                    world_size: int) -> int:
    """Gradient-accumulation steps that hold effective batch size constant as
    world_size (GPU count) changes. Mirrors pretrain.sh's
    `GA_USE=$(( GA / NPROC ))`, but as a pure, unit-tested function instead
    of untested shell arithmetic (§3.4) -- and unlike the shell version,
    raises rather than silently truncating when the division isn't exact.
    """
    if world_size < 1:
        raise ValueError("world_size must be >= 1")
    per_step = per_device_batch_size * world_size
    if effective_batch % per_step != 0:
        raise ValueError(
            f"effective_batch={effective_batch} is not a multiple of "
            f"per_device_batch_size*world_size={per_step}")
    return max(1, effective_batch // per_step)


def batch_plans(effective_batch: int, initial_pdbs: int,
                minimum_pdbs: int = 1) -> List[Tuple[int, int]]:
    """Microbatch/accumulation splits to try, largest microbatch first.

    The other half of ddp_grad_accum. That function validates one chosen split
    and raises when it does not divide exactly; this one lists the legal splits
    in the order to attempt them, so a config that OOMs can halve its microbatch
    and double accumulation instead of failing outright.

    Every rung preserves `effective_batch` exactly, which is the point --
    effective batch is the quantity that affects the result, and a "retry" that
    quietly changed it would be measuring something else. Splits that do not
    divide evenly are skipped rather than rounded, for the same reason.

    A caveat that belongs with the caller, not here: `per_device_batch_size`
    lives in OptimSpec, which is hashed whole into run_id, so descending a rung
    changes a run's identity even though its science does not. Arguably it
    belongs in RuntimeSpec ("the same experiment run differently"), but moving it
    would move every existing run's identity -- a deliberate, separately-recorded
    change, not a side effect of adding a retry.
    """
    if effective_batch < 1 or initial_pdbs < 1 or minimum_pdbs < 1:
        raise ValueError(
            f"batch sizes must be positive; got effective_batch={effective_batch}, "
            f"initial_pdbs={initial_pdbs}, minimum_pdbs={minimum_pdbs}")

    plans: List[Tuple[int, int]] = []
    pdbs = min(initial_pdbs, effective_batch)
    while pdbs >= minimum_pdbs:
        if effective_batch % pdbs == 0:
            plans.append((pdbs, effective_batch // pdbs))
        next_pdbs = pdbs // 2
        if next_pdbs == pdbs:            # pdbs == 0 guard; loop must terminate
            break
        pdbs = next_pdbs
    if not plans:
        # One sample per device with full accumulation always divides, so there
        # is always a last resort even when the requested microbatch shares no
        # factor with the effective batch.
        plans = [(1, effective_batch)]
    return plans


def write_model_config(spec: RunSpec, run_dir) -> Path:
    """Write the resolved model config as a standalone JSON file so the
    (frozen) train.py CLI's --model_size can load it via build_config's
    file-path branch, without re-reading configs/*.yaml or touching
    CONFIG_REGISTRY."""
    path = Path(run_dir) / "model_config.json"
    atomic_write_json(path, dataclasses.asdict(spec.model))
    return path


def build_train_argv(spec: RunSpec, run_dir, *, world_size: int = 1,
                      resume: bool = False,
                      eval_on_final: bool = False,
                      eval_data_dir: Optional[str] = None,
                      logging_steps: Optional[int] = None) -> List[str]:
    """Map a RunSpec onto experimentation.training.train's existing CLI flags.
    Only kind='shard' is supported: kind='synthetic' needs TrainTask/
    SyntheticTask (§6.2), a separate, later plan."""
    if logging_steps is not None and int(logging_steps) < 1:
        raise ValueError(
            f"logging_steps must be >= 1, got {logging_steps}: train.py computes "
            f"`step % logging_steps`, and MedianPruner requires interval_steps "
            f">= 1. This is the number that has to be the SAME on both sides -- "
            f"see the search package's pruner interval.")
    if not isinstance(spec.data, ShardDataSpec):
        raise ValueError(
            "build_train_argv only supports data.kind='shard' -- synthetic "
            "runs need TrainTask/SyntheticTask (design §6), not yet "
            "implemented; experimentation.training.train's CLI has no synthetic "
            "data path.")
    run_dir = Path(run_dir)
    model_config_path = run_dir / "model_config.json"
    grad_accum = ddp_grad_accum(spec.optim.effective_batch,
                                 spec.runtime.per_device_batch_size, world_size)
    # train.py's --save_steps default (5000) is silently unreachable for any
    # RunSpec with fewer max_steps than that -- e.g. a short proof-of-pipeline
    # run never writes a single step_<N>/ checkpoint, which also makes
    # --resume untestable (resume.pt is written at the same cadence, §5.3).
    # Scale it off max_steps (three checkpoints over the run, at least one)
    # instead of leaving the CLI default in force unconditionally.
    #
    # CAPPED, because max_steps//3 is a fraction of the RUN while the thing that
    # interrupts a run is a fraction of the CLOCK. A 100B-token run is ~190,735
    # steps, so a third of it is one save per ~29 h -- longer than `batch`'s
    # 2-day limit is generous and 7x longer than `preempt`'s 4-hour cap, so a
    # requeue would throw away hours of work with a valid resume.pt on disk that
    # simply predates it. 2,000 steps is ~16 min at 440M on 64 GPUs and ~55 min
    # at 1.5B, i.e. a bounded loss under either partition's limit.
    # train.py prunes to the newest 2 step_<N>/ dirs, so raising the cadence
    # costs bounded disk rather than one directory per save.
    SAVE_STEPS_CAP = 2000
    save_steps = max(1, min(spec.optim.max_steps // 3, SAVE_STEPS_CAP))
    argv = [
        # §6/§7: schedules and optim.groups are too structured for flags, so the
        # trainer reads them off the materialized spec.yaml. __main__ writes it
        # before handing off to a Launcher, so it always exists by now. Passed
        # unconditionally: a spec with neither section leaves both inert, and
        # making the flag conditional would mean a run could silently drop its
        # schedules if the condition ever drifted.
        "--spec", str(run_dir / "spec.yaml"),
        "--model_size", str(model_config_path),
        "--data_dir", spec.data.shard_dir,
        "--tokenizer", spec.data.tokenizer,
        "--max_seq_len", str(spec.model.max_seq_len),
        "--per_device_train_batch_size", str(spec.runtime.per_device_batch_size),
        "--gradient_accumulation_steps", str(grad_accum),
        "--max_steps", str(spec.optim.max_steps),
        "--learning_rate", str(spec.optim.lr),
        "--warmup_steps", str(spec.optim.warmup_steps),
        "--weight_decay", str(spec.optim.weight_decay),
        "--max_grad_norm", str(spec.optim.grad_clip),
        "--num_workers", str(spec.runtime.workers),
        "--save_steps", str(save_steps),
        "--output_dir", str(run_dir),
        "--seed", str(spec.runtime.seed),
        "--phase_tag", spec.name,
    ]
    # How often the trainer PRINTS a progress line. Omitted when unset, so a
    # hand-launched run keeps train.py's own default -- it has no pruner to agree
    # with. A study MUST set it: `metrics.read_progress` parses those lines and
    # `make_pruner(interval_steps=...)` is consulted on the same cadence, so the
    # two being different numbers meant the pruner was asked about steps no trial
    # ever reported. It reached the pruner and not the trainer, which made the
    # plan printer's "reporting every 25" false and cut the real prune
    # opportunities from 7 to 4.
    if logging_steps is not None:
        argv += ["--logging_steps", str(int(logging_steps))]
    if eval_on_final:
        # The adaptive searcher's objective. Optuna reads a trial's score from
        # run_dir/eval/<ckpt>/quick_eval.json, and nothing in the launch path
        # wrote it -- so a study trained N models and recorded N FAILs, having
        # paid for all of them.
        #
        # Threaded as an argument rather than read off the spec because it is not
        # a property of the EXPERIMENT: the same RunSpec launched by hand and
        # launched by a study must keep the same run_id, and anything in the spec
        # would be hashed into it. A scored run and an unscored run of the same
        # config are the same run.
        argv += ["--eval_on_final"]
        if eval_data_dir:
            argv += ["--eval_data_dir", eval_data_dir]
    # Derived from model.compute_precision, not runtime.precision (design 6):
    # the model config is what is hashed into run identity, so it is the field
    # that can answer "what precision did this run use?" after the fact.
    compute = spec.model.compute_precision
    if compute == "fp16":
        # train.py's CLI has only --bf16/--no_bf16, so fp16 would map onto
        # --no_bf16 and train in fp32 while the config claimed fp16. Refusing
        # beats silently training at the wrong precision; the fp16 path arrives
        # with the training-side wiring (design step 5, which also derives the
        # GradScaler).
        raise ValueError(
            "model.compute_precision='fp16' is not yet launchable: "
            "experimentation.training.train's CLI exposes only --bf16/--no_bf16, "
            "so fp16 would silently train in fp32. The fp16 path needs the "
            "training-side autocast wiring (precision design step 5).")
    argv.append("--bf16" if compute == "bf16" else "--no_bf16")
    # train.py's CLI defaults --compile=True and --gradient_checkpointing=True,
    # but the fused-prefix-scan architecture (ska_prefix_scan=True, any
    # backend) does not tolerate that combination: torch.compile's
    # cudagraph-trees mode captures the whole step, and activation-checkpoint
    # recomputation re-entering the custom autograd Function
    # (_SKAPrefixScanFn) mid-capture raises
    # `torch.AcceleratorError: CUDA error: operation failed due to a previous
    # error during capture` (cudaErrorStreamCaptureInvalidated) -- reproduced
    # on H100 in run 50m-e2e-gpu-smoke (job 415208, run2-resume log), which
    # crashed identically even with ska_backend='pytorch', so this is not
    # scoped to the CUDA kernel specifically. scripts/pretrain.sh already
    # carries `--no_compile --no_gradient_checkpointing` as the known-safe
    # combination for every production 50m/180m run; the run system must not
    # regress behind that by omission.
    if spec.runtime.deterministic:
        argv.append("--deterministic")
    argv.append("--no_compile")
    argv.append("--no_gradient_checkpointing")
    if spec.runtime.ddp and world_size > 1:
        argv.append("--ddp")
        if spec.runtime.ddp_no_sync:
            argv.append("--ddp_no_sync")
        if spec.runtime.ddp_gradient_as_bucket_view:
            argv.append("--ddp_gradient_as_bucket_view")
    if resume:
        argv.append("--resume")
    else:
        # REQUEUE SAFETY. Slurm re-runs the original sbatch verbatim on a
        # requeue (preemption, node failure, or a --dependency chain across
        # `batch`'s 2-day limit), so whatever we emit HERE is what the second
        # attempt runs. Emitting nothing restarts a multi-day run at step 0 in
        # silence; emitting --resume makes the FIRST attempt hard-exit, since
        # train.py raises SystemExit when no resume.pt exists. The
        # if-available form is the only one that is correct on both attempts.
        argv.append("--resume_if_available")
    return argv
