"""One isolated GPU, one completed snapshot, no distributed or training entry points."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true",
                        help="freeze snapshot and committed checkout, submit one Slurm job")
    parser.add_argument("--checkpoint", type=Path, required=True, help="step_N directory or model.pt")
    parser.add_argument("--heldout", type=Path, required=True, help="disjoint packed validation shard")
    parser.add_argument("--train-dir", type=Path, help="optional packed training shard for alias checks")
    parser.add_argument("--output", type=Path, required=True, help="new results directory")
    parser.add_argument("--sequences", type=int, default=64)
    parser.add_argument("--probes", type=int, default=8)
    parser.add_argument("--chunks", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.probes <= args.sequences or args.chunks < 1:
        parser.error("require 1 <= probes <= sequences and chunks >= 1")
    return args


def check_paths(args):
    output = args.output.resolve()
    checkpoint = args.checkpoint.resolve(strict=True)
    inputs = [checkpoint if checkpoint.is_dir() else checkpoint.parent,
              args.heldout.resolve(strict=True)]
    if args.train_dir:
        inputs.append(args.train_dir.resolve(strict=True))
    if any(output == p or p in output.parents for p in inputs):
        raise ValueError("Results must be outside checkpoint and data directories")
    if any((p / "resume.pt").exists() or (p / "metrics" / "train.jsonl").exists()
           for p in output.parents):
        raise ValueError("Refusing to write inside a training run")
    if output.exists() or args.output.is_symlink():
        raise FileExistsError(f"Choose a new results directory: {output}")
    return output


def check_process():
    for key in ("WORLD_SIZE", "LOCAL_WORLD_SIZE", "SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE"):
        if int(os.environ.get(key, "1")) != 1:
            raise RuntimeError(f"{key} must be 1. Launch a separate single-task allocation.")
    if any(k in os.environ for k in ("RANK", "LOCAL_RANK", "TORCHELASTIC_RUN_ID")):
        raise RuntimeError("Run directly outside torchrun")


def check_gpu(torch):
    if torch.distributed.is_initialized() or torch.cuda.device_count() != 1:
        raise RuntimeError("Require exactly one separately allocated visible GPU and no DDP")
    prop = torch.cuda.get_device_properties(0)
    uuid = str(prop.uuid)
    if not uuid.startswith("GPU-"):
        uuid = "GPU-" + uuid
    # Query the CUDA device's UUID, not its remapped ordinal on a multi-GPU host.
    result = subprocess.check_output(
        ["nvidia-smi", "--id=" + uuid, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True, timeout=20)
    others = [pid.strip() for pid in result.splitlines() if pid.strip() and pid.strip() != str(os.getpid())]
    if others:
        raise RuntimeError("Visible GPU already has compute processes. Use a separate idle GPU.")
    return dict(device=prop.name, uuid=uuid, torch=str(torch.__version__), cuda=torch.version.cuda)


def main():
    args = arguments()
    check_process()
    out = check_paths(args)
    if args.submit:
        from .submit import submit
        submit(args, out)
        return
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="ska30b-", dir=os.getenv("SLURM_TMPDIR")) as temp:
        for var in ("TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR",
                    "CUDA_CACHE_PATH"):
            os.environ[var] = os.path.join(temp, var)
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        os.environ.setdefault("MAX_JOBS", "4")
        import torch
        gpu = check_gpu(torch)
        from experimentation.training.repro import enable_determinism, seed_everything
        from .load import load_checkpoint, load_heldout
        from .report import report
        from .run import evaluate

        enable_determinism(warn_only=True)
        seed_everything(42)
        device = torch.device("cuda:0")
        torch.set_num_threads(1)
        out.mkdir(parents=True, exist_ok=False)
        try:
            print(f"Loading {args.checkpoint} on {gpu['device']}", flush=True)
            model, cfg, ckpt = load_checkpoint(args.checkpoint, device)
            batch, data = load_heldout(args.heldout, cfg, args.sequences, args.train_dir)
            if data["shared_fineweb_files"]:
                raise ValueError("Shared FineWeb source files. Provide an independent held-out shard.")
            rev = Path("SKA30B_REVISION")
            revision = (rev.read_text().strip() if rev.is_file() else subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())
            manifest = dict(checkpoint=ckpt, data=data, probes=args.probes, chunks=args.chunks,
                            seed=42, gpu=gpu, eval_commit=revision or None,
                            job_id=os.getenv("SLURM_JOB_ID"))
            (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            print(json.dumps(manifest), flush=True)
            results = evaluate(model, batch, device, out, args.probes, args.chunks)
            report(out, manifest, *results)
            info = dict(seconds=time.monotonic() - started,
                        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30)
            (out / "complete.json").write_text(json.dumps(info) + "\n")
            print(f"Completed {out / 'report.md'} {info}", flush=True)
        except BaseException as exc:
            # A marker is local and contains no traceback, credentials or input paths.
            # Hard kills and failures before directory creation remain unknown.
            kind = ('interrupted' if isinstance(exc, KeyboardInterrupt) else
                    'out_of_memory' if isinstance(exc, torch.cuda.OutOfMemoryError) else
                    'evaluation_exception')
            try:
                (out / 'failure.json').write_text(json.dumps({'kind': kind}) + '\n')
            except OSError:
                pass  # Retain the original exception.
            raise


if __name__ == "__main__":
    main()
