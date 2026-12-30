"""Freeze a completed snapshot before queueing. This path does not import torch."""
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


def _stamp(path):
    stat = path.stat()
    if not path.is_file() or not stat.st_size:
        raise ValueError(f"Not a completed checkpoint file: {path}")
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def submit(args, out):
    root = Path.cwd()
    if not (root / "scripts/ska30b.sbatch").is_file():
        raise RuntimeError("Submit from the evaluation checkout root")
    if not shutil.which("sbatch"):
        raise RuntimeError("Run --submit on a Slurm submit host")
    path = args.checkpoint.resolve(strict=True)
    if path.is_file() and path.name == "model.pt":
        path = path.parent
    src = [path / "model.pt", path / "meta.pt"]
    before = [_stamp(f) for f in src]
    for folder in (args.heldout, args.train_dir):
        if folder:
            for file in ("train.bin", "meta.json"):
                _stamp(folder / file)
    if args.train_dir and (args.train_dir / "train.bin").samefile(args.heldout / "train.bin"):
        raise ValueError("Training and held-out shards alias each other")
    if path.parent in out.parents and path.name.startswith("step_"):
        raise ValueError("Keep the evaluation outside the training checkpoint root")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    out.mkdir(parents=True, exist_ok=False)
    dest = out / "snapshot" / path.name
    dest.mkdir(parents=True)
    print(f"Freezing {path} in {dest}", flush=True)
    for f in src:
        target = dest / f.name
        shutil.copyfile(f, target)
        target.chmod(0o400)
    if before != [_stamp(f) for f in src] or any(
            (dest / f.name).stat().st_size != stamp[2] for f, stamp in zip(src, before)):
        raise RuntimeError("Snapshot changed during copy. No job submitted.")
    # Queue a frozen checkout as well. A later branch update cannot change the job.
    code = out / "source"
    code.mkdir()
    with tempfile_archive(out, revision) as archive:
        subprocess.run(["tar", "-xf", str(archive), "-C", str(code)], check=True)
    (code / "SKA30B_REVISION").write_text(revision + "\n")
    cmd = ["sbatch", "--parsable", "--chdir", str(code), "--output", str(out / "eval-%j.log"),
           str(code / "scripts/ska30b.sbatch"), "--checkpoint", str(dest),
           "--heldout", str(args.heldout.resolve()), "--output", str(out / "results"),
           "--sequences", str(args.sequences), "--probes", str(args.probes),
           "--chunks", str(args.chunks)]
    if args.train_dir:
        cmd += ["--train-dir", str(args.train_dir.resolve())]
    (out / "submission.json").write_text(json.dumps(dict(source_checkpoint=str(path),
        stamps=before, commit=revision, command=cmd), indent=2) + "\n")
    job = subprocess.check_output(cmd, text=True).strip()
    (out / "job.txt").write_text(job + "\n")
    print(f"Submitted {job}. On completion read {out / 'results/report.md'}")


@contextmanager
def tempfile_archive(out, revision):
    with tempfile.NamedTemporaryFile(dir=out) as f:
        subprocess.run(["git", "archive", "--format=tar", revision], stdout=f, check=True)
        yield Path(f.name)
