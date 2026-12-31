"""Recovery tests with trusted, tiny CPU checkpoints and no VM access."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import yaml

from experimentation.run.resolve import materialize, resolve_run_spec
from experimentation.run.spec import run_dir_path
from experimentation.run.train_argv import write_model_config
from koopman_lm.config import config_hash
from scripts import spot_worker as worker

pytestmark = pytest.mark.correctness
ROOT = Path(__file__).resolve().parents[1]


def checkpoint(run, spec, commit, step=3, final=False):
    dest = run / ("final" if final else f"step_{step}")
    dest.mkdir(exist_ok=True)
    torch.save({"model": torch.ones(5)}, dest / "model.pt")
    torch.save({"cfg_hash": config_hash(spec.model), "step": step,
                "code_id": commit, "dirty": False}, dest / "meta.pt")
    if not final:
        torch.save(dict(step=step, epoch=0, samples_consumed=step * 256,
                        optimizer={}, scheduler={}, rng={}), run / "resume.pt")


@pytest.fixture
def job(tmp_path, monkeypatch):
    repo, job, shard, home = (tmp_path / name for name in ("repo", "job", "shard", "home"))
    for path in (repo, job, shard, home):
        path.mkdir()
    monkeypatch.chdir(repo)
    monkeypatch.setattr(worker, "HOME", home)
    monkeypatch.setattr(worker, "BOOT", home / "boot")
    worker.BOOT.write_text("boot2")
    # Exercise a genuinely clean, pinned checkout even in a dirty test tree.
    for name in ("experimentation", "koopman_lm"):
        (repo / name).symlink_to(ROOT / name)
    worker.output("git", "init", "-q")
    worker.output("git", "add", ".")
    worker.output("git", "-c", "user.name=Test", "-c", "user.email=test@example.org",
                  "-c", "commit.gpgsign=false", "commit", "-qm", "test")
    commit = worker.output("git", "rev-parse", "HEAD")
    (job / "checkout").write_text(str(repo))
    (job / "commit").write_text(commit)
    spec_path = ROOT / "configs/runs/peer/ska-1p5b-matched.yaml"
    (job / "run.yaml").write_text(yaml.safe_dump({
        "extends": str(spec_path), "data": {"shard_dir": str(shard), "n_tokens": 32},
        "runtime": {"nodes": 1}}))
    spec = resolve_run_spec(job / "run.yaml")
    (shard / "meta.json").write_text(json.dumps(
        dict(n_tokens=32, mix=spec.data.mix, tokenizer=spec.data.tokenizer, dtype="uint32")))
    (shard / "train.bin").write_bytes(bytes(128))
    run = run_dir_path(job / "train", spec)
    (job / "run-dir").write_text(str(run))
    run.mkdir(parents=True)
    materialize(spec, run)
    write_model_config(spec, run)
    checkpoint(run, spec, commit)
    plan = worker.plan(job, 200)
    cfg = dict(job=str(job), instance="computeinstance-test", session="0" * 32, plan=plan,
               min_step=3, save_seconds=900, legacy_steps=200, observe_boot="boot1", env={})
    worker.write(home / "config.json", cfg)
    worker.status(cfg, "armed")
    monkeypatch.setattr(worker, "instance_id", lambda: cfg["instance"])
    monkeypatch.setattr(worker, "idle", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setenv("PYTHONPATH", str(repo))
    old = signal.getsignal(signal.SIGTERM)
    yield SimpleNamespace(path=job, cfg=cfg, home=home, spec=spec, run=run, commit=commit)
    signal.signal(signal.SIGTERM, old)


def state(job):
    return worker.read(job.home / "status.json")["state"]


def fake_launcher(monkeypatch, job, execute):
    original = subprocess.run

    def run(cmd, **kwargs):
        if cmd[0] != sys.executable:
            return original(cmd, **kwargs)
        assert "--resume" in cmd and "--resume_if_available" not in cmd
        assert "--nproc_per_node=8" in cmd and str(job.run) in cmd
        assert kwargs["env"]["KOOPMAN_SPOT_SAVE_SECONDS"] == "900"
        assert state(job) == "running"
        return SimpleNamespace(returncode=execute(Path(kwargs["env"]["KOOPMAN_SPOT_STOP_FILE"])))

    monkeypatch.setattr(subprocess, "run", run)


def test_check_original_job_from_another_checkout(job):
    proc = subprocess.run([sys.executable, str(ROOT / "scripts/spot_worker.py"), "check",
                           str(job.path)], cwd=job.home, text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr
    assert "--resume" in proc.stdout
    assert not (job.run / "attempts.jsonl").exists()


def test_real_signal_to_supervisor_then_reboot_resumes_once(job, monkeypatch):
    def interrupt(stop):
        assert not stop.exists()
        os.kill(os.getpid(), signal.SIGTERM)
        assert stop.exists()
        checkpoint(job.run, job.spec, job.commit, step=4)
        return 0

    fake_launcher(monkeypatch, job, interrupt)
    worker.service()
    assert state(job) == "interrupted"

    def finish(stop):
        assert not stop.exists()
        checkpoint(job.run, job.spec, job.commit, step=job.spec.optim.max_steps, final=True)
        return 0

    fake_launcher(monkeypatch, job, finish)
    worker.service()
    assert state(job) == "complete"
    worker.service()
    attempts = (job.run / "attempts.jsonl").read_text().splitlines()
    assert [json.loads(line)["resume_step"] for line in attempts] == [3, 4]


def test_observer_never_starts_second_trainer(job, monkeypatch):
    job.cfg["observe_boot"] = "boot2"
    worker.write(job.home / "config.json", job.cfg)
    monkeypatch.setattr(worker.time, "sleep", lambda _: checkpoint(
        job.run, job.spec, job.commit, step=job.spec.optim.max_steps, final=True))
    worker.service()
    assert state(job) == "complete"
    assert not (job.run / "attempts.jsonl").exists()


@pytest.mark.parametrize("change", ["wrong-commit", "wrong-ranks", "no-weights", "no-resume",
                                    "partial-final", "wrong-final", "wrong-vm", "wrong-shard",
                                    "older-step", "dirty", "busy", "wrong-gpus", "corrupt"])
def test_refuse_unsafe_recovery(job, monkeypatch, change):
    if change == "wrong-commit":
        (job.path / "commit").write_text("x")
    elif change == "wrong-ranks":
        spec = job.path / "run.yaml"
        spec.write_text(spec.read_text().replace("nodes: 1", "nodes: 8"))
    elif change == "no-weights":
        (job.run / "step_3/model.pt").unlink()
    elif change == "no-resume":
        (job.run / "resume.pt").unlink()
    elif change == "partial-final":
        (job.run / "final").mkdir()
    elif change == "wrong-final":
        checkpoint(job.run, job.spec, job.commit, step=1, final=True)
    elif change == "wrong-vm":
        monkeypatch.setattr(worker, "instance_id", lambda: "computeinstance-other")
    elif change == "wrong-shard":
        (Path(job.spec.data.shard_dir) / "weights.bin").write_bytes(bytes(32))
    elif change == "older-step":
        checkpoint(job.run, job.spec, job.commit, step=2)
    elif change == "dirty":
        Path("stray").touch()
    elif change == "busy":
        monkeypatch.setattr(worker, "idle", lambda: False)
    elif change == "wrong-gpus":
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    elif change == "corrupt":
        (job.run / "step_3/model.pt").write_bytes(b"truncated")
    with pytest.raises((RuntimeError, OSError, ValueError)):
        worker.service()
    assert state(job) == "failed"
    assert not (job.run / "attempts.jsonl").exists()
    worker.service()  # no automatic retry after an integrity failure


def test_exclusive_writer(job):
    with (job.path / ".spot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            worker.serve(job.cfg)
    assert not (job.run / "attempts.jsonl").exists()


@pytest.mark.parametrize("rc", [0, 1])
def test_failure_or_clean_exit_without_progress_is_not_completion(job, monkeypatch, rc):
    fake_launcher(monkeypatch, job, lambda _: rc)
    with pytest.raises(RuntimeError):
        worker.service()
    assert state(job) == "failed"


def test_unit_and_watch_command(job, monkeypatch):
    unit = worker.unit_text(job.cfg)
    assert "KillMode=mixed" in unit and "TimeoutStopSec=55" in unit
    assert str(job.path) in unit and sys.executable in unit
    path = job.home / "ssh.pub"
    path.write_text("ssh-ed25519 abc user@host")
    monkeypatch.setattr(worker, "Path", lambda _: path)
    cmd = worker.watch_command(job.cfg)
    assert "--apply" not in cmd and job.cfg["session"] in cmd and "--host-key abc" in cmd


def test_legacy_checkout_shortens_only_save_steps(job, monkeypatch):
    original = Path.read_text

    def legacy(path, *args, **kwargs):
        if str(path) == "experimentation/training/train.py":
            return "# pre-timer trainer"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", legacy)
    p = worker.plan(job.path, 200)
    expected = list(job.cfg["plan"]["cmd"])
    expected[expected.index("--save_steps") + 1] = "200"
    assert not p["native"] and p["cmd"] == expected


def test_disable_does_not_signal_existing_training(job, monkeypatch):
    cmds = []
    monkeypatch.setattr(sys, "argv", ["worker", "disable"])
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kwargs: cmds.append(cmd))
    worker.main()
    assert cmds == [["sudo", "systemctl", "disable", "koopman-spot.service"]]
    worker.status(job.cfg, "running")
    assert state(job) == "paused"
    worker.service()
    assert not (job.run / "attempts.jsonl").exists()


def test_install_only_enables_monitor_on_current_boot(job, monkeypatch):
    cmds = []
    original = subprocess.run
    unit = job.home / "koopman-spot.service"
    monkeypatch.setattr(worker, "UNIT", unit)
    monkeypatch.setattr(worker, "watch_command", lambda cfg: "check watcher")
    monkeypatch.setattr(worker, "idle", lambda: False)
    if os.getuid() == 0:
        monkeypatch.setattr(os, "getuid", lambda: worker.pwd.getpwnam("nobody").pw_uid)
    monkeypatch.setattr(sys, "argv", ["worker", "install", str(job.path)])
    monkeypatch.setenv("HF_TOKEN", "do-not-copy")
    monkeypatch.setenv("NEBIUS_IAM_TOKEN", "do-not-copy")

    def run(cmd, **kwargs):
        if cmd[0] != "sudo":
            return original(cmd, **kwargs)
        cmds.append(cmd)
        if cmd[1] == "tee":
            unit.write_text(kwargs["input"])

    monkeypatch.setattr(subprocess, "run", run)
    worker.main()
    cfg = worker.read(job.home / "config.json")
    assert "do-not-copy" not in json.dumps(cfg)
    assert cfg["observe_boot"] == worker.BOOT.read_text()
    assert worker.read(job.home / "status.json")["boot_id"] == cfg["observe_boot"]
    assert "KillMode=mixed" in unit.read_text()
    assert cmds[-1] == ["sudo", "systemctl", "enable", "--now", unit.name]


def test_observer_reports_early_exit(job, monkeypatch):
    job.cfg["observe_boot"] = worker.BOOT.read_text()
    worker.write(job.home / "config.json", job.cfg)
    monkeypatch.setattr(worker.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="went idle"):
        worker.service()
    assert state(job) == "failed"


@pytest.mark.slow
def test_worker_resumes_real_cpu_launcher(job, monkeypatch):
    """Real CLI, local launcher, stop file and trainer. Fake only machine readiness."""
    from experimentation.training.data.pretokenize import write_synthetic_corpus
    from test_train_preemption_handler import (_write_offline_tokenizer,
                                                _write_tiny_all_ska_model_config)

    job_dir = job.path
    tok = _write_offline_tokenizer(str(job_dir / "tok"))
    data = write_synthetic_corpus(str(job_dir / "data"), n_tokens=2000,
                                  vocab_size=64, seed=0, tokenizer=tok)
    model = _write_tiny_all_ska_model_config(job_dir / "config.json")
    spec_file = job_dir / "run.yaml"
    spec_file.write_text(yaml.safe_dump({
        "name": "offline", "model": model,
        "data": {"kind": "shard", "shard_dir": data, "n_tokens": 2000, "tokenizer": tok, "mix": "synthetic"},
        "optim": {"max_steps": 3, "warmup_steps": 1, "lr": 0.001, "effective_batch": 2},
        "runtime": {"per_device_batch_size": 2, "workers": 0}}))
    run = run_dir_path(job_dir / "train", resolve_run_spec(spec_file))
    (job_dir / "run-dir").write_text(str(run))
    stop = job_dir / "stop"
    stop.touch()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    subprocess.run([sys.executable, "-m", "experimentation.run", str(spec_file),
                    "--run_root", str(job_dir / "train")], check=True, timeout=90,
                   env=dict(os.environ, KOOPMAN_SPOT_STOP_FILE=str(stop),
                            KOOPMAN_SPOT_SAVE_SECONDS="900"))
    plan = worker.plan(job_dir, 200)
    assert worker.validate_checkpoint(plan) == 1
    job.cfg.update(plan=plan, min_step=1)
    worker.write(job.home / "config.json", job.cfg)
    worker.service()
    assert state(job) == "complete"
    assert worker.validate_checkpoint(plan, final=True) == 3
    assert "at step 1, epoch 0, samples_consumed 2" in (job_dir / "train.log").read_text()
