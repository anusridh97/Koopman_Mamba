"""Boot recovery for a dedicated, standalone Nebius VM. See docs/spot.md.

This file can be installed from a separate checkout. Import the training
libraries only after switching to the job's original pinned working tree.
"""
from __future__ import annotations

import argparse
import dataclasses
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

HOME = Path.home() / ".local/state/koopman-spot"
UNIT = Path("/etc/systemd/system/koopman-spot.service")
BOOT = Path("/proc/sys/kernel/random/boot_id")
ENV = ("PATH", "LD_LIBRARY_PATH", "CUDA_HOME", "CUDA_VISIBLE_DEVICES", "CC", "CXX",
       "CUDA_PATH", "TORCH_CUDA_ARCH_LIST", "CUBLAS_WORKSPACE_CONFIG", "MAX_JOBS",
       "OMP_NUM_THREADS", "HF_HOME",
       "HF_HUB_OFFLINE", "HF_HUB_CACHE", "NCCL_SOCKET_IFNAME", "NCCL_IB_DISABLE")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def output(*cmd, timeout=30, env=None):
    return subprocess.check_output(cmd, text=True, timeout=timeout, env=env).strip()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(data, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def status(cfg, state):
    if (HOME / "disabled").exists():
        state = "paused"
    print(f"[spot] {state}", flush=True)
    write(HOME / "status.json", {"instance": cfg["instance"], "session": cfg["session"],
                                "state": state, "boot_id": BOOT.read_text().strip()})


def instance_id():
    req = urllib.request.Request("http://metadata.nebius.internal/v1/instance-data/id",
                                 headers={"Metadata": "true"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=5) as response:
        value = response.read().decode().strip()
    require(re.fullmatch(r"computeinstance-[a-zA-Z0-9-]+", value), "Invalid VM ID")
    return value


def wait_for_boot(probe, *, attempts=24):
    """Retry only transient boot dependencies. Never retry a failed trainer."""
    for attempt in range(attempts):
        try:
            return probe()
        except (OSError, subprocess.SubprocessError):
            if attempt + 1 == attempts:
                raise
            time.sleep(5)


def enter(job):
    repo = Path((job / "checkout").read_text().strip())
    require(repo.is_absolute(), "Expected absolute JOB/checkout")
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    os.environ["PYTHONPATH"] = str(repo)


def plan(job, legacy_steps):
    """Reconstruct the pinned local command without rewriting spec.yaml."""
    import yaml
    from experimentation.run.data_verify import verify_data
    from experimentation.run.launchers import LocalLauncher
    from experimentation.run.resolve import load_materialized_spec, resolve_run_spec
    from experimentation.run.spec import run_dir_path, run_id
    from koopman_lm.config import config_hash

    commit = (job / "commit").read_text().strip()
    require(output("git", "rev-parse", "HEAD") == commit, "Wrong training commit")
    require(not output("git", "status", "--porcelain"), "Dirty training checkout")
    spec = resolve_run_spec(job / "run.yaml")
    rt = spec.runtime
    require(rt.nodes == 1 and (rt.gpus == 1 or rt.ddp), "Need one local GPU VM")
    run = Path((job / "run-dir").read_text().strip())
    require(run.is_absolute() and run == run_dir_path(job / "train", spec)
            and run.resolve().is_relative_to(job / "train"), "Wrong JOB/run-dir")
    require(not (run / ".running").exists(), "Another launcher claimed the run")
    source = run / "spec.yaml"
    raw = yaml.safe_load(source.read_text())
    require(raw["code_id"] == commit and not raw.get("dirty")
            and raw["run_id"] == run_id(spec) and load_materialized_spec(source) == spec,
            "Changed training spec, runtime or source")
    require(read(run / "model_config.json") == json.loads(json.dumps(dataclasses.asdict(spec.model))),
            "Changed model_config.json")
    verify_data(spec.data)
    shard = Path(spec.data.shard_dir).resolve()
    meta = shard / "meta.json"
    width = {"uint16": 2, "uint32": 4}[read(meta).get("dtype", "uint16")]
    weights = shard / "weights.bin"
    require((shard / "train.bin").stat().st_size == spec.data.n_tokens * width
            and (not weights.exists() or weights.stat().st_size == spec.data.n_tokens),
            "Wrong training shard size")
    cmd = LocalLauncher().build_command(spec, run, resume=True)
    require("--resume" in cmd and "--resume_if_available" not in cmd, "Unsafe resume command")
    native = "KOOPMAN_SPOT_SAVE_SECONDS" in Path("experimentation/training/train.py").read_text()
    if not native:
        # Keep the exact training code on jobs predating the timer. Only the
        # existing launcher's save frequency changes, in optimizer updates.
        i = cmd.index("--save_steps") + 1
        cmd[i] = str(min(int(cmd[i]), legacy_steps))
    return dict(run=str(run), repo=str(Path.cwd()), shard=str(shard), commit=commit,
                cfg_hash=config_hash(spec.model), max_steps=spec.optim.max_steps,
                gpus=rt.gpus, native=native, cmd=cmd, weighted=weights.exists(),
                build_chol=bool(getattr(spec.model, "ska_chol_block_size", 0)),
                digests=[hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in (source, job / "run.yaml", meta)])


def validate_checkpoint(p, *, final=False):
    """Only for trusted JOBs. mmap avoids reading optimizer and model tensors twice."""
    import torch

    run = Path(p["run"])
    if final:
        step = p["max_steps"]
        directory = run / "final"
    else:
        require(not (run / "final").exists(), "Already finished or partial final/")
        state = torch.load(run / "resume.pt", map_location="cpu", weights_only=False, mmap=True)
        step = state["step"]
        require(0 < step <= p["max_steps"] and
                {"optimizer", "scheduler", "rng", "epoch", "samples_consumed"} <= state.keys(),
                "Incomplete resume state or step out of range")
        directory = run / f"step_{step}"
    meta = torch.load(directory / "meta.pt", map_location="cpu", weights_only=False)
    require(meta["step"] == step and meta["code_id"] == p["commit"] and not meta.get("dirty")
            and meta["cfg_hash"] == p["cfg_hash"], f"Wrong checkpoint at {directory}")
    model = torch.load(directory / "model.pt", map_location="cpu", weights_only=True, mmap=True)
    require(isinstance(model, dict) and model, "Missing model state")
    return step


def idle():
    return not output("nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits")


def serve(cfg):
    """Monitor an existing run on the installation boot. Resume on later boots."""
    from experimentation.run.write_policy import append_attempt, make_attempt_record
    import torch

    job = Path(cfg["job"])
    p = plan(job, cfg["legacy_steps"])
    require(p == cfg["plan"], "Training inputs or environment changed since enrollment")
    run = Path(p["run"])
    with (job / ".spot.lock").open("a") as lock, tempfile.TemporaryDirectory() as temp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stop = Path(temp) / "checkpoint"
        signal.signal(signal.SIGTERM, lambda *_: stop.touch())
        status(cfg, "armed")
        if BOOT.read_text().strip() == cfg["observe_boot"]:
            # This boot's training process is outside our cgroup. Do not
            # start a duplicate or signal it, even if the service is restarted.
            idle_checks = 0
            while not (run / "final/meta.pt").exists():
                if (HOME / "disabled").exists():
                    return "paused"
                if stop.exists():
                    return "interrupted"
                time.sleep(10)
                idle_checks = idle_checks + 1 if idle() else 0
                require(idle_checks < 12, "Observed trainer went idle without finishing")
        elif not (run / "final").exists():
            step = validate_checkpoint(p)
            require(step >= cfg["min_step"], "Checkpoint rolled back")
            free = wait_for_boot(idle)
            require(free and torch.cuda.device_count() == p["gpus"],
                    "Wrong GPU count or another GPU process is active")
            if stop.exists():
                return "interrupted"
            cfg["min_step"] = step
            write(HOME / "config.json", cfg)
            env = dict(os.environ, PYTHONUNBUFFERED="1")
            # Recreate node-local caches, avoiding stale JIT locks after a hard kill.
            for key, name in (("TRITON_CACHE_DIR", "triton"), ("TORCH_EXTENSIONS_DIR", "torch")):
                path = Path(temp) / name
                path.mkdir()
                env[key] = str(path)
            if p["build_chol"]:
                output(sys.executable, "-c", "from koopman_lm.kernels.chol_block import _extension; _extension()",
                       timeout=600, env=env)
            if stop.exists():
                return "interrupted"
            require(idle(), "GPU taken while preparing to resume")
            if p["native"]:
                env.update(KOOPMAN_SPOT_SAVE_SECONDS=str(cfg["save_seconds"]),
                           KOOPMAN_SPOT_STOP_FILE=str(stop))
            append_attempt(run, make_attempt_record(
                host=socket.gethostname(), job_id=cfg["instance"], git_commit=p["commit"],
                extra={"spot_session": cfg["session"], "resume_step": step,
                       "save_seconds": cfg["save_seconds"] if p["native"] else None,
                       "save_steps": int(p["cmd"][p["cmd"].index("--save_steps") + 1])}))
            status(cfg, "running")
            with (job / "train.log").open("a") as log:
                rc = subprocess.run(p["cmd"], env=env, stdout=log, stderr=subprocess.STDOUT,
                                    pass_fds=(lock.fileno(),)).returncode
            if stop.exists():
                return "interrupted"
            require(rc == 0, f"Trainer exited {rc}. Inspect {job}/train.log")
            if not (run / "final").exists():
                require(validate_checkpoint(p) > step, "Exited without a new checkpoint")
                return "interrupted"  # SIGUSR1 exits zero too.
        # The original process may still be tearing down DDP. Never publish
        # permission to stop the machine while another GPU job is present.
        for _ in range(60):
            if stop.exists():
                return "interrupted"
            if idle():
                validate_checkpoint(p, final=True)
                return "complete"
            time.sleep(5)
        raise RuntimeError("Final exists but GPUs are still in use")


def service():
    cfg = read(HOME / "config.json")
    last = read(HOME / "status.json")
    require(last["session"] == cfg["session"], "Changed session")
    if last["state"] in ("failed", "paused") or (HOME / "disabled").exists():
        return
    require(last["state"] in ("armed", "running", "interrupted", "complete"), "Bad status")
    try:
        os.environ.update(cfg["env"])
        enter(Path(cfg["job"]))
        require(wait_for_boot(instance_id) == cfg["instance"], "Different Nebius instance")
        if last["state"] == "complete":
            # Never launch again, even if files disappeared after completion.
            validate_checkpoint(cfg["plan"], final=True)
            return status(cfg, "complete")
        state = serve(cfg)
    except Exception:
        status(cfg, "failed")
        raise
    status(cfg, state)


def unit_text(cfg):
    p = cfg["plan"]
    paths = [str(HOME), cfg["job"], p["repo"], p["shard"], sys.executable]
    user = pwd.getpwuid(os.getuid()).pw_name
    require(all(re.fullmatch(r"[/a-zA-Z0-9_.+@-]+", v) for v in [user, *paths]),
            "Use standard Linux paths without whitespace or systemd substitutions")
    return f"""[Unit]
Description=Koopman training recovery
Wants=network-online.target
After=network-online.target
RequiresMountsFor={' '.join(paths)}

[Service]
Type=exec
User={user}
ExecStart={sys.executable} -u {HOME}/worker.py serve
KillMode=mixed
TimeoutStopSec=55
UMask=0077
NoNewPrivileges=true

[Install]
WantedBy=multi-user.target
"""


def watch_command(cfg):
    key_type, key, *_ = Path("/etc/ssh/ssh_host_ed25519_key.pub").read_text().split()
    require(key_type == "ssh-ed25519", "Expected ed25519 SSH host key")
    return shlex.join(["python3", "scripts/spot_watch.py", cfg["instance"],
                       "--session", cfg["session"], "--ssh-user", pwd.getpwuid(os.getuid()).pw_name,
                       "--host-key", key])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("check", "install"):
        sub = actions.add_parser(name)
        sub.add_argument("job", type=Path)
        sub.add_argument("--save-seconds", type=int, default=900)
        sub.add_argument("--legacy-steps", type=int, default=200)
        if name == "install":
            sub.add_argument("--resume-now", action="store_true",
                             help="Only for an interrupted job on an idle VM")
    for name in ("serve", "watch-command", "disable"):
        actions.add_parser(name)
    args = parser.parse_args()
    if args.action == "serve":
        return service()
    if args.action == "watch-command":
        require(output("systemctl", "is-enabled", UNIT.name) == "enabled", "Service not enabled")
        print(watch_command(read(HOME / "config.json")))
        return
    if args.action == "disable":
        cfg = read(HOME / "config.json")
        # An existing legacy trainer cannot handle the worker's shutdown
        # notice. Disarm future boots without stopping any in-flight trainer.
        (HOME / "disabled").touch()
        subprocess.run(["sudo", "systemctl", "disable", UNIT.name], check=True)
        status(cfg, "paused")
        return
    require(args.save_seconds > 0 and args.legacy_steps > 0, "Use positive intervals")
    job = args.job.resolve(strict=True)
    enter(job)
    p = plan(job, args.legacy_steps)
    step = validate_checkpoint(p)
    steps = p["cmd"][p["cmd"].index("--save_steps") + 1]
    cadence = f"{args.save_seconds}s" if p["native"] else f"{steps} steps (legacy)"
    print(f"Verified {p['gpus']} GPUs in spec, step {step}/{p['max_steps']}, recovery saves every {cadence}")
    print(shlex.join(p["cmd"]))
    if args.action == "check":
        return
    require(os.getuid() != 0, "Install as the training account, without sudo")
    if args.resume_now:
        require(idle(), "GPU in use")
    else:
        require(not idle(), "No active trainer detected. For an interrupted job use --resume-now")
    if UNIT.exists():
        require(output("systemctl", "show", "-p", "UnitFileState", "--value", UNIT.name)
                == "disabled" and output("systemctl", "show", "-p", "ActiveState",
                "--value", UNIT.name) in ("inactive", "failed"),
                "Disable the existing service and wait for it to exit before reinstalling")
    cfg = dict(instance=instance_id(), session=secrets.token_hex(16), job=str(job), plan=p,
               min_step=step, save_seconds=args.save_seconds, legacy_steps=args.legacy_steps,
               observe_boot=None if args.resume_now else BOOT.read_text().strip(),
               env={k: os.environ[k] for k in ENV if k in os.environ})
    cmd = watch_command(cfg)
    unit = unit_text(cfg)
    HOME.mkdir(parents=True, exist_ok=True, mode=0o700)
    shutil.copyfile(Path(__file__).resolve(), HOME / "worker.py")
    (HOME / "disabled").unlink(missing_ok=True)
    write(HOME / "config.json", cfg)
    status(cfg, "armed")
    subprocess.run(["sudo", "tee", str(UNIT)], input=unit, text=True,
                   stdout=subprocess.DEVNULL, check=True)
    subprocess.run(["sudo", "systemctl", "daemon-reload"], check=True)
    subprocess.run(["sudo", "systemctl", "enable", "--now", UNIT.name], check=True)
    print("Read-only check from the controller host:\n" + cmd)


if __name__ == "__main__":
    main()
