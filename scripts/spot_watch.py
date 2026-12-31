#!/usr/bin/env python3
"""Watch one existing Nebius spot VM from a separate, always-on Mac or Linux host.

By default, check once without changing power. While armed, a manual stop
also looks like a preemption. End this process before intentionally stopping
the VM. The deadline ends monitoring, never an in-progress training job.
"""
import argparse
import base64
from datetime import datetime, timezone
import fcntl
import ipaddress
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

POLL = 45
MAX_ATTEMPTS = 16
ACTIVE = ("armed", "running", "interrupted")
ED25519 = b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20"
BOOT = "cat /proc/sys/kernel/random/boot_id"
STATUS = (BOOT + " && (if systemctl is-active --quiet koopman-spot.service; "
          "then echo active; else echo inactive; fi) && cat .local/state/koopman-spot/status.json")
GPU_PIDS = BOOT + " && nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits"


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance")
    parser.add_argument("--session", required=True)
    parser.add_argument("--ssh-user", required=True)
    parser.add_argument("--host-key", required=True, help="base64 field of ssh_host_ed25519_key.pub")
    parser.add_argument("--private-ip", action="store_true")
    parser.add_argument("--identity-file", type=Path)
    parser.add_argument("--apply", action="store_true", help="monitor and restart after a verified active session")
    parser.add_argument("--hours", type=float, help="required with --apply, maximum 720")
    parser.add_argument("--stop-on-complete", action="store_true", help="also stop on verified completion")
    a = parser.parse_args(argv)
    if not re.fullmatch(r"computeinstance-[a-zA-Z0-9-]+", a.instance):
        parser.error("expected a Nebius computeinstance-... ID")
    if not re.fullmatch(r"[a-f0-9]{32}", a.session):
        parser.error("session must be 32 lowercase hex characters")
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.-]*", a.ssh_user):
        parser.error("invalid SSH user")
    if a.apply and (a.hours is None or not 0 < a.hours <= 720):
        parser.error("--apply requires 0 < --hours <= 720")
    if not a.apply and (a.stop_on_complete or a.hours is not None):
        parser.error("--hours and --stop-on-complete require --apply")
    try:
        blob = base64.b64decode(a.host_key, validate=True)
    except ValueError:
        parser.error("invalid base64 host key")
    if len(blob) == 32:
        blob = ED25519 + blob
    if not blob.startswith(ED25519) or len(blob) != len(ED25519) + 32:
        parser.error("expected an Ed25519 SSH host public key")
    a.host_key = base64.b64encode(blob).decode()
    return a


def run(args):
    try:
        return subprocess.run(args, check=True, timeout=30, stdin=subprocess.DEVNULL,
                              capture_output=True, text=True).stdout
    except subprocess.TimeoutExpired:
        raise ConnectionError(f"{args[0]} timed out") from None
    except subprocess.CalledProcessError as e:
        # Never dump response bodies, CLI arguments or credential diagnostics.
        hint = "check IP, host key and SSH login" if args[0] == "ssh" else "check CLI access and capacity"
        raise ConnectionError(f"{args[0]} exited {e.returncode}, {hint}") from None


def nebius(a, op):
    return run(["nebius", "compute", "instance", op, "--id", a.instance, "--format", "json",
                "--no-browser", "--no-check-update", "--no-progress", "--retries", "1"]
               + ([] if op == "get" else ["--async"]))


def describe(a):
    vm = json.loads(nebius(a, "get"))
    if vm["metadata"]["id"] != a.instance or vm["spec"]["preemptible"]["on_preemption"] != "STOP":
        raise ValueError("refusing a different VM or non-STOP spot policy")
    status = vm["status"]
    state = status["state"]
    if state not in ("RUNNING", "STARTING", "STOPPING", "STOPPED"):
        raise ValueError(f"cannot manage VM state {state!r}")
    if status.get("reconciling", False) is not False:
        return "RECONCILING", None
    if state != "RUNNING":
        return state, None
    field = "ip_address" if a.private_ip else "public_ip_address"
    for nic in status.get("network_interfaces", []):
        addr = nic.get(field, {}).get("address")
        if addr:
            return state, str(ipaddress.ip_interface(addr).ip)
    return state, None


def ssh(a, address, hosts, command):
    if not address:
        raise ConnectionError("VM has no requested IP address yet")
    cmd = ["ssh", "-F", "/dev/null", "-oBatchMode=yes", "-oConnectTimeout=10",
           "-oStrictHostKeyChecking=yes", "-oHostKeyAlgorithms=ssh-ed25519",
           "-oGlobalKnownHostsFile=/dev/null", f"-oUserKnownHostsFile={hosts}",
           f"-oHostKeyAlias={a.instance}"]
    if a.identity_file:
        cmd.extend(["-oIdentitiesOnly=yes", "-i", str(a.identity_file.expanduser())])
    return run(cmd + ["-l", a.ssh_user, address, command])


def worker(a, address, hosts):
    boot, service, payload = ssh(a, address, hosts, STATUS).split("\n", 2)
    data = json.loads(payload)
    if data["instance"] != a.instance or data["session"] != a.session:
        raise ValueError("worker VM or session mismatch")
    state = data["state"]
    if state not in ACTIVE + ("complete", "failed", "paused"):
        raise ValueError("unknown worker state")
    return state, boot, data["boot_id"], service


def watch(a, hosts):
    deadline = time.time() + 3600 * (a.hours or 0)
    armed = completed = stopped = False
    attempts = errors = 0
    retry_at = 0
    previous, last_log = None, 0

    def report(message):
        nonlocal previous, last_log
        if message != previous or time.time() - last_log >= 900:
            previous, last_log = message, time.time()
            print(f"{datetime.now(timezone.utc):%FT%TZ} {a.instance} {message}", flush=True)

    while not a.apply or time.time() < deadline:
        try:
            vm, address = describe(a)
            action = None
            if vm == "RUNNING":
                if attempts and not completed:
                    # A new boot must establish its own authorization.
                    armed = False
                state, boot, saved_boot, service = worker(a, address, hosts)
                if state not in ("paused", "failed") and (not boot or saved_boot != boot):
                    armed = False
                    raise ConnectionError("waiting for status from this boot")
                if state in ACTIVE and service != "active":
                    raise ConnectionError("waiting for an active recovery service")
                report(f"{vm} / {state}")
                if state == "failed":
                    raise ValueError("worker failed, inspect the VM")
                if state == "paused" or not a.apply:
                    return
                if state == "complete":
                    if not a.stop_on_complete:
                        return
                    if not completed:
                        attempts = retry_at = 0
                    completed, armed = True, False
                    action = "stop"
                elif completed:
                    raise ValueError("worker changed after completion, check the VM")
                else:
                    armed = True
                    attempts = retry_at = 0
            else:
                report(vm)
                if not a.apply:
                    return
                if vm == "STOPPED":
                    if completed:
                        return
                    if not armed:
                        raise ValueError("no verified active session, check the VM manually")
                    if stopped:  # two consecutive stable reads
                        action = "start"
            stopped = vm == "STOPPED"
            if action and retry_at <= time.time() < deadline:
                if attempts >= MAX_ATTEMPTS:
                    raise ValueError(f"{action} retry limit reached, inspect the VM")
                if action == "stop" and ssh(a, address, hosts, GPU_PIDS).strip() != boot:
                    raise ValueError("VM rebooted or GPU processes still present, refusing to stop")
                if time.time() >= deadline:
                    break
                attempts += 1
                retry_at = time.time() + min(POLL * 2 ** (attempts - 1), 600)
                report(f"{action} attempt {attempts}")
                nebius(a, action)
            errors = 0
        except ConnectionError as e:
            stopped = False
            errors += 1
            if not a.apply or errors >= MAX_ATTEMPTS:
                raise
            print(f"{e}, rechecking before any action", file=sys.stderr, flush=True)
        time.sleep(max(0, min(POLL, deadline - time.time())))
    print("Monitoring expired. Check VM and training status.")


def main(argv=None):
    a = arguments(argv)
    try:
        with tempfile.TemporaryDirectory(dir="/tmp") as temp:
            hosts = Path(temp) / "known_hosts"
            hosts.write_text(f"{a.instance} ssh-ed25519 {a.host_key}\n")
            if not a.apply:
                return watch(a, hosts)
            root = Path.home() / ".local/state/koopman-spot"
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            with (root / f"{a.instance}.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise ValueError("another local watcher already manages this VM") from None
                watch(a, hosts)
    except KeyboardInterrupt:
        raise SystemExit("Watcher cancelled. Check VM and training status.") from None
    except (KeyError, TypeError, AttributeError) as e:
        raise SystemExit(f"Unexpected VM or worker status ({e}). Check the ID and spot policy.") from None
    except (OSError, ValueError) as e:
        raise SystemExit(str(e)) from None


if __name__ == "__main__":
    main()
