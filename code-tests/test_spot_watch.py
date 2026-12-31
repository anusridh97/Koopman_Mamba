"""Simulated cloud, SSH and clock only. Never access a VM or user credentials."""
import base64
import fcntl
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from scripts import spot_watch as w

pytestmark = pytest.mark.correctness

VM = "computeinstance-e00test"
SESSION = "1a" * 16
BOOT = "d6a9792b-868a-4de5-90b7-bff05f3572ee"
KEY = base64.b64encode(w.ED25519 + bytes(range(32))).decode()
CHECK = [VM, "--session", SESSION, "--ssh-user", "ubuntu", "--host-key", KEY]
APPLY = CHECK + ["--apply", "--hours", "1"]
STOP = APPLY + ["--stop-on-complete"]


def machine(state="RUNNING", ip="192.0.2.1", reconciling=False):
    return {"metadata": {"id": VM}, "spec": {"preemptible": {"on_preemption": "STOP"}},
            "status": {"state": state, "reconciling": reconciling, "network_interfaces": [
                {"public_ip_address": {"address": ip + "/32"}, "ip_address": {"address": "10.1.2.3/24"}}
            ]}}


def worker(state):
    return {"instance": VM, "session": SESSION, "state": state, "boot_id": BOOT}


@pytest.fixture
def sim(tmp_path, monkeypatch):
    s = SimpleNamespace(now=0, vm=[], ssh=[], actions=[], log=[], failure=None,
                        pids="", service=[], idle_boot=BOOT)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(w, "time", SimpleNamespace(time=lambda: s.now,
                                                 sleep=lambda dt: setattr(s, "now", s.now + dt)))

    def run(cmd, **kwargs):
        s.log.append(cmd)
        assert kwargs["timeout"] <= 30 and kwargs["check"]
        if cmd[0] == "ssh":
            assert "-oStrictHostKeyChecking=yes" in cmd and "-oBatchMode=yes" in cmd
            assert f"-oHostKeyAlias={VM}" in cmd and "-oGlobalKnownHostsFile=/dev/null" in cmd
            hosts = next(Path(x.split("=", 1)[1]) for x in cmd if x.startswith("-oUserKnownHostsFile="))
            assert hosts.read_text() == f"{VM} ssh-ed25519 {KEY}\n"
            assert cmd[-1].startswith("cat /proc/sys/kernel/random/boot_id && ")
            if cmd[-1].endswith("nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits"):
                if isinstance(s.pids, Exception):
                    raise s.pids
                return SimpleNamespace(stdout=f"{s.idle_boot}\n{s.pids}")
            assert "systemctl is-active --quiet koopman-spot.service" in cmd[-1]
            assert cmd[-1].endswith("cat .local/state/koopman-spot/status.json")
            result = s.ssh.pop(0)
        else:
            assert cmd[:3] == ["nebius", "compute", "instance"] and cmd[4:6] == ["--id", VM]
            if cmd[3] == "get":
                result = s.vm.pop(0)
            else:
                assert cmd[3] in ("start", "stop") and "--async" in cmd
                s.actions.append((cmd[3], s.now))
                result = s.failure or {}
        if isinstance(result, Exception):
            raise result
        if cmd[0] == "ssh":
            service = s.service.pop(0) if s.service else (
                "active" if result.get("state") in w.ACTIVE else "inactive")
            return SimpleNamespace(stdout=f"{BOOT}\n{service}\n{json.dumps(result)}")
        return SimpleNamespace(stdout=json.dumps(result))
    monkeypatch.setattr(w.subprocess, "run", run)
    return s


@pytest.mark.parametrize("args", [CHECK + ["--apply"], CHECK + ["--stop-on-complete"],
                                  *[APPLY + ["--hours", str(n)] for n in (0, -1, 721, "nan", "inf")],
                                  APPLY + ["--host-key", KEY + "\nextra"],
                                  APPLY + ["--session", "abcd"], APPLY + ["--ssh-user", "-x"]])
def test_invalid_invocation_never_contacts_cloud(sim, args):
    with pytest.raises(SystemExit):
        w.main(args)
    assert sim.log == []


@pytest.mark.parametrize("state", ["complete", "running"])
def test_default_only_checks_once(sim, state):
    sim.vm = [machine()]
    sim.ssh = [worker(state)]
    w.main(CHECK + ["--identity-file", "key", "--private-ip"])
    assert len(sim.log) == 2 and sim.log[1][-2] == "10.1.2.3" and "-i" in sim.log[1]
    assert not sim.actions


def test_preemption_refreshes_ip_and_completion_latches(sim):
    off = machine("STOPPED")
    sim.vm = [machine(), machine("STOPPING"), off, machine("STOPPED", reconciling=True),
              off, off, machine("STARTING"), machine(ip="192.0.2.2"), machine(), machine("STOPPING"), off]
    sim.ssh = [worker("running"), worker("interrupted"), worker("complete")]
    w.main(STOP)
    assert sim.actions == [("start", 225), ("stop", 360)]
    assert [cmd[-2] for cmd in sim.log if cmd[0] == "ssh"] == [
        "192.0.2.1", "192.0.2.2", "192.0.2.1", "192.0.2.1"]
    assert sim.log[-4][-1] == w.GPU_PIDS


def test_late_gpu_process_vetoes_stop(sim):
    sim.vm, sim.ssh = [machine()], [worker("complete")]
    sim.pids = "13245\n"
    with pytest.raises(SystemExit, match="GPU processes still present"):
        w.main(STOP)
    assert not sim.actions


def test_reboot_during_idle_check_vetoes_stop(sim):
    sim.vm, sim.ssh = [machine()], [worker("complete")]
    sim.idle_boot = "changed"
    with pytest.raises(SystemExit, match="VM rebooted"):
        w.main(STOP)
    assert not sim.actions


@pytest.mark.parametrize("state", ["armed", "running", "interrupted", "complete"])
def test_stale_status_disarms_previous_permission(sim, state):
    sim.vm = [machine(), machine(), machine("STOPPED")]
    sim.ssh = [worker("running"), {**worker(state), "boot_id": "old"}]
    with pytest.raises(SystemExit, match="no verified active session"):
        w.main(STOP)
    assert not sim.actions


def test_completed_status_must_be_republished(sim):
    sim.vm = [machine(), machine(), machine("STOPPED")]
    sim.ssh = [{**worker("complete"), "boot_id": "old"}, worker("complete")]
    w.main(STOP)
    assert sim.actions == [("stop", 45)]


def test_inactive_service_cannot_arm(sim):
    sim.vm = [machine(), machine("STOPPED")]
    sim.ssh, sim.service = [worker("running")], ["inactive"]
    with pytest.raises(SystemExit, match="no verified active session"):
        w.main(STOP)
    assert not sim.actions


def test_transient_ssh_loss_during_shutdown_preserves_authorization(sim):
    sim.vm = [machine(), machine(), machine("STOPPED"), machine("STOPPED"), machine()]
    sim.ssh = [worker("running"), subprocess.TimeoutExpired("ssh", 1), worker("paused")]
    w.main(STOP)
    assert sim.actions == [("start", 135)]


def test_missing_gpu_confirmation_rechecks_status(sim):
    sim.vm, sim.ssh = [machine(), machine()], [worker("complete"), worker("paused")]
    sim.pids = subprocess.CalledProcessError(1, "ssh")
    w.main(STOP)
    assert not sim.actions


def test_throttle_repeated_status_lines(sim, capsys):
    sim.vm = [machine()] * 23
    sim.ssh = [worker("running")] * 22 + [worker("paused")]
    w.main(STOP)
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[-1] for line in lines] == ["running", "running", "paused"]


@pytest.mark.parametrize("vm", [machine("STOPPED"), machine("ERROR"),
                                {**machine(), "metadata": {"id": "other"}},
                                {**machine(), "spec": {}},
                                {**machine(), "spec": {"preemptible": {"on_preemption": "DELETE"}}}])
def test_unverified_vm_is_never_managed(sim, vm):
    sim.vm = [vm]
    with pytest.raises(SystemExit):
        w.main(STOP)
    assert len(sim.log) == 1 and not sim.actions


@pytest.mark.parametrize("payload", [{**worker("complete"), "instance": "other"},
                                     {**worker("complete"), "session": "0" * 32},
                                     worker("failed"), worker("unknown"), {}])
def test_fail_closed_on_bad_worker(sim, payload):
    sim.vm = [machine(), machine()]
    sim.ssh = [worker("running"), payload]
    with pytest.raises(SystemExit):
        w.main(STOP)
    assert not sim.actions


@pytest.mark.parametrize("state", ["complete", "paused"])
def test_no_implicit_stop(sim, state):
    sim.vm, sim.ssh = [machine()], [worker(state)]
    w.main(APPLY)
    assert not sim.actions


def test_new_boot_requires_fresh_authentication(sim):
    off = machine("STOPPED")
    sim.vm = [machine(), off, off, machine(), off]
    sim.ssh = [worker("armed"), subprocess.CalledProcessError(255, "ssh")]
    with pytest.raises(SystemExit, match="no verified active session"):
        w.main(STOP)
    assert sim.actions == [("start", 90)]


def test_ambiguous_stop_cannot_trigger_restart(sim):
    sim.vm = [machine(), machine(), machine("STOPPED")]
    sim.ssh = [worker("complete"), subprocess.TimeoutExpired("ssh", 10)]
    sim.failure = subprocess.TimeoutExpired("nebius", 30)
    w.main(STOP)
    assert sim.actions == [("stop", 0)]


def test_bound_capacity_retries(sim, monkeypatch):
    monkeypatch.setattr(w, "MAX_ATTEMPTS", 4)
    sim.vm = [machine()] + [machine("STOPPED")] * 50
    sim.ssh = [worker("interrupted")]
    sim.failure = subprocess.CalledProcessError(1, "nebius")
    with pytest.raises(SystemExit, match="start retry limit"):
        w.main(APPLY)
    assert sim.actions == [("start", n) for n in (90, 180, 270, 450)]


def test_deadline_blocks_action(sim):
    sim.vm = [machine()] + [machine("STOPPED")] * 2
    sim.ssh = [worker("armed")]
    w.main(APPLY + ["--hours", ".02"])
    assert not sim.actions


def test_lock_per_instance(sim):
    root = Path.home() / ".local/state/koopman-spot"
    root.mkdir(parents=True)
    with (root / f"{VM}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match="another local watcher"):
            w.main(APPLY)
    assert not sim.log
