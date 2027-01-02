# Recover a matched run on a standalone Nebius spot VM

**Budget hold (2027-01-02):** do not arm recovery or restart GPU VMs until explicitly authorized. Cancel any already-running external controller. For results-only recovery, see [CPU-only publication](results-publication.md).

Use this for one dedicated Linux GPU VM and one existing, trusted `JOB` from
[the matched training procedure](../AGENTS.md#5-prepare-the-measured-winner-for-one-node).
The trainer and recovery service share the original checkout. The controller
needs no training data or PyTorch.

[Nebius preemption](https://docs.nebius.com/compute/virtual-machines/preemptible)
stops the VM. A service inside a stopped VM cannot power it on. Run the
watcher on a separate always-on CPU host. A Mac also works while awake and
connected. With only the worker installed, starting the VM in the console
still resumes training automatically.

## 1. On the GPU VM

Keep the boot disk, service account's home directory, Python environment,
checkout, shard and `JOB` on persistent storage. Set up any mounts in fstab
or systemd. Local scratch can disappear. Confirm enough space for the existing
resume file, its temporary replacement, retained step directories and final
weights. A write may exceed Nebius's 60-second notice.

Use a separate checkout containing these scripts. Leave the active checkout
at the commit recorded in `$JOB/commit`. Activate the original training
environment as the original non-root Linux user with sudo access. Run after
at least one completed checkpoint. The installer repeats the read-only checks.

```bash
python scripts/spot_worker.py check "${JOB:?absolute matched job directory}"
python scripts/spot_worker.py install "$JOB"
```

The default install observes the current run without signaling or relaunching
it. On later boots, systemd starts the worker without an SSH login. For a run
that is **already interrupted**, use `install "$JOB" --resume-now` on the idle
VM instead. Never run a second launcher alongside it. This tool cannot create a
new training run or fall back to step zero.

The installer prints a command beginning with `python3 scripts/spot_watch.py`.
It includes the instance ID, enrollment ID, user and public SSH host key.
Recover it with `python scripts/spot_worker.py watch-command`. No private keys
or Nebius credentials are copied. The service preserves the active Python
executable, PATH and selected CUDA, compiler, Hugging Face cache and NCCL
settings. Cache the tokenizer locally and check the environment after a reboot.
The service runs as the training user with a private kernel cache. For blocked
Cholesky it builds the extension once before launching the local ranks.

## 2. On one other host

Use Python 3.10+, OpenSSH and the [Nebius CLI](https://docs.nebius.com/cli/install)
with a non-interactive profile. Limit its service account to
[`compute.instance-power-operator`](https://docs.nebius.com/iam/authorization/roles#compute)
on this VM. Use a trusted host with SSH access to the training account.
Only `scripts/spot_watch.py` from this branch is needed on that machine.

1. Run the printed command while the GPU VM is running. It checks connectivity
   once without changing power. Expect `RUNNING / armed` or `RUNNING / running`.
   Add `--private-ip` when using the VM's private network and
   `--identity-file ~/.ssh/your_key` if necessary. The watcher pins the host
   key across IP changes and ignores local SSH configuration.
2. Run the same command with **`--apply --hours 24`** appended for a 24-hour
   recovery window. Add **`--stop-on-complete`** to stop the VM through Nebius
   after verifying the final checkpoint and checking twice for idle GPUs.
   Choose the hours to fit the approved allocation (maximum 720 per invocation).
   This uses the VM's existing spot pricing policy. Starts may incur charges.
   The watcher never creates, resizes, deletes or changes the price policy of a VM.
3. Keep the watcher running, for example inside `tmux` on the controller.
   The time limit ends monitoring only. A running GPU VM can keep accruing
   charges after the watcher exits, loses access or reaches its retry limit.

**Before an intentional shutdown**, cancel the watcher with Ctrl-C. A manual
stop can look like a preemption. To also disable future boot recovery, run
`python scripts/spot_worker.py disable` on the GPU VM. This leaves any active
trainer running. Use Nebius to stop the VM. [Guest shutdown can trigger a reboot
and continued billing](https://docs.nebius.com/compute/virtual-machines/stop-start).

## What happens on interruption

- The watcher polls every 45 seconds. It requires an authenticated worker on the
  current boot before arming. Two consecutive stable `STOPPED` readings allow a
  start request for that same spot VM. A lost SSH connection alone never triggers
  a power change. Capacity retries back off to 10 minutes, up to 16 start
  requests per outage. After 16 consecutive connection errors it exits.
  If the watcher itself stops while the GPU VM is off, start the VM manually
  and re-arm after checking the worker.
- A new boot verifies source, materialized spec, runtime, shard metadata and
  sizes, GPU count, checkpoint metadata and weights. The service uses a job
  lock and the original local launcher with strict `--resume`. It loads the
  step paired with `resume.pt`, including optimizer, schedule, samples and RNG.
  It never picks a directory by newest filename. The original data must remain
  immutable. These checks do not hash the full shard or model tensors.
- With this branch's trainer, a managed restart adds a 900-second save timer.
  Change it with `--save-seconds` at installation. The timer begins again after
  each save. Standard step saves remain. The service requests a checkpoint on
  SIGTERM and allows up to 55 seconds for shutdown. Ranks agree at optimizer
  boundaries and rank zero writes the checkpoint. A hard kill can still lose
  work since the last successful save. To use timed saves from the beginning
  of a separately approved new run, set `KOOPMAN_SPOT_SAVE_SECONDS=900` on
  its initial launch, then enroll after its first checkpoint.
- A trainer already running keeps its current cadence until restart. For jobs
  pinned to older code, the service caps the existing `--save_steps` at 200
  on resume (adjust with `--legacy-steps`). Older code lacks the new shutdown
  hook and timer. At 125k aggregate tokens/s and 524,288 tokens/update, 200
  steps take about 14 minutes, excluding I/O. Measure actual save latency
  before tuning this tradeoff.
- Completion requires readable final weights, matching final metadata at
  `max_steps` and idle GPUs. Zero exit alone is insufficient. A partial legacy
  final, wrong commit, failed trainer or missing checkpoint needs investigation.
  The watcher exits on worker failure and leaves the VM on for inspection.
  Only use automatic shutdown on a dedicated VM. GPU idleness cannot rule out
  a CPU workload or another process starting between the check and stop.

## Check recovery

```bash
systemctl status koopman-spot.service
journalctl -u koopman-spot.service -b --no-pager -n 50
cat ~/.local/state/koopman-spot/status.json
tail -n 3 "$(cat "$JOB/run-dir")/attempts.jsonl"
tail -n 30 "$JOB/train.log"
```

Confirm the resumed step and sample count, then check that the loss is finite
and steps advance. For a rehearsal use a separate, approved short job with a
completed checkpoint. Validate a real stop/start and final shutdown there
before relying on unattended recovery. To retry after a diagnosed failure,
cancel the watcher, disable the service, verify there are no writers, correct
the cause, reinstall with `--resume-now` and use the newly printed command.
The old session cannot control the new one.

CPU regression tests run with
`OMP_NUM_THREADS=1 python -m pytest -q code-tests/test_spot_*.py`.
