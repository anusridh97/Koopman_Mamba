# Publish results without starting compute

**Budget hold:** the GPU VMs were intentionally stopped. Do not power on,
allocate, resume, submit, or rerun any GPU job solely to publish reports.
Cancel any previously armed external `spot_watch.py --apply` controller; a
manual stop can look like a preemption to that controller. If a worker was
installed on the GPU boot disk, the worker can resume training on a later
boot. Do not boot that VM for result recovery. Leave recovery disabled until
a new compute budget is explicitly approved.

## Recover and publish existing data on a CPU/storage host

Use a CPU login node or another already available CPU host with read access
to the **existing persistent** experiment output and training JOB directories.
If the only copy is on a stopped VM disk, use the provider's supported
read-only disk/snapshot recovery on a separately approved storage/CPU host,
or wait until the disk is available. Do not create paid resources without
approval. Lost ephemeral scratch cannot be recovered by this script.

Use a separate checkout (not the pinned trainer checkout), Python 3.10+ and
Git with the authenticated user's existing noninteractive write access to
the repository. Configure the Git author/committer identity beforehand.
The publisher never stores credentials; use a credential helper or SSH agent
available to its execution environment. No PyTorch, CUDA, Slurm, Nebius CLI or
GPU allocation is required.

```sh
git clone --single-branch --branch anusridh97/matched-100b-exact-efficiency \
  git@github.com:anusridh97/Koopman_Mamba.git koopman-publisher
cd koopman-publisher
```

Create a private config file outside the checkout, for example
`~/.config/koopman-results.json`. Replace the sample paths and use a **unique
run ID for every attempt**; do not reuse an ID for distinct jobs.

```json
{
  "remote": "git@github.com:anusridh97/Koopman_Mamba.git",
  "runs": {
    "ska30b-step58000-attempt1": {
      "kind": "ska30b",
      "path": "/absolute/persistent/diagnostic-output"
    },
    "matched-1p5b-seed42": {
      "kind": "training",
      "path": "/absolute/persistent/JOB"
    }
  }
}
```

For an older Slurm diagnostic use the exact outer `OUT` (with `job.txt`,
`submission.json`, logs and `results/`). For a direct diagnostic use its
output directory. For training use the JOB directory containing
`train.log` and `commit`. Omit entries for directories that were never created.
Missing directories are reported, not fabricated; other accessible entries
still publish. Do not supply checkpoints, data shards, or the repository
root as a run path.

Run once to backfill existing results, then optionally poll from the CPU host:

```sh
python3 scripts/publish_results.py --config ~/.config/koopman-results.json
python3 scripts/publish_results.py --config ~/.config/koopman-results.json --watch --interval 300
```

The first successful push creates the orphan `results` branch if it does not
exist. Reports appear at `published/<run-id>/status.json` and adjacent files.
For monitoring across host restarts, install a user cron entry with explicit
absolute paths and a noninteractive Git credential environment:

```cron
*/5 * * * * /usr/bin/flock -n /home/USER/.koopman-results.lock /usr/bin/python3 /home/USER/koopman-publisher/scripts/publish_results.py --config /home/USER/.config/koopman-results.json >> /home/USER/koopman-results.log 2>&1
```

Use either cron or the long-lived watch process, not both. Check the first run's
exit status and GitHub branch. Cron retries missed pushes on subsequent polls;
watch mode retries with backoff and preserves the original artifacts. The
publisher never executes newly fetched remote code. Pull future publisher
updates explicitly into the separate CPU checkout, then restart its watcher if
using watch mode. Existing powered-off machines cannot pull automatically.

## What is and is not published

- Diagnostics: numeric per-sequence scores and counts, sanitized manifest,
  completion marker, final summary and generated Markdown report when all
  seven cases and the replay exist. Incomplete JSONL tails are ignored.
  No checkpoint tensors, token data, local paths from the manifest, raw logs,
  environment dumps, or per-head traces are committed.
- Training: latest recognized loss, step, PPL, LR, logged per-rank throughput
  estimate and latest aggregate SKA health metrics from up to 2 MiB of log
  tail. The original logs and checkpoint files are not modified or uploaded.
- Failures: explicit new diagnostic exception markers; recognizable Python,
  scheduler, or CUDA OOM log signals for older Slurm jobs/training. No raw
  exception messages. Missing or stale artifacts cannot establish live job
  status; progress is an observation, not a claim that training is running.
  A hard machine stop or a direct old evaluation without logs may remain
  incomplete indefinitely. Training completion is not certified by this tool.
- Publication is bounded to explicitly configured paths and uses a fresh
  temporary Git checkout and normal non-force pushes. Identical snapshots
  produce no new commit; completed diagnostic IDs are immutable, and older
  steps/counts cannot replace newer observations. For a new attempt use a
  new ID. Report sizes are capped at 8 MiB per input; oversized/torn artifacts
  fail safely and stay on disk.

The publisher is entirely independent of training and does not install or
enable GPU recovery. It cannot fetch files from a powered-off, inaccessible
disk. Existing jobs created from frozen source archives do not need to be
rerun or changed for backfill.
