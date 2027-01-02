"""Read-only result collection and normal Git pushes, independent of GPU jobs."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

BRANCH = "results"
MAX_FILE = 8 * 1024 * 1024
TAIL = 2 * 1024 * 1024
ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}\Z")
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
TRAIN = re.compile(
    rf"^\s*step\s+(\d+)/(\d+)\s*\| loss ({NUMBER})\s*\| ppl ({NUMBER})"
    rf"\s*\| lr ({NUMBER})\s*\| ({NUMBER})K tok/s")
HEALTH = re.compile(
    rf"^\s*\[ska-health\] step (\d+): radius~({NUMBER}) gate~({NUMBER})"
    rf" resid_ratio~({NUMBER}) lmin/ridge~({NUMBER})")
FAILURES = (
    ("out_of_memory", re.compile(r"CUDA out of memory|OutOfMemoryError", re.I)),
    ("scheduler_cancelled", re.compile(r"slurmstepd:.*(?:CANCELLED|TIME LIMIT|PREEMPTED)", re.I)),
    ("python_exception", re.compile(r"^Traceback \(most recent call last\):", re.M)),
)
CASES = {"baseline", "gamma1_37", "gamma1_40", "gamma1_37_40", "off_37", "off_40", "off_37_40"}
EVAL_FILES = ("manifest.json", "summary.json", "report.md", "losses.jsonl", "complete.json")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def dumps(value):
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def read_small(path):
    # No data/weights, symlinks, arbitrary log uploads, or unbounded reads.
    require(not path.is_symlink() and path.is_file(), f"Not a regular file: {path.name}")
    with path.open("rb") as f:
        data = f.read(MAX_FILE + 1)
    require(len(data) <= MAX_FILE, f"File too large: {path.name}")
    return data.decode("utf-8")


def obj(path):
    value = json.loads(read_small(path))
    require(isinstance(value, dict), f"Expected object: {path.name}")
    return value


def safe_manifest(m):
    # Local paths and hardware UUIDs are unnecessary in the tracked copy.
    return {
        "checkpoint": {k: v for k, v in m["checkpoint"].items()
                       if k in ("step", "estimated_tokens", "tokens_per_step", "cfg_hash",
                                "code_id", "dirty", "bytes", "mtime_ns")},
        "data": {k: v for k, v in m["data"].items()
                 if k in ("tokenizer", "first_index", "sequences", "length", "weighted",
                          "batch_sha256")},
        "gpu": {k: v for k, v in m.get("gpu", {}).items() if k in ("device", "torch", "cuda")},
        **{k: v for k, v in m.items()
           if k in ("eval_commit", "seed", "probes", "chunks", "job_id")},
    }


def tail(path):
    if not path.is_file() or path.is_symlink():
        return ""
    with path.open("rb") as f:
        size = f.seek(0, 2)
        f.seek(max(0, size - TAIL))
        data = f.read(TAIL)
    # Ignore incomplete records at either end while a writer is active.
    if size > TAIL:
        data = data.partition(b"\n")[2]
    return data.rpartition(b"\n")[0].decode("utf-8", errors="replace")


def failure(text):
    events = [(match.start(), kind) for kind, pat in FAILURES for match in pat.finditer(text)]
    return max(events)[1] if events else None


def eval_snapshot(root):
    sub = root / "results"
    require(not sub.is_symlink(), "Refusing symlinked results directory")
    out = sub if (root / "submission.json").is_file() or sub.is_dir() else root
    require(out.is_dir() or (root / "job.txt").is_file(), "No evaluation output or job ID")
    files = {}
    state = {"kind": "ska30b", "state": "not_confirmed"}
    manifest = out / "manifest.json"
    if manifest.exists():
        # The manifest is only written before work starts. A torn write is retried.
        m = safe_manifest(obj(manifest))
        files["manifest.json"] = dumps(m)
        state["step"] = m["checkpoint"]["step"]
        state["sequences_per_case"] = m["data"]["sequences"]
    losses = out / "losses.jsonl"
    rows = {}
    if losses.exists():
        raw = read_small(losses)
        clean = []
        for line in raw.splitlines(keepends=True):
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            case = row["case"]
            seq = row["sequence"]
            require(isinstance(case, str) and ID.fullmatch(case) and type(seq) is int
                    and seq >= 0, "Invalid loss record")
            require(all(type(v) in (int, float) and math.isfinite(v)
                        for k, v in row.items() if k != "case"), "Non-numeric loss record")
            rows.setdefault(case, set()).add(seq)
            clean.append(json.dumps(row, allow_nan=False))
        files["losses.jsonl"] = "\n".join(clean) + ("\n" if clean else "")
        state["scored_sequences"] = {k: len(v) for k, v in rows.items()}
        state["state"] = "incomplete"
    if (out / "complete.json").exists():
        for name in EVAL_FILES:
            require((out / name).is_file(), f"Completion marker without {name}")
        require("manifest.json" in files and "losses.jsonl" in files, "Missing provenance or scores")
        summary = obj(out / "summary.json")
        count = state["sequences_per_case"]
        require(type(count) is int and count > 0 and set(summary["cases"]) == CASES
                and all(rows.get(case) == set(range(count)) for case in summary["cases"])
                and rows.get("baseline_replay") == {0}, "Incomplete paired scores")
        files["summary.json"] = dumps(summary)
        files["complete.json"] = dumps(obj(out / "complete.json"))
        files["report.md"] = read_small(out / "report.md")
        state["state"] = "complete"
    elif (out / "failure.json").exists():
        kind = obj(out / "failure.json")["kind"]
        require(kind in ("interrupted", "out_of_memory", "evaluation_exception"), "Unknown failure kind")
        state.update(state="failure_observed", failure=kind)
    elif (root / "job.txt").is_file():
        job = read_small(root / "job.txt").strip().split(";")[0]
        if re.fullmatch(r"\d+(?:_\d+)?", job):
            state["job_id"] = job
            kind = failure(tail(root / f"eval-{job}.log"))
            if kind:
                state.update(state="failure_observed", failure=kind)
    return state, files


def training_snapshot(root):
    log = root / "train.log"
    require(log.is_file() and not log.is_symlink(), "Missing train.log")
    content = tail(log)
    state = {"kind": "training", "state": "not_confirmed"}
    # Only recognized numeric records, never raw logs or environment dumps.
    for line in content.splitlines():
        m = TRAIN.match(line)
        if m:
            step, total, loss, ppl, lr, ktps = m.groups()
            state.update(state="progress_observed", step=int(step), total_steps=int(total),
                         loss=float(loss), ppl=float(ppl), lr=float(lr),
                         per_rank_tokens_per_second_estimate=float(ktps)*1000)
            state.pop("failure", None)
        m = HEALTH.match(line)
        if m:
            step, r, g, rr, lm = m.groups()
            state["ska_health"] = dict(step=int(step), radius=float(r), gate=float(g),
                                       residual_ratio=float(rr), lambda_min_over_ridge=float(lm))
    # A past error followed by further progress is not the current failure.
    matches = list(re.finditer(TRAIN.pattern, content, re.M))
    kind = failure(content[matches[-1].end():] if matches else content)
    if kind:
        state.update(state="failure_observed", failure=kind)
    commit = root / "commit"
    if commit.is_file():
        sha = read_small(commit).strip()
        if re.fullmatch(r"[0-9a-f]{40}", sha):
            state["training_commit"] = sha
    return state, {}


def collect(config):
    snapshots = {}
    for ident, spec in config["runs"].items():
        require(ID.fullmatch(ident) and ident not in (".", ".."), "Unsafe run ID")
        root = Path(spec["path"])
        require(root.is_absolute() and root.is_dir() and not root.is_symlink(),
                f"{ident}: configured directory unavailable")
        kind = spec["kind"]
        require(kind in ("ska30b", "training"), f"{ident}: unknown run kind")
        state, files = (eval_snapshot if kind == "ska30b" else training_snapshot)(root)
        files["status.json"] = dumps(state)
        snapshots[ident] = files
    return snapshots


def git(cwd, *args, check=True):
    return subprocess.run(["git", "-C", str(cwd), *args], check=check,
                          capture_output=True, text=True, timeout=120,
                          env=dict(os.environ, GIT_TERMINAL_PROMPT="0"))


def publish(remote, snapshots):
    if not snapshots:
        return False
    # Every attempt uses a fresh checkout, so divergent pushes can be retried
    # without touching a training checkout, rebasing user changes, or force pushing.
    with tempfile.TemporaryDirectory(prefix="koopman-results-") as tmp:
        base = Path(tmp)
        git(base, "init", "-q")
        git(base, "remote", "add", "origin", remote)
        ref = f"refs/heads/{BRANCH}"
        ls = git(base, "ls-remote", "--exit-code", "--heads", "origin", ref, check=False)
        if ls.returncode == 0:
            git(base, "fetch", "--depth=1", "origin", ref)
            git(base, "checkout", "--detach", "FETCH_HEAD")
        elif ls.returncode == 2:
            git(base, "checkout", "--orphan", BRANCH)
        else:
            raise RuntimeError("Cannot check remote results branch")
        for ident, files in snapshots.items():
            target = base / "published" / ident
            require(not (base / "published").is_symlink() and not target.is_symlink(),
                    "Unsafe remote results path")
            target.mkdir(parents=True, exist_ok=True)
            old_status = target / "status.json"
            if old_status.exists():
                old = obj(old_status)
                new = json.loads(files["status.json"])
                if old["state"] == "complete":
                    # Completed artifacts are immutable; stale observers cannot
                    # replace them. Use a new ID for a new attempt.
                    incoming = {k: v for k, v in files.items()}
                    if new["state"] != "complete":
                        continue
                    require(all((target / k).is_file() and read_small(target / k) == v
                                for k, v in incoming.items()),
                            f"Conflicting completed run ID: {ident}")
                    continue
                if new.get("step", 0) < old.get("step", 0):
                    continue
                if any(new.get("scored_sequences", {}).get(k, 0) < v
                       for k, v in old.get("scored_sequences", {}).items()):
                    continue
            for name, data in files.items():
                path = target / name
                require(not path.is_symlink(), "Unsafe remote artifact path")
                path.write_text(data, encoding="utf-8")
        git(base, "add", "--", "published")
        if git(base, "diff", "--cached", "--quiet", check=False).returncode == 0:
            return False
        git(base, "commit", "-m", "Publish Koopman experiment snapshots")
        git(base, "push", "origin", f"HEAD:{ref}")
        return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--watch", action="store_true", help="keep polling; otherwise run once")
    p.add_argument("--interval", type=int, default=300)
    a = p.parse_args()
    require(a.interval >= 60, "Polling interval must be at least 60 seconds")
    while True:
        try:
            cfg = obj(a.config)
            snapshots = {}
            issues = []
            # Independent collection so one unavailable disk doesn't block another run.
            for key, spec in cfg["runs"].items():
                try:
                    snapshots.update(collect({"runs": {key: spec}}))
                except (OSError, ValueError, KeyError, TypeError) as e:
                    issues.append(key)
                    print(f"Collection {key}: {type(e).__name__}", flush=True)
            if snapshots:
                for attempt in range(4):
                    try:
                        changed = publish(cfg["remote"], snapshots)
                        print("Published" if changed else "No changes", flush=True)
                        break
                    except (subprocess.SubprocessError, RuntimeError):
                        if attempt == 3:
                            raise
                        time.sleep(2 ** attempt * 5)
            if issues and not a.watch:
                return 1
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as e:
            # Never echo Git command credentials or source paths into logs.
            print(f"Publisher failed: {type(e).__name__}; source artifacts retained", flush=True)
            if not a.watch:
                return 1
        if not a.watch:
            return 0
        time.sleep(a.interval)


if __name__ == "__main__":
    raise SystemExit(main())
