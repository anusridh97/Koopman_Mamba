"""Run or audit the single-H200 matched training screen in AGENTS.md."""
import argparse
import csv
from dataclasses import asdict, replace
from itertools import product
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SPEC = "configs/runs/peer/ska-1p5b-matched.yaml"
SHAPES = tuple(product((2, 4, 8), (4, 8, 16)))
PYTHON = [sys.executable, "-u"]
REPORTS = ("cuda_gpu_kern_sum", "cuda_api_sum", "nvtx_gpu_proj_sum")


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def check_reference():
    # Tree hashes work even in a shallow checkout. Reuse only the documented workload.
    expected = {
        "koopman_lm": "0d6116a009a9b3b6ea2869750025bc581f3158ab",
        "experimentation": "139a18c2218ac248be9b86d6ef96a62333284335",
        SPEC: "ed1811e24db4a84cdf65647aa1096df00b94d701",
        "docs/benchmarks/h200-1p5b": "2d052097ef45512bcaac8dd37f32f72dc31b1651",
        "scripts/probe_pdbs.py": "7ad92644a03767f11e18eb9485f6650817767483",
    }
    for name, digest in expected.items():
        actual = subprocess.check_output(["git", "rev-parse", "HEAD:" + name], text=True).strip()
        require(actual == digest, f"{name} changed since the H200 report or harness update. Run a full screen.")


def prepare(out, remaining=False):
    """Remove only the SKA branches from the Mamba-2 control."""
    from scripts.check_chol_bitwise import copy_baseline
    from experimentation.run.resolve import resolve_run_spec

    if not remaining:
        base = out / "reference"
        shutil.copytree(ROOT / "koopman_lm", base / "koopman_lm", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
        copy_baseline(base / "koopman_lm/kernels")
        (base / "scripts").mkdir(exist_ok=True)
        shutil.copyfile(ROOT / "scripts/probe_pdbs.py", base / "scripts/probe_pdbs.py")
    cfg = replace(resolve_run_spec(SPEC).model, ska_layer_indices=())
    require(cfg.mlp_type == "swiglu" and cfg.compute_precision == "bf16", "unexpected backbone")
    (out / "mamba2.json").write_text(json.dumps(asdict(cfg), indent=2))


def parse_probe(log, b, r, s, steps, backbone=False):
    """The single-device probe can return success after OOM."""
    if re.search(rf"^ *{b} +OOM *$", log, re.M) or re.search(
            r"^(?:torch(?:\.cuda)?\.OutOfMemoryError|RuntimeError): CUDA out of memory", log, re.M):
        return {"status": "OOM"}
    params = re.search(r"world=1 precision=bf16 seq=2048 params=([0-9,]+)", log)
    require(params and "d_model=1440 layers=43 " in log and f"ska_layers={0 if backbone else 10} " in log and
            f"readout_block_size={r} chol_block_size={s}" in log and
            f"deterministic=True warmup=5 steps={steps}" in log, "unexpected model or probe settings")
    rows = [p for p in map(str.split, log.splitlines()) if len(p) == 9 and p[0] == str(b)]
    require(len(rows) == 1 and rows[0][1:3] == [str(32 // b), "32"], "missing or invalid probe row")
    alloc, reserved, warm, seconds, tps, total = [float(x.replace(",", "")) for x in rows[0][3:]]
    require(all(math.isfinite(x) and x > 0 for x in (alloc, reserved, warm, seconds, tps))
            and tps == total and abs(seconds * tps - 65536) < 32, "invalid memory or throughput")
    result = dict(status="ok", params=int(params[1].replace(",", "")), alloc_GiB=alloc,
                  reserved_GiB=reserved, warm_GiB=warm, seconds=seconds, tps=tps)
    if s:
        counts = re.findall(rf"\[ska-chol\] timed pdbs={b} fallback blocks=(\d+)/(\d+) "
                            r"\([^)]*\) layer_calls=(\d+)/(\d+)", log)
        require(len(counts) == 1, "missing or duplicate timed fallback counters")
        hits, blocks, calls, layers = map(int, counts[0])
        require(blocks == steps * 32 * 10 * 8 * (1984 // s) and layers == steps * 10 * (32 // b)
                and 0 <= hits <= blocks and 0 <= calls <= layers, "inconsistent fallback counts")
        result.update(fallback_blocks=hits, blocks=blocks, block_rate=hits / blocks,
                      fallback_calls=calls, calls=layers, call_rate=calls / layers)
    return result


def bitwise(log, remaining=False):
    if not remaining:
        require("PASS jitter retry" in log, "missing jitter check")
    for b, s in SHAPES:
        if not remaining or (b, s) != (2, 8):
            require(f"PASS BF16 SKABlock B{b} T2048 S{s} |" in log, "incomplete BF16 sweep")
        if not remaining or b != 2:
            require(f"PASS FP32 mixed B{b} T139 H3 S{s} |" in log and all(
                f"PASS FP32 B{b} T2048 H8 S{s} seed={seed} |" in log
                for seed in (17, 43, 72)), "incomplete FP32 sweep")


def parity(log):
    require(re.search(r"\b[1-9]\d* passed\b", log) and not re.search(
        r"\b\d+ (skipped|failed|errors?|xfailed)\b|^SKIPPED", log, re.M), "check pytest results")


def stats(log, report):
    rows = [row for row in csv.reader(log.splitlines()) if len(row) > 2 and
            any(re.fullmatch(r"\d+(?:\.\d+)?", cell.strip()) for cell in row)]
    require(rows and "SKIPPED" not in log, f"empty {report}")
    if report == "nvtx_gpu_proj_sum":
        require(all(any(x in ",".join(row) for row in rows) for x in ("forward", "backward", "optimizer")),
                "missing projected phase timings")


class Suite:
    def __init__(self, out, check, remaining=False):
        self.remaining = remaining
        self.out, self.check = out, check
        self.rows = []

    def run(self, name, cmd, validate):
        # Only validated subprocesses get reusable logs.
        path = self.out / (name + ".log")
        if path.exists():
            return validate(path.read_text())
        require(not self.check, f"missing {path}")
        print(f"Running {name}", flush=True)
        partial = path.with_suffix(".partial")
        with partial.open("w") as stream:
            rc = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT).returncode
        log = partial.read_text()
        try:
            data = validate(log)
            require(rc == 0 or (isinstance(data, dict) and data.get("status") == "OOM" and
                                "CUDA out of memory" in log and rc == 1), f"exit {rc}")
        except Exception as exc:
            raise RuntimeError(f"{name}: {exc}. Inspect {partial}") from exc
        partial.replace(path)
        return data

    def probe(self, name, b, r, s, *, pinned=False, backbone=False, trace=False):
        root = self.out / "reference" if pinned else ROOT
        steps = 2 if trace else 20
        model = ["--model_config", str(self.out / "mamba2.json")] if backbone else ["--model-from-run", SPEC]
        cmd = PYTHON + [str(root / "scripts/probe_pdbs.py"), *model, "--seq", "2048",
                        "--pdbs", str(b), "--effective-batch", "32", "--deterministic",
                        "--warmup", "5", "--steps", str(steps), "--readout-block-size", str(r),
                        "--chol-block-size", str(s)]
        if trace:
            cmd = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                   "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
                   "--force-overwrite=true", f"--output={self.out / name}", *cmd, "--nsys"]

        def validate(log):
            data = parse_probe(log, b, r, s, steps, backbone)
            require(data["status"] == "ok" or name.startswith("screen-"), "required control OOM")
            if trace:
                report = self.out / (name + ".nsys-rep")
                require(report.is_file() and report.stat().st_size, f"missing {report}")
            return data

        result = self.run(name, cmd, validate)
        if not trace:
            self.rows.append(dict(name=name, B=b, R=r, S=s, **result))
            print(name, result, flush=True)
        return result

    def timings(self):
        for i in (1, 2, 3):
            if not self.remaining:
                self.probe(f"dense-{i}", 2, 0, 0)
                self.probe(f"readout-{i}", 2, 64, 0)
                for side in (("current", "v1") if i == 2 else ("v1", "current")):
                    self.probe(f"{side}-{i}", 2, 64, 8, pinned=side == "v1")
            self.probe(f"mamba2-{i}", 2, 0, 0, backbone=True)
        # B2/S8 is either recorded in 73f99ac or covered by current-1..3 above.
        candidates = []
        for b, s in SHAPES:
            if (b, s) != (2, 8):
                row = self.probe(f"screen-b{b}-s{s}-1", b, 64, s)
                if row["status"] == "ok":
                    candidates.append((row["seconds"], b, s))
        if candidates:
            _, b, s = min(candidates)
            for i in (2, 3):
                self.probe(f"screen-b{b}-s{s}-{i}", b, 64, s)

    def summary(self):
        groups = {}
        for row in self.rows:
            groups.setdefault(row["name"].rsplit("-", 1)[0], []).append(row)
        lines = []
        for name, rows in groups.items():
            if any(r["status"] == "OOM" for r in rows):
                lines.append(f"{name}: OOM, excluded")
                continue
            seconds = median(r["seconds"] for r in rows)
            lines.append(f"{name}: n={len(rows)} {seconds:.4f} s/update {65536/seconds:,.0f} tok/s")
        if self.remaining:
            lines.append("Supplement only. See docs/benchmarks/h200-1p5b at 73f99ac for earlier B2/S8 controls.")
            return "\n".join(lines) + "\n"
        old, new = groups["v1"], groups["current"]
        require(all((x["fallback_blocks"], x["fallback_calls"]) == (y["fallback_blocks"], y["fallback_calls"])
                    for x, y in zip(old, new)), "different pinned/current fallback counts")
        wins = sum(y["seconds"] < x["seconds"] for x, y in zip(old, new))
        lines.append(f"Current vs v1 wins: {wins}/3")
        return "\n".join(lines) + "\n"

    def profiles(self):
        if self.remaining:
            plan = [("trace-mamba2", 2, 0, 0)]
            # Keep S fixed while varying accumulation and launches per token.
            viable = {(row["B"], row["S"]) for row in self.rows if row["S"] and row["status"] == "ok"}
            viable -= {(row["B"], row["S"]) for row in self.rows if row["status"] == "OOM"}
            selected = sorted((b, s) for b, s in viable if s == 8)
            if not selected and viable:
                selected = [min(viable)]
            plan.extend((f"trace-b{b}-s{s}", b, 64, s) for b, s in selected)
        else:
            plan = [("trace-v1", 2, 64, 8), ("trace-current", 2, 64, 8)]
        for name, b, r, s in plan:
            self.probe(name, b, r, s, pinned=name == "trace-v1", backbone=name == "trace-mamba2", trace=True)
            for report in REPORTS:
                self.run(f"{name}-{report}", ["nsys", "stats", "--report", report,
                         "--format", "csv", str(self.out / (name + ".nsys-rep"))],
                         lambda log: stats(log, report))
        # nsys stats creates the SQLite sidecars. Keep them for deeper analysis.
        exports = [str(self.out / (name + ".sqlite")) for name, *_ in plan]
        self.run("launches", PYTHON + ["scripts/analyze_h200_launches.py", *exports],
                 lambda log: require(all(Path(file).name in log for file in exports), "missing launch analysis"))

    def execute(self):
        flag = "--remaining" if self.remaining else "--sweep"
        self.run("bitwise", PYTHON + ["scripts/check_chol_bitwise.py", flag],
                 lambda log: bitwise(log, self.remaining))
        if not self.remaining:
            self.run("parity", PYTHON + ["-m", "pytest", "-q", "-s", "-rs", "code-tests/test_chol_block.py",
                     "code-tests/test_chol_stats.py", "code-tests/test_chol_wiring.py",
                     "code-tests/test_blocked_value_readout.py"], parity)
        self.timings()
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in self.rows for k in r)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(self.rows)
        summary = self.summary()
        print(summary, flush=True)
        for filename, contents in (("summary.txt", summary), ("timings.csv", stream.getvalue())):
            path = self.out / filename
            if self.check:
                require(path.read_text() == contents, f"missing or inconsistent {path}")
            else:
                path.write_text(contents)
        self.profiles()
        print("Single-H200 supplement complete" if self.remaining else "Full single-H200 screen complete", self.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--remaining", action="store_true", help="skip the controls and traces in 73f99ac")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="audit existing logs without launching jobs")
    mode.add_argument("--resume", action="store_true", help="reuse completed logs in this allocation")
    args = parser.parse_args()
    out = args.out.resolve()
    os.chdir(ROOT)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    require(not subprocess.check_output(["git", "status", "--porcelain"]), "use a clean checkout")
    scope = "remaining" if args.remaining else "full"
    if args.remaining:
        check_reference()
    if args.check or args.resume:
        require((out / "scope").read_text().strip() == scope, "wrong scope, check --remaining")
        require((out / "commit").read_text().strip() == sha, "checkout changed")
    if not args.check:
        import torch
        require(os.environ.get("WORLD_SIZE", "1") == "1" and torch.cuda.device_count() == 1
                and "H200" in torch.cuda.get_device_name(0), "run with one visible H200")
        sys.path.insert(0, str(ROOT))
        os.environ["PYTHONPATH"] = str(ROOT)
        if not args.resume:
            out.mkdir(parents=True)
            (out / "commit").write_text(sha + "\n")
            (out / "scope").write_text(scope + "\n")
        prepare(out, args.remaining)
    Suite(out, args.check, args.remaining).execute()


if __name__ == "__main__":
    main()
