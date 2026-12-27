#!/usr/bin/env python3
"""Summarize single-H200 Nsight SQLite captures of two 65,536-token probe updates."""
import argparse
from collections import Counter
from contextlib import closing
from pathlib import Path
import sqlite3
from statistics import median

PREFIX = "CUPTI_ACTIVITY_KIND_"


def analyze(db):
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    updates = db.execute("""
        SELECT coalesce(n.text, s.value) AS label FROM NVTX_EVENTS n
        LEFT JOIN StringIds s ON n.textId=s.id
        WHERE n.end > n.start AND coalesce(n.text, s.value) GLOB 'update_[0-9]*'
        ORDER BY n.start""").fetchall()
    if updates != [("update_1",), ("update_2",)]:
        raise ValueError("expected exactly two complete NVTX update ranges, use --nsys --steps 2")

    # Keep runtime and driver times separate. A driver call can nest inside a
    # runtime call. Ignore ambiguous IDs instead of multiplying joined events.
    calls, api_ns, entered = Counter(), Counter(), {}
    for kind in ("RUNTIME", "DRIVER"):
        if PREFIX + kind not in tables:
            continue
        for start, end, cid, name in db.execute(f"""
                SELECT a.start, a.end, a.correlationId, s.value FROM {PREFIX}{kind} a
                JOIN StringIds s ON a.nameId=s.id WHERE s.value LIKE 'cu%Launch%'"""):
            if not name.startswith(("cudaLaunchKernel", "cuLaunchKernel", "cudaGraphLaunch",
                                    "cuGraphLaunch", "cudaLaunchCooperative", "cuLaunchCooperative")):
                continue
            api = "runtime" if name.startswith("cuda") else "driver"
            calls[api] += 1
            api_ns[api] += end - start
            if cid:
                entered[cid] = start if cid not in entered else None
    if not calls:
        raise ValueError("no CUDA launch API records, check CUDA API tracing")

    # Nsight omits unused tables. Merge all streams and include memory work.
    parts = [f"SELECT start,end,deviceId,coalesce(correlationId,0) FROM {PREFIX}KERNEL"]
    for kind in ("MEMCPY", "MEMSET"):
        if PREFIX + kind in tables:
            parts.append(f"SELECT start,end,deviceId,NULL FROM {PREFIX}{kind}")
    durations = []
    first = edge = gpu = None
    gaps = gap_ns = matched = late = before_api_ns = 0
    for start, end, device, cid in db.execute(" UNION ALL ".join(parts) + " ORDER BY start"):
        if first is None:
            first = edge = start
            gpu = device
        if gpu != device or end < start:
            raise ValueError("require valid timestamps from a single GPU")
        if cid is not None:
            durations.append(end - start)
        if start > edge:
            gaps += 1
            gap_ns += start - edge
            host = entered.get(cid)
            if host is not None and host <= start:
                matched += 1
                if host > edge:
                    late += 1
                    before_api_ns += host - edge
        edge = max(edge, end)
    if not durations or edge == first:
        raise ValueError("no usable CUDA kernel activity")
    durations.sort()
    span = edge - first
    return {
        "kernels": len(durations), "median_ns": median(durations),
        "p95_ns": durations[(95 * len(durations) - 1) // 100],
        "span_ns": span, "busy_ns": span - gap_ns, "gaps": gaps, "gap_ns": gap_ns,
        "matched": matched, "late": late, "before_api_ns": before_api_ns,
        "calls": calls, "api_ns": api_ns,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args(argv)
    for path in args.reports:
        try:
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                m = analyze(db)
        except (ValueError, sqlite3.Error) as exc:
            parser.error(f"{path}: {exc}")
        print(f"{path} (assuming 2 × 65,536 tokens)")
        print(f"  GPU kernel launches {m['kernels']:,}, {m['kernels']/131072:.6f}/token, "
              f"median {m['median_ns']/1e3:.3f} us, p95 {m['p95_ns']/1e3:.3f} us")
        print(f"  First to last GPU activity {m['span_ns']/1e6:.3f} ms, "
              f"busy union {m['busy_ns']/1e6:.3f} ms ({m['busy_ns']/m['span_ns']:.2%}), "
              f"{m['gaps']:,} gaps totaling {m['gap_ns']/1e6:.3f} ms")
        for api, count in m["calls"].items():
            print(f"  {api} launch API calls {count:,}, summed {m['api_ns'][api]/1e6:.3f} ms")
        print(f"  {m['matched']:,} gaps ending in a correlated kernel, "
              f"{m['late']:,} with API entry during gap, {m['before_api_ns']/1e6:.3f} ms before entry")
    print("API times can overlap GPU work and each other. Gaps can include synchronization, "
          "dependencies and profiler overhead. Inspect the timeline before attributing causes.")


if __name__ == "__main__":
    main()
