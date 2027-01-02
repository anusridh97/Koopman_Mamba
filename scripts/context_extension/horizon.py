"""Descriptive horizons from one frozen base and one evaluated checkpoint."""

import argparse
import json
from compare import report, read


def horizons(base, candidate):
    hb, _ = read(base)
    hc, _ = read(candidate)
    b, c = hb["meta"], hc["meta"]
    if b["kind"] != c["kind"] or b["step"] != 0 or b["reset"] != "none" or c["reset"] != "none":
        raise ValueError("use the unmodified base of the same architecture")
    # Require paired observations. Produce contrasts for reporting separately.
    report([base, candidate], draws=10)
    lengths = hc["lengths"]
    if lengths != [2048 * 2**i for i in range(len(lengths))] or not lengths:
        raise ValueError("need a full sequence of doublings from 2048")
    anchor = report([base])["by_length"][2048]["acc8"][0]
    out = {
        "architecture": b["kind"],
        "anchor": anchor,
        "status": "calibrated" if anchor >= 0.5 else "uncalibrated 2K anchor",
    }
    for name, path in [("before", base), ("after", candidate)]:
        res = report([path])["by_length"]
        contiguous = anchor >= 0.5
        result = {"retrieval_horizon": None, "positive_natural_lengths": [], "curve": []}
        for n, v in res.items():
            acc = v["acc8"][0]
            retention = (acc - 0.125) / (anchor - 0.125) if anchor >= 0.5 else None
            passed = bool(
                retention is not None and retention >= 0.8 and acc >= 0.5 and v["margin"][1] > 0
            )
            contiguous = contiguous and passed
            if contiguous:
                result["retrieval_horizon"] = n
            if v["half_gain"][1] > 0 and v["swap_gain"][1] > 0:
                result["positive_natural_lengths"].append(n)
            result["curve"].append(dict(tokens=n, accuracy=acc, retention=retention, passed=passed))
        out[name] = result
    x, y = [out[k]["retrieval_horizon"] for k in ("before", "after")]
    out["observed_horizon_ratio"] = y / x if x and y else None
    out["right_censored"] = [
        k for k in ("before", "after") if out[k]["retrieval_horizon"] == lengths[-1]
    ]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base")
    p.add_argument("candidate")
    a = p.parse_args()
    print(json.dumps(horizons(a.base, a.candidate), indent=2))
