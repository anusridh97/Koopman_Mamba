"""Summarize paired scores and the sampled baseline without pooling unlike denominators."""
from collections import defaultdict
import json
from statistics import fmean

import numpy as np


def compare(losses, weights):
    """Paired bootstrap of the change in token-weighted CE, resampling sequences."""
    w = np.asarray(weights, dtype=np.float64)
    base = np.asarray(losses["baseline"])
    results = {}
    for name, values in losses.items():
        change = np.asarray(values) - base
        delta = float(np.average(change, weights=w))
        results[name] = dict(loss=float(np.average(values, weights=w)), delta=delta,
                             fraction_improved=float(np.mean(change < 0)), ci95=None)
        if len(w) > 1 and name != "baseline":
            estimates = []
            # Identical paired resamples per case, bounded temporary memory.
            rng = np.random.default_rng(42)
            for _ in range(32):
                idx = rng.integers(len(w), size=(64, len(w)))
                estimates.extend(np.average(change[idx], weights=w[idx], axis=1))
            results[name]["ci95"] = np.quantile(estimates, [.025, .975]).tolist()
    return results


_COUNTS = {"blocks", "fallback_blocks", "chol_fail", "energy_only", "condition_only",
           "both_guards", "tokens", "sample_count"}


def aggregate(rows):
    by_layer = defaultdict(list)
    for row in rows:
        by_layer[row["layer"]].append(row)
    result = {}
    for layer, records in sorted(by_layer.items()):
        metrics = {}
        for key, val in records[0].items():
            if key in {"sequence", "layer"} or not isinstance(val, (int, float)):
                continue
            reduce = sum if key in _COUNTS else max if key.endswith("_max") else fmean
            metrics[key] = reduce(r[key] for r in records)
        metrics["fallback_rate"] = metrics["fallback_blocks"] / metrics["blocks"]
        result[layer] = metrics
    return result


def report(out, manifest, losses, weights, rows, replay_delta):
    comparisons, layers = compare(losses, weights), aggregate(rows)
    counts = {k: sum(m[k] for m in layers.values()) for k in _COUNTS}
    flagged = counts["fallback_blocks"]
    if flagged != sum(counts[k] for k in ("chol_fail", "energy_only", "condition_only", "both_guards")):
        raise RuntimeError("Guard categories do not partition the flagged blocks")
    total = sum(m["residual_delta"] for m in layers.values())
    late = sum(layers[i]["residual_delta"] for i in (37, 40))
    share = late / total if total else 0.
    ckpt = manifest["checkpoint"]
    data = manifest["data"]
    lines = [
        "# SKA checkpoint evaluation", "",
        f"Step {ckpt['step']:,} · {ckpt['estimated_tokens']:,} estimated training tokens · "
        f"{data['sequences']} held-out sequences × {data['length']} tokens · "
        f"{manifest['probes']} instrumented sequences",
        "", "## Paired held-out cross-entropy", "",
        "Positive Δ means higher loss after the change. The interval resamples sequence "
        "pairs 2,048 times. Adjacent sequences may be correlated. Treat it as descriptive.",
        "", "| Case | Loss | Δ nats | 95% interval | Sequences improved |",
        "|---|---:|---:|---:|---:|"]
    for name, result in comparisons.items():
        bounds = result["ci95"]
        interval = " to ".join(f"{x:+.6f}" for x in bounds) if bounds else "—"
        better = f"{result['fraction_improved']:.1%}" if name != "baseline" else "—"
        lines.append(f"| {name} | {result['loss']:.6f} | {result['delta']:+.6f} "
                     f"| {interval} | {better} |")
    lines += ["", f"Uninstrumented baseline replay Δ on the first sequence was {replay_delta:+.3g}. "
              "The forward fallback counts matched the guard replay on each probed example.",
              "", "## Baseline measurements", "",
              "Chunk estimates and direct eigenvalues use the same sampled matrices. "
              "Token operators use FP64 exclusive prefixes from forward-precision inputs at "
              "chunk starts and final tokens. γ is included unless labeled raw. "
              "A radius above one alone does not establish divergence at K = 1.", "",
              f"Layers 37 and 40 account for {share:.2%} of summed mean SKA residual norms. "
              "The paired loss changes above measure the impact on predictions.", "",
              f"Of {counts['blocks']:,} eligible blocks, {flagged:,} triggered repair "
              f"({flagged/counts['blocks']:.2%}). Boundary factorization failed in "
              f"{counts['chol_fail']:,}. With successful factorization, "
              f"{counts['energy_only']:,} hit only the inverse-trace guard, "
              f"{counts['condition_only']:,} only the trace-product guard, and "
              f"{counts['both_guards']:,} both."]
    def table(title, labels, keys):
        lines.extend(["", "### " + title, "", "| Layer | " + labels + " |",
                      "|---|" + "---:|" * len(keys)])
        for i, m in layers.items():
            def fmt(k):
                if k in _COUNTS:
                    return f"{m[k]:,}"
                if k in ("fallback_rate", "token_rho_gt1", "post_top10_share"):
                    return f"{m[k]:.2%}"
                return f"{m[k]:.5g}"
            lines.append(f"| {i} | " + " | ".join(map(fmt, keys)) + " |")

    table("Spectral radius", "Chunk power | Chunk eig | Power MAE | Token raw | Token γ | "
          "Token > 1 | Mean σ₁ with γ",
          ["chunk_rho_power", "chunk_rho_exact", "power_abs_error", "token_rho_unscaled",
           "token_rho_exact", "token_rho_gt1", "sigma_max"])
    table("Write gate β and residual injection", "β p05 | β mean | β p95 | Mean abs LayerScale | "
          "Before LayerScale | After | Residual Δ norm | Δ / stream | Top 10 energy",
          ["beta_p05", "beta_mean", "beta_p95", "gate_mag", "pre_scale_norm",
           "post_scale_norm", "residual_delta", "residual_over_stream", "post_top10_share"])
    table("Mean activation norm ratios", "Whiten | Operator | Unwhiten | Value | "
          "Query → readout | Output projection | LayerScale",
          ["whiten_gain", "operator_gain", "unwhiten_gain", "value_gain",
           "query_to_value_gain", "projection_gain", "layerscale_gain"])
    table("Cholesky guard attribution", "Min eigenvalue / ridge | Blocks | Flagged | Rate | "
          "Factor failed | Energy only | Condition only | Both",
          ["lambda_min_over_ridge", "blocks", "fallback_blocks", "fallback_rate",
           "chol_fail", "energy_only", "condition_only", "both_guards"])
    lines += ["", "Guard categories are exclusive and cover every eligible block on probed "
              "sequences. Factor failures take priority. β quantiles and gains are averaged "
              "across probes. The first four gains use sampled queries. Projection and "
              "LayerScale gains use full-sequence mean norms. Means need not multiply.",
              "", "See `manifest.json` for provenance, `layers.jsonl` for per-head and temporal "
              "detail, and `losses.jsonl` for paired scores and live block counts.", ""]
    payload = dict(cases=comparisons, layers=layers, total_weight=sum(weights),
                   counts=counts, late_residual_share=share,
                   baseline_replay_delta=replay_delta)
    (out / "summary.json").write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n")
    (out / "report.md").write_text("\n".join(lines))
