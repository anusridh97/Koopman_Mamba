#!/usr/bin/env python3
"""Rebuild the README tables from the raw result files in this directory.

    python3 results/mamba3-matched/make_tables.py

Stdlib only. Every number in README.md comes from this script reading the
files under ppl/, downstream/ and ruler/ -- nothing is typed in by hand.

Metric convention (Mamba / Mamba-3 papers): acc_norm for HellaSwag and ARC-C;
acc for LAMBADA, PIQA, ARC-E, WinoGrande, BoolQ and OpenBookQA (the Mamba-3 paper
reports OBQA as acc, Table 3). "Avg-6" averages
LAMBADA, HellaSwag, PIQA, ARC-E, ARC-C, WinoGrande -- the six-task average used
in every earlier report, kept fixed so numbers stay comparable across reports.
"Avg-7" adds OpenBookQA: the "Average" column of the Mamba-3 paper's Table 3.
"""

import csv
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))

MODELS = [  # (directory tag, display name, params)
    ("ours-1p5b-matched", "Echo 1.5B matched (ours)", "1,501,551,805"),
    ("mamba3-mimo1p5b", "Mamba-3 MIMO 1.5B", "1,497,082,880"),
    ("mamba3-siso1p5b", "Mamba-3 SISO 1.5B", "1,494,723,584"),
    ("ours-1p688b-peer", "Echo 1.688B peer (ours, oversized)", "1,688,046,968"),
    ("ours-440m-matched", "Echo 440M matched (ours)", "444,535,352"),
    ("mamba3-mimo444m", "Mamba-3 MIMO 444M", ""),
    ("mamba3-siso443m", "Mamba-3 SISO 443M", ""),
]

TASKS = [  # (lm-eval task, metric, column)
    ("lambada_openai_encfg", "acc,none", "LAMBADA"),
    ("hellaswag", "acc_norm,none", "HellaSwag"),
    ("piqa", "acc,none", "PIQA"),
    ("arc_easy", "acc,none", "ARC-E"),
    ("arc_challenge", "acc_norm,none", "ARC-C"),
    ("winogrande", "acc,none", "WinoGrande"),
]
EXTRA = [("boolq", "acc,none", "BoolQ"), ("openbookqa", "acc,none", "OBQA")]


def ppl(tag):
    p = os.path.join(HERE, "ppl", f"{tag}.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))["metrics"]["fineweb_ppl"]["ppl"]


def downstream(tag):
    merged = {}
    for f in sorted(glob.glob(os.path.join(HERE, "downstream", tag, "results_*.json"))):
        merged.update(json.load(open(f))["results"])
    return merged


def fmt(x):
    return "—" if x is None else f"{x:.2f}"


def main():
    head = (["Model", "Params", "Held-out PPL", "LAMBADA PPL"] + [c for _, _, c in TASKS]
            + ["Avg-6", "Avg-7"] + [c for _, _, c in EXTRA])
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for tag, name, params in MODELS:
        r = downstream(tag)
        vals = [r[t][m] * 100 if t in r and m in r[t] else None for t, m, _ in TASKS]
        avg = sum(vals) / len(vals) if all(v is not None for v in vals) else None
        extra = [r[t][m] * 100 if t in r and m in r[t] else None for t, m, _ in EXTRA]
        obqa = extra[1]
        avg7 = (sum(vals) + obqa) / 7 if avg is not None and obqa is not None else None
        # perplexity is NOT a percentage -- never scale it by 100.
        lppl = r.get("lambada_openai_encfg", {}).get("perplexity,none")
        p = ppl(tag)
        row = ([name, params or "—", "—" if p is None else f"{p:.4f}", fmt(lppl)]
               + [fmt(v) for v in vals] + [fmt(avg), fmt(avg7)] + [fmt(v) for v in extra])
        print("| " + " | ".join(row) + " |")

    print()
    for d in sorted(glob.glob(os.path.join(HERE, "ruler", "*", "summary.csv"))):
        rows = list(csv.reader(open(d)))
        tasks, scores = rows[1][1:], [float(x) for x in rows[2][1:]]
        print(f"RULER {os.path.basename(os.path.dirname(d))}: mean {sum(scores)/len(scores):.2f} over {len(scores)} tasks")
        print("  " + ", ".join(f"{t} {s:g}" for t, s in zip(tasks, scores)))


if __name__ == "__main__":
    main()
