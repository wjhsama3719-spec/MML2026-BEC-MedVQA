"""SLAKE full evaluation (English test subset, 1,061 questions per arm).

Usage:
    python -m rcmt_ma.run_full_eval --arm base
    python -m rcmt_ma.run_full_eval --arm mmedpo
"""
from __future__ import annotations

import argparse
import collections

from .common import read_jsonl
from .eval_common import pred_file, run_greedy
from .dataset_io import arm_slug


def summarize(dataset: str, arm: str, suffix: str = ""):
    recs = read_jsonl(pred_file(dataset, arm, suffix))
    if not recs:
        print("no predictions")
        return {}
    acc = sum(1 for r in recs if r["correct"]) / len(recs)
    by = collections.defaultdict(lambda: [0, 0])
    for r in recs:
        by[r["qtype"]][0] += int(r["correct"]); by[r["qtype"]][1] += 1
    out = {"n": len(recs), "acc": round(acc, 4),
           "by_type": {k: {"n": v[1], "acc": round(v[0] / max(1, v[1]), 4)} for k, v in by.items()}}
    print(f"[summary {dataset}:{arm_slug(arm)}{suffix}] {out}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="base")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    run_greedy("slake", args.arm, limit=args.limit, suffix=args.suffix)
    summarize("slake", args.arm, args.suffix)


if __name__ == "__main__":
    main()
