"""VQA-RAD official 451-question test-split evaluation (both arms).

Usage:
    python -m rcmt_ma.eval_official --arm base
    python -m rcmt_ma.eval_official --arm mmedpo
"""
from __future__ import annotations

import argparse
import collections

from .common import read_jsonl
from .eval_common import pred_file, run_greedy
from .dataset_io import arm_slug


def summarize(arm: str, suffix: str = ""):
    recs = read_jsonl(pred_file("vqarad_official", arm, suffix))
    if not recs:
        return {}
    acc = sum(1 for r in recs if r["correct"]) / len(recs)
    by = collections.defaultdict(lambda: [0, 0])
    for r in recs:
        by[r["qtype"]][0] += int(r["correct"]); by[r["qtype"]][1] += 1
    out = {"n": len(recs), "acc": round(acc, 4),
           "by_type": {k: {"n": v[1], "acc": round(v[0] / max(1, v[1]), 4)} for k, v in by.items()}}
    print(f"[summary vqarad_official:{arm_slug(arm)}{suffix}] {out}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="base")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    run_greedy("vqarad_official", args.arm, limit=args.limit, suffix=args.suffix,
               adapter_dataset="vqa_rad")
    summarize(args.arm, args.suffix)


if __name__ == "__main__":
    main()
