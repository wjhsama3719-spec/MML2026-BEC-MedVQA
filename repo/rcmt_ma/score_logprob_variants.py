"""Re-score SLAKE answers to investigate token-boundary effects on mean logprob.

For every prediction record, compute teacher-forced token logprobs for two
answer tokenizations:
  * stripped answer (same as the main logprob file) + EOS
  * leading-space answer (" " + pred) + EOS  (the generated continuation normally
    starts with a space; we had stripped it in the saved pred text)

From the per-token logprobs we can derive:
  mean with/without EOS, sum with/without EOS, leading-space variants.

Output: work/full/logprob/checks/slake_{arm}_variants.jsonl
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from .common import append_jsonl, now, read_jsonl
from .dataset_io import arm_slug
from .eval_common import pred_file
from .paths import DATA, LOGPROB_DIR, ensure_dirs


def out_file(arm):
    return LOGPROB_DIR / "checks" / f"slake_{arm_slug(arm)}_variants.jsonl"


def run(arm: str, limit: int | None = None):
    from .llava_med import make_engine
    ensure_dirs()
    outdir = LOGPROB_DIR / "checks"
    outdir.mkdir(parents=True, exist_ok=True)
    out = out_file(arm)
    preds = read_jsonl(pred_file("slake", arm))
    if limit:
        preds = preds[:limit]
    done = {int(r["id"]) for r in read_jsonl(out)} if out.exists() else set()
    todo = [r for r in preds if int(r["id"]) not in done]
    print(f"[lp-variants:{arm}] n={len(preds)} done={len(done)} todo={len(todo)}", flush=True)
    if not todo:
        return
    eng = make_engine("slake", arm)
    t0 = time.time()
    for i, r in enumerate(todo):
        q, img, pred = r["question"], DATA / r["image"], r["pred"]
        lp = eng.score_logprob(q, img, pred)
        arr = np.asarray(lp["answer_token_logprobs"], dtype=float)
        # last token is EOS (we appended eos to non-empty answer tokens)
        n = len(arr)
        assert n == lp["n_answer_tokens"] and n >= 1
        rec = {
            "id": int(r["id"]), "arm": arm_slug(arm), "n_all": int(n),
            "sum_all": float(arr.sum()), "mean_all": float(arr.mean()),
            "sum_noeos": float(arr[:-1].sum()), "mean_noeos": float(arr[:-1].mean()) if n > 1 else float("nan"),
            "eos_logprob": float(arr[-1]),
        }
        lp2 = eng.score_logprob(q, img, " " + pred)
        arr2 = np.asarray(lp2["answer_token_logprobs"], dtype=float)
        rec.update({
            "n_space": int(len(arr2)),
            "sum_space": float(arr2.sum()), "mean_space": float(arr2.mean()),
            "sum_space_noeos": float(arr2[:-1].sum()),
            "mean_space_noeos": float(arr2[:-1].mean()) if len(arr2) > 1 else float("nan"),
            "space_eos_logprob": float(arr2[-1]),
        })
        rec["ts"] = now()
        append_jsonl(out, rec)
        if (i + 1) % 20 == 0:
            print(f"  [lp-variants:{arm}] {i+1}/{len(todo)} avg={(time.time()-t0)/(i+1):.2f}s", flush=True)
    print(f"[lp-variants:{arm}] DONE {len(todo)} in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="base")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    run(args.arm, args.limit)


if __name__ == "__main__":
    main()
