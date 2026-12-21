"""Teacher-forced sequence log-likelihood of the greedy answer.

For every prediction record we append the answer tokens (plus EOS) after the
image+question prompt and compute  sum_t log p(a_t | image, question, a_<t).

Output: work/full/logprob/{dataset}_{arm}.jsonl

Usage:
    python -m rcmt_ma.score_logprob --dataset slake --arm base
"""
from __future__ import annotations

import argparse
import time

from .common import append_jsonl, now, read_jsonl
from .dataset_io import arm_slug
from .eval_common import pred_file
from .paths import LOGPROB_DIR, ensure_dirs


def logprob_file(dataset: str, arm: str) -> "object":
    return LOGPROB_DIR / f"{dataset}_{arm_slug(arm)}.jsonl"


def run(dataset: str, arm: str, limit: int | None = None, engine=None):
    from .llava_med import make_engine
    ensure_dirs()
    preds = read_jsonl(pred_file(dataset, arm))
    if limit is not None:
        preds = preds[:limit]
    out = logprob_file(dataset, arm)
    done = {int(r["id"]) for r in read_jsonl(out)} if out.exists() else set()
    todo = [r for r in preds if int(r["id"]) not in done]
    print(f"[logprob:{dataset}:{arm_slug(arm)}] preds={len(preds)} done={len(done)} todo={len(todo)}", flush=True)
    if not todo:
        return {"skipped": True, "n": len(done)}
    if engine is None:
        adapter_ds = {"vqarad_official": "vqa_rad", "pathvqa": "slake"}.get(dataset, dataset)
        engine = make_engine(adapter_ds, arm_slug(arm))
    t0 = time.time()
    for i, r in enumerate(todo):
        ts = time.time()
        from .paths import DATA
        try:
            sc = engine.score_logprob(r.get("question"), DATA / r["image"], r["pred"])
        except Exception as e:
            print(f"ERR id={r['id']} {type(e).__name__}: {e}", flush=True)
            # cannot happen often; record a neutral score so later stages still run
            sc = {"logprob_sum": float("nan"), "logprob_mean": float("nan"), "n_answer_tokens": 0}
        rec = {"id": int(r["id"]), "arm": arm_slug(arm), "logprob_sum": sc["logprob_sum"],
               "logprob_mean": sc["logprob_mean"], "n_answer_tokens": sc["n_answer_tokens"],
               "answer_len_chars": len(str(r["pred"])), "sec": round(time.time() - ts, 3), "ts": now()}
        append_jsonl(out, rec)
        if (i + 1) % 50 == 0:
            print(f"  [logprob:{dataset}:{arm_slug(arm)}] {i+1}/{len(todo)} avg={(time.time()-t0)/(i+1):.2f}s", flush=True)
    print(f"[logprob:{dataset}:{arm_slug(arm)}] DONE {len(todo)} in {time.time()-t0:.1f}s", flush=True)
    return {"n_written": len(todo), "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="slake", choices=["slake", "vqarad_official", "pathvqa"])
    ap.add_argument("--arm", default="base")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    run(args.dataset, args.arm, args.limit)


if __name__ == "__main__":
    main()
