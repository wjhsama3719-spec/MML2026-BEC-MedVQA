"""Self-consistency sampling (temperature 0.7, top-p 0.9, k samples).

For each prediction record the engine draws k samples in one batched
generate call (fallback: k separate calls).  Polarity labels and the mode
share are stored.

Output: work/full/sc/{dataset}_{arm}.jsonl

Usage:
    python -m rcmt_ma.self_consistency --dataset slake --arm base --k 5
"""
from __future__ import annotations

import argparse
import time

import torch

from .common import (append_jsonl, label_distribution, now, polarity, read_jsonl,
                     stable_hash_int, words)


def consistency_label(text: str) -> str:
    """Label used for the self-consistency mode share.

    yes / no for polar answers; otherwise the normalised answer phrase itself
    (so two different verbose phrases do NOT count as 'consistent' merely
    because both are non-yes/no).
    """
    p = polarity(text)
    if p in ("yes", "no"):
        return p
    return " ".join(words(text)) or "<empty>"


def consistency_mode_share(texts: list[str]) -> float:
    from collections import Counter
    if not texts:
        return 0.0
    c = Counter(consistency_label(t) for t in texts)
    return max(c.values()) / len(texts)
from .dataset_io import arm_slug
from .eval_common import max_new_for, pred_file
from .paths import DATA, SC_DIR, ensure_dirs


def sc_file(dataset: str, arm: str) -> "object":
    return SC_DIR / f"{dataset}_{arm_slug(arm)}.jsonl"


def run(dataset: str, arm: str, k: int = 5, limit: int | None = None,
        engine=None, temperature: float = 0.7, top_p: float = 0.9):
    from .llava_med import make_engine
    ensure_dirs()
    preds = read_jsonl(pred_file(dataset, arm))
    if limit is not None:
        preds = preds[:limit]
    out = sc_file(dataset, arm)
    existing = {}
    if out.exists():
        for r in read_jsonl(out):
            existing[int(r["id"])] = r
    # only accept records that have the full k samples
    done = {i for i, r in existing.items() if len(r.get("samples", [])) >= k}
    todo = [r for r in preds if int(r["id"]) not in done]
    print(f"[sc:{dataset}:{arm_slug(arm)}] k={k} preds={len(preds)} done={len(done)} todo={len(todo)}", flush=True)
    if not todo:
        return {"skipped": True, "n": len(done)}
    if engine is None:
        adapter_ds = {"vqarad_official": "vqa_rad", "pathvqa": "slake"}.get(dataset, dataset)
        engine = make_engine(adapter_ds, arm_slug(arm))
    # if we are extending k (e.g. k=3 was stored before), start fresh for those ids
    t0 = time.time()
    for i, r in enumerate(todo):
        mn = max_new_for(r["qtype"], dataset)
        seed = stable_hash_int("sc", r["id"], arm_slug(arm), mod=2**31 - 1)
        ts = time.time()
        texts: list[str] = []
        try:
            texts = engine.generate(r["question"], DATA / r["image"], max_new_tokens=mn,
                                    do_sample=True, temperature=temperature, top_p=top_p,
                                    num_return_sequences=k, seed=seed)
        except Exception as e:
            print(f"[sc] batched sampling failed id={r['id']}: {type(e).__name__}: {e}; fallback", flush=True)
            torch.cuda.empty_cache()
        if len(texts) < k:
            texts = []
            for j in range(k):
                try:
                    tx = engine.generate(r["question"], DATA / r["image"], max_new_tokens=mn,
                                         do_sample=True, temperature=temperature, top_p=top_p,
                                         num_return_sequences=1, seed=seed + 101 * (j + 1))
                    texts.extend(tx)
                except Exception as e:
                    print(f"[sc] fallback failed id={r['id']} j={j}: {e}", flush=True)
            if len(texts) < k:
                texts = texts + [""] * (k - len(texts))
        labels = [consistency_label(t) for t in texts[:k]]
        pol_labels = [polarity(t) for t in texts[:k]]
        ld = label_distribution(pol_labels)
        from collections import Counter
        c = Counter(labels)
        rec = {"id": int(r["id"]), "arm": arm_slug(arm), "k": k, "samples": texts[:k],
               "labels": labels, "polarity_labels": pol_labels, "seed": seed,
               "temperature": temperature, "top_p": top_p,
               "mode_share": max(c.values()) / k if labels else 0.0,
               "yes_frac": ld["yes_frac"], "no_frac": ld["no_frac"],
               "phrase_frac": ld["phrase_frac"],
               "sec": round(time.time() - ts, 3), "ts": now()}
        append_jsonl(out, rec)
        if (i + 1) % 20 == 0:
            print(f"  [sc:{dataset}:{arm_slug(arm)}] {i+1}/{len(todo)} avg={(time.time()-t0)/(i+1):.2f}s", flush=True)
    print(f"[sc:{dataset}:{arm_slug(arm)}] DONE {len(todo)} in {time.time()-t0:.1f}s", flush=True)
    return {"n_written": len(todo), "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="slake", choices=["slake", "vqarad_official", "pathvqa"])
    ap.add_argument("--arm", default="base")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    run(args.dataset, args.arm, k=args.k, limit=args.limit)


if __name__ == "__main__":
    main()
