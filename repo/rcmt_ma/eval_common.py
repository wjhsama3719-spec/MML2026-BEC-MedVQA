"""Shared greedy-decoding runner with per-record resume support."""
from __future__ import annotations

import time
from pathlib import Path

import torch

from .common import append_jsonl, is_correct, now, read_jsonl, save_json
from .dataset_io import arm_slug, load_questions
from .paths import PRED_DIR, ensure_dirs


def max_new_for(qtype: str, dataset: str) -> int:
    """Greedy budget: closed 8 tokens, open 24 (SLAKE) / 32 (other sets)."""
    qt = str(qtype).upper()
    if qt.startswith("CLOSED"):
        return 8
    if dataset == "slake":
        return 24
    return 32


def pred_file(dataset: str, arm: str, suffix: str = "") -> Path:
    return PRED_DIR / f"{dataset}_{arm_slug(arm)}{suffix}.jsonl"


def run_greedy(dataset: str, arm: str, limit: int | None = None,
               suffix: str = "", engine=None, adapter_dataset: str | None = None,
               extra_fields: dict | None = None, only_ids=None,
               max_new_override: int | None = None, image_fn=None,
               question_fn=None, quiet_every: int = 20,
               records: list[dict] | None = None) -> dict:
    """Generate greedy answers for one dataset/arm.

    engine: optionally pass an already-initialised LlavaMedEngine (otherwise a
            new one is created for this dataset/arm).
    image_fn(question_rec) -> PIL image or path (defaults to rec['image_abs'])
    question_fn(question_rec) -> str (defaults to rec['question'])
    """
    from .llava_med import make_engine
    ensure_dirs()
    recs = records if records is not None else load_questions(dataset)
    if only_ids is not None:
        want = set(int(x) for x in only_ids)
        recs = [r for r in recs if int(r["id"]) in want]
    if limit is not None:
        recs = recs[:int(limit)]
    out = pred_file(dataset, arm, suffix)
    done = {int(r["id"]) for r in read_jsonl(out)} if out.exists() else set()
    todo = [r for r in recs if int(r["id"]) not in done]
    print(f"[greedy:{dataset}:{arm_slug(arm)}{suffix}] total={len(recs)} done={len(done)} todo={len(todo)}", flush=True)
    if not todo:
        return {"dataset": dataset, "arm": arm_slug(arm), "n": len(done), "skipped": True}
    if engine is None:
        engine = make_engine(adapter_dataset or (dataset if dataset != "pathvqa" else "slake"), arm_slug(arm))
    t0 = time.time()
    k = 0
    for r in todo:
        q = r["question"]
        img = r["image_abs"]
        if question_fn is not None:
            q = question_fn(r)
        if image_fn is not None:
            img = image_fn(r)
        mn = max_new_override if max_new_override is not None else max_new_for(r["qtype"], dataset)
        ts = time.time()
        try:
            texts = engine.generate(q, img, max_new_tokens=mn, do_sample=False,
                                    num_return_sequences=1)
            pred = texts[0] if texts else ""
        except Exception as e:  # keep going; record the failure
            pred = ""
            print(f"ERR id={r['id']} {type(e).__name__}: {e}", flush=True)
            if "out of memory" in str(e).lower():
                torch.cuda.empty_cache()
        dt = time.time() - ts
        ok = bool(is_correct(r["qtype"], r["gold"], pred))
        rec = {
            "id": int(r["id"]), "arm": arm_slug(arm), "qtype": r["qtype"],
            "content_type": r.get("content_type"), "question": r["question"],
            "prompt_question": q, "gold": r["gold"], "pred": pred,
            "correct": ok, "image": r["image"], "max_new_tokens": mn,
            "gen_sec": round(dt, 3), "ts": now(),
        }
        if extra_fields:
            for kk, vv in extra_fields.items():
                rec[kk] = vv
        append_jsonl(out, rec)
        k += 1
        if k % quiet_every == 0:
            el = time.time() - t0
            print(f"  [{dataset}:{arm_slug(arm)}{suffix}] {k}/{len(todo)} last={dt:.2f}s avg={el/k:.2f}s pred={pred[:50]!r}", flush=True)
    el = time.time() - t0
    print(f"[greedy:{dataset}:{arm_slug(arm)}{suffix}] DONE {k} in {el:.1f}s ({el/max(1,k):.2f}s/item)", flush=True)
    return {"dataset": dataset, "arm": arm_slug(arm), "n_written": k, "seconds": el}
