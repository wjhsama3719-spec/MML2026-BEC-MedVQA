"""Extract the PathVQA official test shard (6,719 rows) and sample 300 (seed 0).

Source: https://hf-mirror.com/datasets/flaviagiammarino/path-vqa
        data/test-0000{0,1,2}-of-00003-*.parquet
All 6,719 test images are written to ``data/pathvqa/imgs``; the 300-question
evaluation subset is chosen with ``random.Random(0).sample(range(n), 300)``.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from ..paths import DOWNLOADS, PATHVQA, ensure_dirs
from ..common import save_json, write_jsonl, answer_type_for


def build(outdir: Path | None = None) -> dict:
    import pyarrow.parquet as pq
    ensure_dirs()
    outdir = Path(outdir or PATHVQA)
    imgs = outdir / "imgs"
    imgs.mkdir(parents=True, exist_ok=True)
    files = [DOWNLOADS / f"pathvqa_test_{i}.parquet" for i in range(3)]
    recs = []
    gid = 0
    for fi, fp in enumerate(files):
        pf = pq.ParquetFile(str(fp))
        for batch in pf.iter_batches(batch_size=256):
            rows = batch.to_pylist()
            for r in rows:
                img = r["image"]
                b = img["bytes"] if isinstance(img, dict) else img
                fn = f"{gid:05d}.jpg"
                with open(imgs / fn, "wb") as f:
                    f.write(b)
                a = str(r["answer"]).strip()
                recs.append({
                    "id": gid,
                    "question": str(r["question"]).strip(),
                    "gold": a,
                    "answer_type": answer_type_for(a),
                    "image": f"pathvqa/imgs/{fn}",
                    "orig_path": img.get("path") if isinstance(img, dict) else None,
                })
                gid += 1
        print(f"[pathvqa] read shard {fi}: total {gid}", flush=True)
    write_jsonl(outdir / "questions.jsonl", recs)
    ids = random.Random(0).sample(range(len(recs)), 300)
    save_json(outdir / "sampled300.json", {"seed": 0, "n": 300, "ids": ids})
    sampled = [recs[i] for i in ids]
    write_jsonl(outdir / "sampled300.jsonl", sampled)
    meta = {"n": len(recs), "n_sample": 300, "seed": 0, "answer_types_all": _cnt(recs),
            "answer_types_sample": _cnt(sampled)}
    save_json(outdir / "meta.json", meta)
    print("[pathvqa]", meta, flush=True)
    return meta


def _cnt(recs):
    d = {}
    for r in recs:
        d[r["answer_type"]] = d.get(r["answer_type"], 0) + 1
    return d


if __name__ == "__main__":
    build()
