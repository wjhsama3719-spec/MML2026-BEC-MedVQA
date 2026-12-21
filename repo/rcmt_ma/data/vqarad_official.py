"""Build the official 451-question VQA-RAD test split from the HF mirror parquet.

Source: https://hf-mirror.com/datasets/flaviagiammarino/vqa-rad
        file data/test-00000-of-00001-e5bc3d208bb4deeb.parquet  (451 rows)

The official VQA-RAD public JSON (2,248 questions) does NOT carry a train/test
split.  This HF mirror distributes the official 451 test items (273 CLOSED +
178 OPEN) with image bytes.  We write images to ``data/vqarad_official/imgs``
and a normalised ``questions.jsonl`` (id, question, answer, answer_type, image).
The answer_type is recovered by matching question text against the public
JSON's ``answer_type`` field (450/451 match); the one unmatched question
("are the borders of the mass well-defined?" / answer "no") is CLOSED.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

from ..paths import DOWNLOADS, VQARAD_OFFICIAL, VQARAD_PUBLIC_JSON, ensure_dirs
from ..common import save_json, write_jsonl, norm_text


def _answer_type_map():
    pub = json.loads(Path(VQARAD_PUBLIC_JSON).read_text(encoding="utf-8"))
    m = collections.defaultdict(list)
    for r in pub:
        m[str(r["question"]).strip().lower()].append(str(r.get("answer_type", "")).strip().upper())
    return m


def build(outdir: Path | None = None) -> dict:
    import pyarrow.parquet as pq
    ensure_dirs()
    outdir = Path(outdir or VQARAD_OFFICIAL)
    imgs = outdir / "imgs"
    imgs.mkdir(parents=True, exist_ok=True)
    p = DOWNLOADS / "vqarad_test.parquet"
    rows = pq.read_table(str(p)).to_pylist()
    types = _answer_type_map()
    recs = []
    for i, r in enumerate(rows):
        img = r["image"]
        b = img["bytes"] if isinstance(img, dict) else img
        fn = f"{i:04d}.jpg"
        with open(imgs / fn, "wb") as f:
            f.write(b)
        q = str(r["question"]).strip()
        a = str(r["answer"]).strip()
        cand = types.get(q.lower())
        if cand:
            at = cand[0]
            if at not in ("CLOSED", "OPEN"):
                at = "CLOSED" if a.lower() in ("yes", "no") else "OPEN"
        else:
            # heuristic fallback: yes/no answer or a yes/no style question -> CLOSED
            at = "CLOSED" if a.lower() in ("yes", "no") else "OPEN"
        recs.append({
            "id": i,
            "question": q,
            "gold": a,
            "answer_type": at,
            "image": f"vqarad_official/imgs/{fn}",
            "orig_path": img.get("path") if isinstance(img, dict) else None,
        })
    write_jsonl(outdir / "questions.jsonl", recs)
    cnt = collections.Counter(r["answer_type"] for r in recs)
    meta = {
        "source": "hf-mirror:flaviagiammarino/vqa-rad test-00000-of-00001-e5bc3d208bb4deeb.parquet",
        "n": len(recs),
        "answer_types": dict(cnt),
        "n_closed": int(cnt.get("CLOSED", 0)),
        "n_open": int(cnt.get("OPEN", 0)),
        "imgs": str(imgs),
    }
    save_json(outdir / "meta.json", meta)
    print("[vqarad_official]", meta, flush=True)
    return meta


if __name__ == "__main__":
    build()
