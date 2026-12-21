"""Image-quality proxy features for SLAKE / VQA-RAD official / PathVQA.

quality_raw = 0.5*contrast + 0.3*sharpness + 0.1*(1-overexposed)
              + 0.1*(1-underexposed)
then min-max style normalisation using the 5th/95th percentiles.

contrast   = std of grey levels in [0,1]
sharpness  = mean |Laplacian| of grey levels (scipy.ndimage.laplace)
over/under = fraction of pixels with grey > 0.98 / < 0.02
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from ..paths import DATA, QUALITY_DIR, WORK, ensure_dirs
from ..common import read_jsonl, save_json


def one_image(path) -> dict:
    im = Image.open(path).convert("RGB")
    gray = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    contrast = float(gray.std())
    lap = ndimage.laplace(gray)
    sharp = float(np.mean(np.abs(lap)))
    over = float(np.mean(gray > 0.98))
    under = float(np.mean(gray < 0.02))
    raw = 0.5 * contrast + 0.3 * sharp + 0.1 * (1.0 - over) + 0.1 * (1.0 - under)
    h, w = gray.shape
    return {"contrast": contrast, "sharpness": sharp, "over": over, "under": under,
            "raw": raw, "width": int(w), "height": int(h),
            "aspect": float(min(w, h) / max(w, h))}


def normalize(raws: dict, lo=5, hi=95) -> dict:
    vals = np.array([v["raw"] for v in raws.values()])
    p5, p95 = np.percentile(vals, [lo, hi])
    denom = max(1e-9, p95 - p5)
    for k, v in raws.items():
        v["quality"] = float(np.clip((v["raw"] - p5) / denom, 0, 1))
    return raws


def compute_for_records(recs, name: str) -> dict:
    ensure_dirs()
    out = {}
    for i, r in enumerate(recs):
        rel = r["image"]
        if rel in out:
            continue
        p = DATA / rel
        out[rel] = one_image(p)
        if (i + 1) % 200 == 0:
            print(f"[quality:{name}] {i+1}/{len(recs)}", flush=True)
    normalize(out)
    save_json(QUALITY_DIR / f"{name}.json", {"records": out})
    vals = np.array([v["quality"] for v in out.values()])
    print(f"[quality:{name}] n={len(out)} mean={vals.mean():.3f} min={vals.min():.3f} max={vals.max():.3f}", flush=True)
    return out


def main():
    ensure_dirs()
    # SLAKE English subset images (dedupe)
    en = read_jsonl(WORK / "slake_questions_en.jsonl")
    compute_for_records(en, "slake_en")
    vq = read_jsonl(DATA / "vqarad_official" / "questions.jsonl")
    compute_for_records(vq, "vqarad_official")
    pv = read_jsonl(DATA / "pathvqa" / "sampled300.jsonl")
    compute_for_records(pv, "pathvqa300")


if __name__ == "__main__":
    main()
