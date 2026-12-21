"""Normalised question loaders for the three evaluation sets."""
from __future__ import annotations

from pathlib import Path

from .paths import DATA, WORK
from .common import read_jsonl

DATASETS = ["slake", "vqarad_official", "pathvqa"]


def load_questions(dataset: str) -> list[dict]:
    if dataset == "slake":
        recs = read_jsonl(WORK / "slake_questions_en.jsonl")
    elif dataset == "vqarad_official":
        recs = read_jsonl(DATA / "vqarad_official" / "questions.jsonl")
    elif dataset == "pathvqa":
        recs = read_jsonl(DATA / "pathvqa" / "sampled300.jsonl")
    else:
        raise KeyError(dataset)
    out = []
    for r in recs:
        q = dict(r)
        q["qtype"] = str(q.get("answer_type", "OPEN")).strip()
        q["image_abs"] = str(DATA / q["image"])
        out.append(q)
    return out


def arm_slug(arm: str) -> str:
    a = str(arm).lower()
    if a in ("base", "原始", "none", ""):
        return "base"
    if a in ("mmedpo", "aligned", "lora"):
        return "mmedpo"
    return a
