"""Central path configuration for the BEC reproduction.

Everything lives under D:\\MML大作业 (override with env MML_BASE).
"""
from __future__ import annotations

import os
from pathlib import Path

BASE = Path(os.environ.get("MML_BASE", r"D:\MML大作业"))
REPO = BASE / "repo" / "rcmt_ma"
DATA = BASE / "data"
MODELS = BASE / "models"
WORK = BASE / "work" / "full"
FIGURES = BASE / "figures"
LOGS = BASE / "logs"

SLAKE_DIR = DATA / "slake"
SLAKE_TEST_JSON = SLAKE_DIR / "test.json"
SLAKE_IMAGES = SLAKE_DIR / "images" / "imgs"
SLAKE_KG_ZIP = SLAKE_DIR / "KG.zip"

VQARAD_PUBLIC_JSON = DATA / "vqa_rad" / "VQA_RAD Dataset Public.json"
VQARAD_PUBLIC_IMAGES = DATA / "vqa_rad" / "images"
VQARAD_OFFICIAL = DATA / "vqarad_official"
PATHVQA = DATA / "pathvqa"
DOWNLOADS = DATA / "downloads"

LLAVA_MED = MODELS / "llava-med-v1.5"
CLIP_DIR = MODELS / "clip-vit-l-336"
ADAPTERS = {
    "slake": MODELS / "mmedpo_checkpoints" / "llava-med-1.5_slake_mmedpo",
    "vqa_rad": MODELS / "mmedpo_checkpoints" / "llava-med-1.5_vqa-rad_mmedpo",
    "iuxray": MODELS / "mmedpo_checkpoints" / "llava-med-1.5_iuxray_mmedpo",
    "mimic": MODELS / "mmedpo_checkpoints" / "llava-med-1.5_mimic_mmedpo",
}

# Output files (work/full)
KG_DIR = WORK / "kg"
LOGPROB_DIR = WORK / "logprob"
SC_DIR = WORK / "sc"
QUALITY_DIR = WORK / "quality"
PRED_DIR = WORK / "pred"
CALIB_DIR = WORK / "calib"
EXP_DIR = WORK / "exp"
AUDIT_DIR = WORK / "audit"


def ensure_dirs() -> None:
    for d in [WORK, FIGURES, LOGS, KG_DIR, LOGPROB_DIR, SC_DIR, QUALITY_DIR,
              PRED_DIR, CALIB_DIR, EXP_DIR, AUDIT_DIR, VQARAD_OFFICIAL, PATHVQA]:
        d.mkdir(parents=True, exist_ok=True)
