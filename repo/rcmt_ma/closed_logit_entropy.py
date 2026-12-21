"""Compute first-answer-token yes/no logit margin and predictive entropy for CLOSED SLAKE questions.

For each closed question/arm we run one forward pass of the four-bit model on the
already-used VQA prompt and read the next-token logits at the last prompt position.
Yes tokens: "Yes", "yes" (5592,5081); no tokens: "No", "no" (1770,708).
Writes work/full/calib/closed_token_signals.jsonl.
"""
from __future__ import annotations

import json
import math
import time

import torch

from .common import read_jsonl, write_jsonl
from .dataset_io import load_questions
from .llava_med import LlavaMedEngine, adapter_path_for
from .paths import CALIB_DIR, PRED_DIR

YES_IDS = [5592, 5081]
NO_IDS = [1770, 708]


def main():
    qs = {int(r["id"]): r for r in load_questions("slake")}
    out = []
    for arm in ["base", "mmedpo"]:
        preds = [r for r in read_jsonl(PRED_DIR / f"slake_{arm}.jsonl") if r["qtype"] == "CLOSED"]
        print("arm", arm, "closed", len(preds), flush=True)
        eng = LlavaMedEngine(adapter_path_for("slake", arm))
        t0 = time.time()
        for i, r in enumerate(preds):
            q = qs[int(r["id"])]
            emb = eng.prepare_inputs(q["question"], q["image_abs"])
            with torch.inference_mode():
                oo = eng.lm(inputs_embeds=emb,
                            attention_mask=torch.ones(emb.shape[:2], dtype=torch.long, device=eng.device),
                            use_cache=False, return_dict=True, num_logits_to_keep=1)
                lg = oo.logits[0, -1].float()
                ly = torch.logsumexp(lg[YES_IDS], dim=0)
                ln = torch.logsumexp(lg[NO_IDS], dim=0)
                margin_t = ly - ln
                margin = float(margin_t.item())             # >0 -> Yes more likely
                p_yes = float(torch.sigmoid(margin_t).item())
                # full-vocabulary predictive entropy
                logp = torch.log_softmax(lg, dim=-1)
                H_full = float(-(logp.exp() * logp).sum().item())
                top1 = float(logp.exp().max().item())
                del oo, lg, logp
            out.append({
                "id": int(r["id"]), "arm": arm, "qtype": "CLOSED",
                "y": int(bool(r["correct"])), "gold": q["gold"], "pred": r["pred"],
                "gold_polarity": ("yes" if str(q["gold"]).strip().lower().startswith("yes") else "no"),
                "prob_yes": p_yes, "logit_margin": margin,
                "abs_logit_margin": abs(margin),
                "binary_entropy": float(-(p_yes * math.log(max(p_yes, 1e-12)) + (1 - p_yes) * math.log(max(1 - p_yes, 1e-12)))),
                "H_full": H_full, "top1_prob": top1,
                "pred_yes": int(p_yes >= 0.5),
            })
            if (i + 1) % 25 == 0:
                print(f"  {arm} {i+1}/{len(preds)} elapsed {time.time()-t0:.0f}s", flush=True)
        print("arm done", arm, time.time()-t0, flush=True)
        del eng
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    write_jsonl(CALIB_DIR / "closed_token_signals.jsonl", out)
    print("wrote", len(out))


if __name__ == "__main__":
    main()
