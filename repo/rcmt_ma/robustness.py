"""Robustness / cost experiments (no model calls; use saved predictions & OOF scores).

Outputs work/full/robustness.json with:
  * open-answer correctness threshold sweep 0.3..0.8 (SLAKE, PathVQA, VQA-RAD official)
  * self-consistency sample-count sweep k=2/3/4/5 (AUC of raw mode share)
  * isotonic recalibration ECE (2-fold grouped OOF) for SLAKE / VQA-RAD
  * cost-sensitive AURC (missed diagnosis x2: gold positive and wrong)
"""
from __future__ import annotations

import json
import math
from collections import defaultdict

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold

from .calibrate import KG_CLASSES, build_df
from .common import is_correct, read_jsonl, save_json, polarity
from .dataset_io import load_questions
from .eval_common import pred_file
from .paths import CALIB_DIR, SC_DIR, WORK
from .stats_tests import auc, aurc, ece, weighted_aurc, err_at_coverage, metrics


def _preds_map(dataset: str, arm: str) -> dict:
    return {int(r["id"]): r for r in read_jsonl(pred_file(dataset, arm))}


def threshold_sensitivity() -> dict:
    out = {}
    ths = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    for dataset in ["slake", "vqarad_official", "pathvqa"]:
        arms = ["base", "mmedpo"] if dataset != "pathvqa" else ["base"]
        res = {}
        for th in ths:
            accs = {}
            all_y = []
            for arm in arms:
                recs = read_jsonl(pred_file(dataset, arm))
                cs = [is_correct(r["qtype"], r["gold"], r["pred"], threshold=th) for r in recs]
                accs[arm] = float(np.mean(cs)) if cs else float("nan")
                all_y.extend(cs)
            res[str(th)] = {"overall": float(np.mean(all_y)) if all_y else float("nan"), "by_arm": accs}
        out[dataset] = res
    # ordering invariance check (monotone; group-level ordering)
    return out


def k_sweep() -> dict:
    """AUC of raw mode-share for k = 2..5 from stored 5 samples."""
    out = {}
    for arm in ["base", "mmedpo"]:
        f = SC_DIR / f"slake_{arm}.jsonl"
        recs = read_jsonl(f)
        if not recs:
            continue
        # correctness from preds
        pm = _preds_map("slake", arm)
        rows = []
        for r in recs:
            p = pm.get(int(r["id"]))
            if p is None:
                continue
            rows.append((r, int(bool(p["correct"]))))
        for k in [2, 3, 4, 5]:
            vals, ys = [], []
            for r, y in rows:
                labels = r["labels"][:k]
                from collections import Counter
                c = Counter(labels)
                vals.append(max(c.values()) / k)
                ys.append(y)
            out.setdefault(str(k), {})[arm] = {"auc": auc(ys, vals), "n": len(ys)}
    # merged both arms
    for k in [2, 3, 4, 5]:
        vals, ys = [], []
        for arm in ["base", "mmedpo"]:
            f = SC_DIR / f"slake_{arm}.jsonl"
            pm = _preds_map("slake", arm)
            for r in read_jsonl(f):
                p = pm.get(int(r["id"]))
                if p is None:
                    continue
                from collections import Counter
                c = Counter(r["labels"][:k])
                vals.append(max(c.values()) / k)
                ys.append(int(bool(p["correct"])))
        if k not in out:
            out[str(k)] = {}
        out[str(k)]["merged"] = {"auc": auc(ys, vals), "n": len(ys)}
    return out


def _align_oof(dataset: str) -> tuple:
    """Return (pred records list in arm order, score dict by (id,arm))."""
    if dataset == "slake":
        recs = read_jsonl(pred_file("slake", "base")) + read_jsonl(pred_file("slake", "mmedpo"))
        oof = read_jsonl(CALIB_DIR / "calib_oof.jsonl")
        smap = {(int(r["id"]), r["arm"]): r for r in oof}
        return recs, smap
    recs = []
    arms = ["base", "mmedpo"] if dataset != "pathvqa" else ["base"]
    for a in arms:
        recs += read_jsonl(pred_file(dataset, a))
    oof = read_jsonl(CALIB_DIR / f"calib_oof_{dataset}.jsonl")
    smap = {(int(r["id"]), r["arm"]): r for r in oof}
    return recs, smap


def isotonic_ece() -> dict:
    out = {}
    # SLAKE: main BEC score (stratified + interaction) from OOF
    recs, smap = _align_oof("slake")
    y = np.array([int(bool(r["correct"])) for r in recs])
    score = np.array([smap[(int(r["id"]), r["arm"])]["score_stratified_interaction"] for r in recs])
    groups = np.array([int(r["id"]) for r in recs])
    e_before = ece(y, score)
    gkf = GroupKFold(n_splits=2)
    iso = np.full(len(y), np.nan)
    for tr, va in gkf.split(score.reshape(-1, 1), y, groups):
        ir = IsotonicRegression(out_of_bounds="clip").fit(score[tr], y[tr])
        iso[va] = ir.predict(score[va])
    out["slake"] = {"ece_before": float(e_before), "ece_after_isotonic_group2fold": float(ece(y, iso)),
                    "n": int(len(y))}
    # VQA-RAD official: use the best combined OOF score available (type_prior_plus_all)
    try:
        recs, smap = _align_oof("vqarad_official")
        y = np.array([int(bool(r["correct"])) for r in recs])
        key = "score_type_prior_plus_all"
        if key not in next(iter(smap.values())):
            key = "score_combined"
        score = np.array([smap[(int(r["id"]), r["arm"])][key] for r in recs])
        groups = np.array([int(r["id"]) for r in recs])
        e_before = ece(y, score)
        gkf = GroupKFold(n_splits=2)
        iso = np.full(len(y), np.nan)
        for tr, va in gkf.split(score.reshape(-1, 1), y, groups):
            ir = IsotonicRegression(out_of_bounds="clip").fit(score[tr], y[tr])
            iso[va] = ir.predict(score[va])
        out["vqarad_official"] = {"ece_before": float(e_before), "ece_after_isotonic_group2fold": float(ece(y, iso)),
                                  "n": int(len(y)), "score_used": key}
    except Exception as e:  # noqa: BLE001
        out["vqarad_official"] = {"error": repr(e)}
    return out


def cost_sensitive() -> dict:
    out = {}
    for dataset in ["slake", "vqarad_official"]:
        recs, smap = _align_oof(dataset)
        y = np.array([int(bool(r["correct"])) for r in recs])
        if dataset == "slake":
            score = np.array([smap[(int(r["id"]), r["arm"])]["score_stratified_interaction"] for r in recs])
        else:
            key = "score_type_prior_plus_all"
            if key not in next(iter(smap.values())):
                key = "score_combined"
            score = np.array([smap[(int(r["id"]), r["arm"])][key] for r in recs])
        gold_pos = np.array([polarity(r["gold"]) == "yes" for r in recs])
        mn = np.array([(gold_pos[i] and y[i] == 0) for i in range(len(y))])
        w = np.where(mn, 2.0, 1.0)
        out[dataset] = {"n": int(len(y)), "n_gold_positive": int(gold_pos.sum()),
                        "n_missed_positive": int(mn.sum()),
                        "aurc_unweighted": float(aurc(y, score)),
                        "aurc_weighted_miss_x2": float(weighted_aurc(y, score, w)),
                        "err_at_10_unweighted": float(err_at_coverage(y, score)),
                        "n_weight2": int(w.sum() - len(w))}
    return out


def main():
    res = {
        "threshold_sensitivity": threshold_sensitivity(),
        "k_sweep": k_sweep(),
        "isotonic_ece": isotonic_ece(),
        "cost_sensitive": cost_sensitive(),
    }
    save_json(WORK / "robustness.json", res)
    print(json.dumps({k: (v if k in ("k_sweep", "isotonic_ece", "cost_sensitive") else "...") for k, v in res.items()}, ensure_ascii=False)[:4000])


if __name__ == "__main__":
    main()
