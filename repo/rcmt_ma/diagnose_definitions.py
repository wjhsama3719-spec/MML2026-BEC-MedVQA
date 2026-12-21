"""Diagnostic follow-up to error report: try alternative definitions of

  (A) the "type prior" baseline
  (B) the knowledge-dependent question types for blind_spot

Reads existing predictions / groups only (CPU, seconds).  Writes
work/full/diag_definitions.json.
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd

from .calibrate import oof_lr, onehot
from .common import load_json, read_jsonl, save_json
from .paths import AUDIT_DIR, CALIB_DIR, WORK
from .stats_tests import auc, aurc, err_at_coverage

BASE = WORK


def load_slake():
    rows = []
    for arm in ["base", "mmedpo"]:
        for r in read_jsonl(BASE / "pred" / f"slake_{arm}.jsonl"):
            rows.append({"id": int(r["id"]), "arm": arm, "qtype": r["qtype"],
                         "content_type": r.get("content_type"), "y": int(bool(r["correct"]))})
    return pd.DataFrame(rows)


def type_prior_variants(df: pd.DataFrame) -> dict:
    y = df["y"].to_numpy(); g = df["id"].to_numpy()
    out = {}
    sets = {
        "answer_type_only": onehot(df, "qtype"),
        "content_type_only": onehot(df, "content_type"),
        "additive_answer_plus_content": pd.concat([onehot(df, "qtype").reset_index(drop=True),
                                                     onehot(df, "content_type").reset_index(drop=True)], axis=1),
        "interaction_qtype_x_content (current)": onehot(df, "qtype_key") if "qtype_key" in df else pd.concat([onehot(df, "qtype").reset_index(drop=True), onehot(df, "content_type").reset_index(drop=True)], axis=1),
    }
    # make qtype_key explicitly
    df = df.copy(); df["qtype_key"] = df["qtype"].astype(str) + "|" + df["content_type"].fillna("NA").astype(str)
    sets["interaction_qtype_x_content (current)"] = onehot(df, "qtype_key")
    for name, X in sets.items():
        p = oof_lr(X, y, g)
        out[name] = {"n_features": int(X.shape[1]), "auc": float(auc(y, p)),
                     "aurc": float(aurc(y, p)), "err_at_10": float(err_at_coverage(y, p))}

    # non-parametric frequency priors: per-fold empirical accuracy by type (with fallback global)
    for col, name in [("qtype", "answer_type_freq_prior"), ("content_type", "content_type_freq_prior")]:
        from sklearn.model_selection import GroupKFold
        p = np.zeros(len(y)); prior = y.mean()
        for tr, va in GroupKFold(n_splits=5).split(df, y, g):
            for v in df.iloc[va][col].unique():
                m = df.iloc[tr][col].eq(v).to_numpy()
                p[np.asarray(va)[df.iloc[va][col].to_numpy() == v]] = y[tr][m].mean() if m.any() else prior
        out[name] = {"auc": float(auc(y, p)), "aurc": float(aurc(y, p)), "err_at_10": float(err_at_coverage(y, p))}

    # empirical accuracy table by content_type (overall, for insight)
    tab = df.groupby("content_type")["y"].agg(["count", "mean"]).sort_values("mean")
    out["content_type_accuracy_table"] = {str(k): {"n": int(v["count"]), "acc": float(v["mean"])}
                                           for k, v in tab.iterrows()}
    out["answer_type_accuracy_table"] = {str(k): {"n": int(v["count"]), "acc": float(v["mean"])}
                                          for k, v in df.groupby("qtype")["y"].agg(["count", "mean"]).iterrows()}
    return out


def blind_spot_variants() -> dict:
    rows = read_jsonl(AUDIT_DIR / "kg_groups_slake.jsonl")
    # We only have stored group-level fields (question_entities, pred_entities, gold_entities).
    def q_no(r): return len(r.get("question_entities") or []) == 0
    # reconstruct answer-entity presence from current class / entities
    # kg_pred is one of: blind_spot if q_no & content KG, etc.
    # For tracks we need qent/ansent state from stored entity lists.
    def a_pred_no(r): return len(r.get("pred_entities") or []) == 0
    def a_gold_no(r): return len(r.get("gold_entities") or []) == 0

    types = sorted(set(str(r.get("content_type")) for r in rows))
    tab = {}
    for t in types:
        sub = [r for r in rows if str(r.get("content_type")) == t]
        qn = sum(1 for r in sub if q_no(r))
        # per-arm counts (rows are per arm; one question appears twice)
        pred_cond = Counter((q_no(r), a_pred_no(r)) for r in sub)
        gold_cond = Counter((q_no(r), a_gold_no(r)) for r in sub)
        tab[t] = {"n_records": len(sub), "q_no_entity_records": qn,
                  "qno_and_apred_no": int(pred_cond.get((True, True), 0)),
                  "qno_and_agold_no": int(gold_cond.get((True, True), 0)),
                  "qno_and_apred_yes": int(pred_cond.get((True, False), 0)),
                  "qno_and_agold_yes": int(gold_cond.get((True, False), 0))}

    # Candidate blind definitions: q has no entity AND content_type in S AND (optionally answer no entity)
    out = {"per_type": tab, "candidates": {}}
    allt = set(types)
    candidate_sets = {
        "KG_only (current)": {"KG"},
        "KG+Organ": {"KG", "Organ"},
        "KG+Abnormality": {"KG", "Abnormality"},
        "KG+Organ+Abnormality": {"KG", "Organ", "Abnormality"},
        "KG+Organ+Abnormality+Position": {"KG", "Organ", "Abnormality", "Position"},
        "all_except_Modality": allt - {"Modality"},
        "all_except_Modality_Plane": allt - {"Modality", "Plane"},
        "KG+Organ+Abnormality+Position+Size+Quantity": {"KG", "Organ", "Abnormality", "Position", "Size", "Quantity"},
        "all": allt,
        "Organ_only": {"Organ"},
        "Abnormality_only": {"Abnormality"},
        "Modality_only": {"Modality"},
    }
    for name, S in candidate_sets.items():
        b_pred_anyans = sum(1 for r in rows if q_no(r) and str(r.get("content_type")) in S)
        b_pred_noans = sum(1 for r in rows if q_no(r) and str(r.get("content_type")) in S and a_pred_no(r))
        b_gold_anyans = sum(1 for r in rows if q_no(r) and str(r.get("content_type")) in S)
        b_gold_noans = sum(1 for r in rows if q_no(r) and str(r.get("content_type")) in S and a_gold_no(r))
        out["candidates"][name] = {"blind_pred_anyans": int(b_pred_anyans),
                                   "blind_pred_qno_ansno": int(b_pred_noans),
                                   "blind_gold_anyans": int(b_gold_anyans),
                                   "blind_gold_qno_ansno": int(b_gold_noans),
                                   "target_pred": 324, "target_gold": 224}
    return out


def main():
    df = load_slake()
    out = {"type_prior_variants": type_prior_variants(df), "blind_spot_variants": blind_spot_variants()}
    save_json(WORK / "diag_definitions.json", out)
    print(json.dumps(out["type_prior_variants"], ensure_ascii=False, indent=1))
    print("=== blind")
    for k, v in out["blind_spot_variants"]["candidates"].items():
        print(f"{k:42s} pred_anyans={v['blind_pred_anyans']:4d} gold_anyans={v['blind_gold_anyans']:4d}")
    print("per-type:")
    for k, v in out["blind_spot_variants"]["per_type"].items():
        print(k, v)


if __name__ == "__main__":
    main()
