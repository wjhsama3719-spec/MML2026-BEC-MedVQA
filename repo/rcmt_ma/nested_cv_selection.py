"""Nested (outer 5-fold / inner 4-fold) CV of the final candidate-model selection.

Outer folds: GroupKFold(5) by question id (same tier as all reported OOF results).
For every outer training split, an inner GroupKFold(4) compares a candidate library
of finalist pipelines (BEC variants, BEC+ logistic/RF variants, question-only RF).
The best inner-AUC candidate is refit on the whole outer-train split and evaluated
on the untouched outer-test split.

This handles the selection among this declared candidate library. The wider
exploratory search that produced the library is not replayed inside the folds, so
a residual post-selection optimism can remain; this is stated in the report.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .calibrate import build_df, design_base, onehot
from .common import read_jsonl, save_json, write_jsonl
from .dataset_io import load_questions
from .optimize_bec3 import build_all
from .optimize_knowledge_grouping import alt_labels
from .paths import AUDIT_DIR, WORK
from .stats_tests import auc, aurc, err_at_coverage, delong_test


def make_designs():
    df, y, g, G, A, ct = build_all()
    groups = {(int(r["id"]), r["arm"]): r for r in read_jsonl(AUDIT_DIR / "kg_groups_slake.jsonl")}
    base = design_base(df)
    logp = df[["logprob_mean", "logprob_sum", "n_answer_tokens"]].reset_index(drop=True)
    # KG-only and extended BEC designs
    K_orig = onehot(df, "kg_pred", "kgo")
    ext = alt_labels(df, groups, {"KG", "Organ", "Abnormality", "Position"})
    d_alt = df.assign(kga=ext)
    K_ext = onehot(d_alt, "kga", "kge")
    def inter(K):
        parts = []
        for nm, col in [("sc", "sc_mode_share"), ("fmt_starts", "fmt_starts_yn"),
                        ("fmt_log", "fmt_log_nwords"), ("fmt_hedge", "fmt_hedge"), ("quality", "quality")]:
            I = K.mul(df[col].to_numpy(), axis=0); I.columns = [c + "_x_" + nm for c in I.columns]; parts.append(I)
        return parts
    X42_orig = pd.concat([base.reset_index(drop=True), K_orig.reset_index(drop=True)] + inter(K_orig), axis=1)
    X42_ext = pd.concat([base.reset_index(drop=True), K_ext.reset_index(drop=True)] + inter(K_ext), axis=1)
    arm = pd.get_dummies(df.arm, prefix="arm").astype(float).reset_index(drop=True)
    armI = pd.DataFrame({f"arm_{c}_x_{b}": (df.arm == c).to_numpy() * df[b].to_numpy()
                         for c in ["base", "mmedpo"] for b in base.columns}).reset_index(drop=True)
    X59 = pd.concat([X42_ext.reset_index(drop=True), arm, armI, logp], axis=1)
    K42ctlog = pd.concat([X42_ext.reset_index(drop=True), ct.reset_index(drop=True), df[["logprob_mean"]].reset_index(drop=True)], axis=1)
    # G2: add location/modality
    qs = {int(r["id"]): r for r in load_questions("slake")}
    df2 = df.copy()
    df2["location"] = [qs[int(i)].get("location") for i in df2.id]
    df2["modality"] = [qs[int(i)].get("modality") for i in df2.id]
    G2 = pd.concat([G.reset_index(drop=True), onehot(df2, "location").reset_index(drop=True),
                    onehot(df2, "modality").reset_index(drop=True)], axis=1)
    # question-only
    qonly = pd.concat([onehot(df, "qtype").reset_index(drop=True), ct.reset_index(drop=True),
                       onehot(df2, "location").reset_index(drop=True), onehot(df2, "modality").reset_index(drop=True),
                       df["question"].str.split().str.len().astype(float).rename("q_nwords").reset_index(drop=True)], axis=1)
    return df, y, g, dict(X42_orig=X42_orig, X42_ext=X42_ext, X59=X59, K42ctlog=K42ctlog,
                           G=G.reset_index(drop=True), G2=G2, qonly=qonly)


def rf_make(leaf=2, mf=.3):
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=leaf, max_features=mf,
                                  random_state=0, n_jobs=-1)


def fit_predict(kind, X, y, idx_tr, idx_te, **kw):
    Xv = np.asarray(X, float)
    if kind == "lr":
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    else:
        clf = rf_make(**kw)
    clf.fit(Xv[idx_tr], y[idx_tr])
    return clf.predict_proba(Xv[idx_te])[:, 1]


def main():
    df, y, g, X = make_designs()
    # fixed-score baselines
    fixed = {}
    for rec in map(json.loads, open(WORK / "calib" / "calib_oof.jsonl", encoding="utf-8")):
        pass
    # align fixed scores by (id,arm)
    rows = list(map(json.loads, open(WORK / "calib" / "calib_oof.jsonl", encoding="utf-8")))
    kmap = {(r["id"], r["arm"]): r for r in rows}
    f_like = np.array([kmap[(int(i), a)]["score_likelihood"] for i, a in zip(df.id, df.arm)])
    f_format = np.array([kmap[(int(i), a)]["score_format"] for i, a in zip(df.id, df.arm)])

    # candidate library: name -> callable(train_idx, test_idx) / meta
    cand = {
        "likelihood": ("fixed", f_like, {}),
        "format": ("fixed", f_format, {}),
        "KGonly_BEC_LR": ("model", "lr", {"X": X["X42_orig"]}),
        "Extended_BEC_LR": ("model", "lr", {"X": X["X42_ext"]}),
        "Enhanced_BEC_LR": ("model", "lr", {"X": X["X59"]}),
        "K42_CT_Log_LR": ("model", "lr", {"X": X["K42ctlog"]}),
        "G_LR": ("model", "lr", {"X": X["G"]}),
        "G2_LR": ("model", "lr", {"X": X["G2"]}),
        "G_RF_leaf2_mf03": ("model", "rf", {"X": X["G"], "leaf": 2, "mf": .3}),
        "G2_RF_leaf2_mf03": ("model", "rf", {"X": X["G2"], "leaf": 2, "mf": .3}),
        "G2_RF_leaf5_mf03": ("model", "rf", {"X": X["G2"], "leaf": 5, "mf": .3}),
        "G2_RF_leaf2_sqrt": ("model", "rf", {"X": X["G2"], "leaf": 2, "mf": "sqrt"}),
        "G2_RF_leaf5_sqrt": ("model", "rf", {"X": X["G2"], "leaf": 5, "mf": "sqrt"}),
        "qonly_RF": ("model", "rf", {"X": X["qonly"], "leaf": 2, "mf": .3}),
    }

    outer = list(GroupKFold(5).split(np.zeros(len(y)), y, g))
    outer_oof = np.zeros(len(y)); picks = []; fold_info = []; t0 = time.time()
    for ofi, (tr, te) in enumerate(outer):
        # inner folds inside outer-train
        inner = list(GroupKFold(4).split(np.zeros(len(tr)), y[tr], g[tr]))
        inner_auc = {name: [] for name in cand}
        for name, spec in cand.items():
            if spec[0] == "fixed":
                sc = spec[1]; inner_auc[name] = float(roc_auc_score(y[tr], sc[tr]))
            else:
                kind = spec[1]; kw = spec[2]
                preds = np.zeros(len(tr))
                for itr, ite in inner:
                    preds[ite] = fit_predict(kind, kw["X"], y, tr[itr], tr[ite],
                                             **{k: v for k, v in kw.items() if k in ("leaf", "mf")})
                inner_auc[name] = float(roc_auc_score(y[tr], preds))
        best = max(inner_auc, key=inner_auc.get)
        picks.append(best)
        spec = cand[best]
        if spec[0] == "fixed":
            sc_te = spec[1][te]
        else:
            kw = spec[2]
            sc_te = fit_predict(spec[1], kw["X"], y, tr, te,
                                **{k: v for k, v in kw.items() if k in ("leaf", "mf")})
        outer_oof[te] = sc_te
        fa = float(roc_auc_score(y[te], sc_te))
        fold_info.append({"outer_fold": ofi, "n_test": int(len(te)), "pick": best,
                          "pick_inner_auc": float(inner_auc[best]),
                          "test_auc": fa,
                          "top3_inner": sorted(inner_auc.items(), key=lambda kv: -kv[1])[:3]})
        print(f"outer {ofi} picked {best} inner={inner_auc[best]:.4f} test={fa:.4f} elapsed={time.time()-t0:.0f}s", flush=True)

    out = {"design": "outer GroupKFold(5) by qid; inner GroupKFold(4); candidate library chosen inside inner only",
           "candidates": list(cand), "picks": picks, "fold_info": fold_info,
           "pooled_outer_auc": float(auc(y, outer_oof)), "outer_auc_by_fold": [f["test_auc"] for f in fold_info],
           "mean_fold_auc": float(np.mean([f["test_auc"] for f in fold_info])),
           "pooled_aurc": float(aurc(y, outer_oof)), "pooled_err_at_10": float(err_at_coverage(y, outer_oof)),
           "elapsed_sec": time.time() - t0}
    # compare to the strong reported OOF scores (for context only)
    kk = {f"{r['id']}_{r['arm']}": r for r in rows}
    out["context_oof_auc"] = {"KGonly_BEC": float(auc(y, np.array([kk[f"{int(i)}_{a}"]["score_stratified_interaction"] for i, a in zip(df.id, df.arm)]))),
                               "reported_G2_RF": 0.8498}
    save_json(WORK / "nested_cv_selection_results.json", out)
    # save outer predictions for audit
    write_jsonl(WORK / "calib" / "nested_cv_outer_oof.jsonl",
                [{"id": int(df.id.iloc[i]), "arm": df.arm.iloc[i], "qtype": df.qtype.iloc[i],
                  "y": int(y[i]), "score_nested": float(outer_oof[i])} for i in range(len(y))])
    print(json.dumps({k: v for k, v in out.items() if k not in ("fold_info", "candidates")}, ensure_ascii=False)[:1200])


if __name__ == "__main__":
    main()
