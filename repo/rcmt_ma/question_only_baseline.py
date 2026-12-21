"""Question-only baseline: how much correctness signal comes from question-side metadata alone?"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

from .calibrate import build_df, oof_lr, onehot
from .common import read_jsonl, save_json
from .dataset_io import load_questions
from .paths import WORK
from .stats_tests import auc, aurc, err_at_coverage


def main():
    df = build_df("slake"); y = df.y.to_numpy(); g = df.id.to_numpy()
    qs = {int(r["id"]): r for r in load_questions("slake")}
    df = df.copy()
    df["location"] = [qs[int(i)].get("location") for i in df.id]
    df["modality"] = [qs[int(i)].get("modality") for i in df.id]
    res = {}

    def ev(name, X, model="lr"):
        X = X.reset_index(drop=True)
        if model == "lr":
            s = oof_lr(X, y, g)
        else:
            Xv = np.asarray(X, float); s = np.zeros(len(y))
            for tr, va in GroupKFold(5).split(Xv, y, g):
                clf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, max_features=0.3, random_state=0, n_jobs=-1)
                clf.fit(Xv[tr], y[tr]); s[va] = clf.predict_proba(Xv[va])[:, 1]
        res[name] = {"n_features": int(X.shape[1]), "auc": float(auc(y, s)), "aurc": float(aurc(y, s)), "err_at_10": float(err_at_coverage(y, s))}
        print(f"{name:36s} n={X.shape[1]:2d} AUC={res[name]['auc']:.4f} AURC={res[name]['aurc']:.4f} err10={res[name]['err_at_10']:.4f}", flush=True)

    qtype = onehot(df, "qtype"); ct = onehot(df, "content_type"); loc = onehot(df, "location"); mod = onehot(df, "modality")
    ev("qtype only (answer_type)", qtype)
    ev("content_type only", ct)
    ev("content_type+qtype", pd.concat([ct.reset_index(drop=True), qtype.reset_index(drop=True)], axis=1))
    ev("location only", loc)
    ev("modality only", mod)
    ev("location+modality", pd.concat([loc.reset_index(drop=True), mod.reset_index(drop=True)], axis=1))
    ev("content_type+location+modality", pd.concat([ct.reset_index(drop=True), loc.reset_index(drop=True), mod.reset_index(drop=True)], axis=1))
    allq = pd.concat([qtype.reset_index(drop=True), ct.reset_index(drop=True), loc.reset_index(drop=True), mod.reset_index(drop=True)], axis=1)
    ev("question-only all (qtype+ct+loc+mod)", allq)
    ev("question-only all RF", allq, "rf")
    # add simple text length
    df["q_nwords"] = df["question"].str.split().str.len().astype(float)
    allq2 = pd.concat([allq.reset_index(drop=True), df[["q_nwords"]].reset_index(drop=True)], axis=1)
    ev("question-only all + q_nwords", allq2)
    ev("question-only all RF + q_nwords", allq2, "rf")
    save_json(WORK / "question_only_baseline_results.json", res)


if __name__ == "__main__":
    main()
