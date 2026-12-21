"""Finalize the optimized BEC model (post-hoc optimization) and write reports/figures.

Optimized model: BEC features + content_type one-hots + logprob_mean + RandomForest.
GroupKFold(5) by question id (same folds as before).
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

from .calibrate import build_df, onehot, design_base
from .common import save_json, write_jsonl, read_jsonl
from .optimize_bec import add_features
from .paths import CALIB_DIR, WORK
from .stats_tests import auc, aurc, err_at_coverage, delong_test, bootstrap_ci_metric


def build_G():
    df = add_features(build_df("slake"))
    y = df["y"].to_numpy(); g = df["id"].to_numpy()
    base = design_base(df)
    Xkg = onehot(df, "kg_pred", "kgp")
    inter = Xkg.mul(df["sc_mode_share"].to_numpy(), axis=0)
    inter.columns = [c + "_x_sc" for c in inter.columns]
    A = pd.concat([base.reset_index(drop=True), Xkg.reset_index(drop=True), inter.reset_index(drop=True)], axis=1)
    ct = onehot(df, "content_type")
    logp = pd.DataFrame({"logprob_mean": df["logprob_mean"].to_numpy()})
    G = pd.concat([A.reset_index(drop=True), ct.reset_index(drop=True), logp.reset_index(drop=True)], axis=1)
    return df, y, g, G


def rf_oof(X, y, g):
    Xv = np.asarray(X, dtype=float); yv = np.asarray(y).astype(int)
    oof = np.zeros(len(yv))
    for tr, va in GroupKFold(n_splits=5).split(Xv, yv, g):
        clf = RandomForestClassifier(n_estimators=500, min_samples_leaf=5, random_state=0, n_jobs=-1)
        clf.fit(Xv[tr], yv[tr])
        oof[va] = clf.predict_proba(Xv[va])[:, 1]
    return oof


def metrics_line(y, s):
    return {"n": int(len(y)), "auc": float(auc(y, s)), "aurc": float(aurc(y, s)),
            "err_at_10": float(err_at_coverage(y, s))}


def main():
    df, y, g, G = build_G()
    oof = rf_oof(G, y, g)
    # save oof scores
    recs = []
    for i, r in df.iterrows():
        recs.append({"id": int(r["id"]), "arm": r["arm"], "qtype": r["qtype"],
                     "content_type": r.get("content_type"), "y": int(r["y"]),
                     "score_optimized": float(oof[i])})
    write_jsonl(CALIB_DIR / "calib_optimized_oof.jsonl", recs)

    # load previous main oof for comparison
    main_oof = read_jsonl(CALIB_DIR / "calib_oof.jsonl")
    m = {k: np.array([r[k] for r in main_oof]) for k in ["score_likelihood", "score_type_prior", "score_format",
                                                         "score_stratified_interaction", "score_joint", "score_stratified"]}
    out = {"model": "RandomForestClassifier(n_estimators=500,min_samples_leaf=5,random_state=0) on G=current BEC features + content_type one-hot + logprob_mean",
           "features": list(G.columns), "n_features": int(G.shape[1]),
           "overall": metrics_line(y, oof)}
    # per arm
    out["by_arm"] = {}
    for arm in ["base", "mmedpo"]:
        mm = df["arm"].to_numpy() == arm
        out["by_arm"][arm] = metrics_line(y[mm], oof[mm])
    for qt in sorted(df["qtype"].unique()):
        mm = df["qtype"].to_numpy() == qt
        out["by_arm"][f"qtype_{qt}"] = metrics_line(y[mm], oof[mm])
    # comparisons
    comp = {}
    for nm, s in m.items():
        comp[nm] = metrics_line(y, s)
        comp[nm]["delong_vs_optimized"] = delong_test(y, oof, s)
    out["compare_with_previous_oof"] = comp
    # per-arm delong vs BEC
    for arm in ["base", "mmedpo"]:
        mm = df["arm"].to_numpy() == arm
        out[f"delong_opt_vs_bec_{arm}"] = delong_test(y[mm], oof[mm], m["score_stratified_interaction"][mm])
    # bootstrap CI for optimized
    out["bootstrap_optimized"] = bootstrap_ci_metric(y, oof, auc, groups=g, n_boot=2000, seed=0)
    save_json(CALIB_DIR / "calib_optimized.json", out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("features",)}, ensure_ascii=False, indent=1)[:5000])
    return out


if __name__ == "__main__":
    main()
