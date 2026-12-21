"""Finalize the optimized 'knowledge stratification' BEC variant.

Best knowledge-stratification setting found in optimize_knowledge.py:
  base behaviour features
  + six knowledge-group one-hots
  + group x (sc_mode_share, fmt_starts_yn, fmt_log_nwords, fmt_hedge, quality)
  logistic C=1.0, GroupKFold(5) by qid  ->  OOF AUC .7291
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .calibrate import oof_lr, onehot, design_base
from .common import read_jsonl, save_json, write_jsonl
from .optimize_knowledge import load_extra
from .paths import CALIB_DIR, WORK
from .stats_tests import auc, aurc, err_at_coverage, delong_test, bootstrap_ci_metric


def metrics(y, s):
    return {"n": int(len(y)), "auc": float(auc(y, s)), "aurc": float(aurc(y, s)),
            "err_at_10": float(err_at_coverage(y, s))}


def main():
    df = load_extra(__import__("rcmt_ma.calibrate", fromlist=["build_df"]).build_df("slake"))
    y = df["y"].to_numpy(); g = df["id"].to_numpy()
    base = design_base(df)
    Xkg = onehot(df, "kg_pred", "kgp")
    Xs = pd.concat([base.reset_index(drop=True), Xkg.reset_index(drop=True)], axis=1)
    parts = []
    I = Xkg.mul(df["sc_mode_share"].fillna(0).to_numpy(), axis=0); I.columns = [c + "_x_sc" for c in I.columns]; parts.append(I)
    for nm, col in [("fmt_starts", "fmt_starts_yn"), ("fmt_log", "fmt_log_nwords"), ("fmt_hedge", "fmt_hedge"), ("quality", "quality")]:
        I2 = Xkg.mul(df[col].to_numpy(), axis=0); I2.columns = [c + "_x_" + nm for c in I2.columns]; parts.append(I2)
    X = pd.concat([Xs.reset_index(drop=True)] + [i.reset_index(drop=True) for i in parts], axis=1)
    s = oof_lr(X, y, g)
    write_jsonl(CALIB_DIR / "calib_optimized_knowledge_oof.jsonl",
                [{"id": int(df.iloc[i]["id"]), "arm": df.iloc[i]["arm"], "qtype": df.iloc[i]["qtype"],
                  "y": int(y[i]), "score": float(s[i])} for i in range(len(df))])
    main = read_jsonl(CALIB_DIR / "calib_oof.jsonl")
    mo = {k: np.array([r[k] for r in main]) for k in ["score_joint", "score_stratified", "score_stratified_interaction", "score_likelihood"]}
    out = {"model": "Logistic C=1.0 on design_base + kg one-hot + kg x all behaviour features",
           "n_features": int(X.shape[1]), "features": list(X.columns),
           "overall": metrics(y, s),
           "by_arm": {a: metrics(y[df["arm"].to_numpy() == a], s[df["arm"].to_numpy() == a]) for a in ["base", "mmedpo"]},
           "by_qtype": {q: metrics(y[df["qtype"].to_numpy() == q], s[df["qtype"].to_numpy() == q]) for q in ["CLOSED", "OPEN"]},
           "delong_vs_joint": delong_test(y, s, mo["score_joint"]),
           "delong_vs_stratified": delong_test(y, s, mo["score_stratified"]),
           "delong_vs_bec_sc_only": delong_test(y, s, mo["score_stratified_interaction"]),
           "bootstrap": bootstrap_ci_metric(y, s, auc, groups=g, n_boot=2000, seed=0)}
    save_json(CALIB_DIR / "calib_optimized_knowledge.json", out)
    print("overall", out["overall"])
    print("by_arm", out["by_arm"])
    print("delong vs joint", out["delong_vs_joint"])
    print("delong vs BEC(sc only)", out["delong_vs_bec_sc_only"])
    print("bootstrap", out["bootstrap"])


if __name__ == "__main__":
    main()
