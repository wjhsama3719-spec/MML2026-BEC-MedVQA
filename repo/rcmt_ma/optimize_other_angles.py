"""Optimize beyond the six-class definition: other feature / model angles."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import PolynomialFeatures

from .calibrate import build_df, oof_lr, onehot, design_base
from .common import read_jsonl, save_json
from .paths import AUDIT_DIR, WORK
from .stats_tests import auc, aurc, err_at_coverage
from .optimize_knowledge_grouping import alt_labels


def main():
    df = build_df("slake"); y = df.y.to_numpy(); g = df.id.to_numpy()
    groups = {(int(r["id"]), r["arm"]): r for r in read_jsonl(AUDIT_DIR / "kg_groups_slake.jsonl")}
    S = {"KG", "Organ", "Abnormality", "Position"}
    lab = alt_labels(df, groups, S)
    d = df.assign(kga=lab)
    base = design_base(df)
    K = onehot(d, "kga", "kg")
    I = K.mul(d.sc_mode_share.to_numpy(), axis=0); I.columns = [c + "_xsc" for c in I.columns]
    parts = [I]
    for nm, col in [("fmt_starts", "fmt_starts_yn"), ("fmt_log", "fmt_log_nwords"), ("fmt_hedge", "fmt_hedge"), ("quality", "quality")]:
        I2 = K.mul(d[col].to_numpy(), axis=0); I2.columns = [c + "_x_" + nm for c in I2.columns]; parts.append(I2)
    Xmod = pd.concat([base.reset_index(drop=True), K.reset_index(drop=True)] + [p.reset_index(drop=True) for p in parts], axis=1)
    res = {}

    def ev(name, X, rf=False):
        X = X.reset_index(drop=True)
        if not rf:
            s = oof_lr(X, y, g)
        else:
            Xv = np.asarray(X, float); s = np.zeros(len(y))
            for tr, va in GroupKFold(5).split(Xv, y, g):
                clf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, max_features=0.3, random_state=0, n_jobs=-1)
                clf.fit(Xv[tr], y[tr]); s[va] = clf.predict_proba(Xv[va])[:, 1]
        res[name] = {"n": int(X.shape[1]), "auc": float(auc(y, s)), "aurc": float(aurc(y, s)), "err_at_10": float(err_at_coverage(y, s))}
        print(f"{name:40s} n={X.shape[1]:3d} AUC={res[name]['auc']:.4f} AURC={res[name]['aurc']:.4f} err10={res[name]['err_at_10']:.4f}", flush=True)

    ev("main_modified_rule_logistic", Xmod)
    # behaviour x behaviour polynomial (degree 2, no bias) on the six base behaviour features
    poly = PolynomialFeatures(degree=2, include_bias=False)
    P = pd.DataFrame(poly.fit_transform(base), columns=poly.get_feature_names_out(base.columns))
    ev("+behaviour_poly2", pd.concat([Xmod.reset_index(drop=True), P.reset_index(drop=True)], axis=1))
    # arm indicators and arm x behaviour
    arm = pd.get_dummies(df.arm, prefix="arm").astype(float)
    armI = pd.DataFrame({f"arm_{c}_x_{b}": (df.arm == c).to_numpy() * df[b].to_numpy() for c in ["base", "mmedpo"] for b in base.columns})
    ev("+arm_and_arm_x_behaviour", pd.concat([Xmod.reset_index(drop=True), arm.reset_index(drop=True), armI.reset_index(drop=True)], axis=1))
    # simple text features
    qlen = df["question"].str.split().str.len().astype(float)
    qtxt = pd.DataFrame({"q_nwords": qlen, "q_nchar": df["question"].str.len().astype(float)})
    ev("+question_text_len", pd.concat([Xmod.reset_index(drop=True), qtxt.reset_index(drop=True)], axis=1))
    # raw image quality components + logs
    img = df[["contrast", "sharpness"]].reset_index(drop=True)
    ev("+raw_image_contrast_sharpness", pd.concat([Xmod.reset_index(drop=True), img], axis=1))
    # likelihood extras
    ev("+logprob_sum_and_ntokens", pd.concat([Xmod.reset_index(drop=True), df[["logprob_sum", "n_answer_tokens"]].reset_index(drop=True)], axis=1))
    # model change: RF on same Xmod and on Xmod+poly
    ev("RF_on_main_modified_rule", Xmod, rf=True)
    ev("RF_on_+poly", pd.concat([Xmod.reset_index(drop=True), P.reset_index(drop=True)], axis=1), rf=True)
    save_json(WORK / "optimize_other_angles_results.json", res)


if __name__ == "__main__":
    main()
