"""Second round of BEC optimization experiments: interactions + non-linear models."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .calibrate import build_df, oof_lr, onehot, design_base
from .common import save_json
from .stats_tests import auc, aurc, err_at_coverage
from .optimize_bec import add_features


def make():
    df = add_features(build_df("slake"))
    y = df["y"].to_numpy(); g = df["id"].to_numpy()
    base = design_base(df)
    Xkg = onehot(df, "kg_pred", "kgp")
    inter = Xkg.mul(df["sc_mode_share"].to_numpy(), axis=0)
    inter.columns = [c + "_x_sc" for c in inter.columns]
    A = pd.concat([base.reset_index(drop=True), Xkg.reset_index(drop=True), inter.reset_index(drop=True)], axis=1)
    ct = onehot(df, "content_type"); q = onehot(df, "qtype")
    logp = pd.DataFrame({"logprob_mean": df["logprob_mean"].to_numpy()})
    G = pd.concat([A.reset_index(drop=True), ct.reset_index(drop=True), logp.reset_index(drop=True)], axis=1)
    return df, y, g, A, ct, q, logp, G


def main():
    df, y, g, A, ct, q, logp, G = make()
    res = {}

    def ev(name, X):
        try:
            s = oof_lr(X, y, g)
            res[name] = {"n_features": int(X.shape[1]), "auc": float(auc(y, s)), "aurc": float(aurc(y, s)), "err_at_10": float(err_at_coverage(y, s))}
            print(f"{name:42s} n={X.shape[1]:2d} AUC={res[name]['auc']:.4f} AURC={res[name]['aurc']:.4f} err@10={res[name]['err_at_10']:.4f}", flush=True)
        except Exception as e:
            print("ERR", name, e)

    ev("G_Abase+ctype+logprob", G)
    for nm, col in [("sc", "sc_mode_share"), ("fmtyn", "fmt_starts_yn"), ("fmtlogn", "fmt_log_nwords"),
                    ("quality", "quality"), ("hedge", "fmt_hedge")]:
        I = ct.mul(df[col].to_numpy(), axis=0); I.columns = [c + "_x_" + nm for c in I.columns]
        ev(f"G+ct_x_{nm}", pd.concat([G.reset_index(drop=True), I.reset_index(drop=True)], axis=1))
    # all ct interactions together
    Is = []
    for nm, col in [("sc", "sc_mode_share"), ("fmtyn", "fmt_starts_yn"), ("fmtlogn", "fmt_log_nwords"), ("quality", "quality"), ("hedge", "fmt_hedge")]:
        I = ct.mul(df[col].to_numpy(), axis=0); I.columns = [c + "_x_" + nm for c in I.columns]; Is.append(I)
    ev("G+ct_x_all5", pd.concat([G.reset_index(drop=True)] + [i.reset_index(drop=True) for i in Is], axis=1))
    ev("G+qtype", pd.concat([G.reset_index(drop=True), q.reset_index(drop=True)], axis=1))
    I = q.mul(df["sc_mode_share"].to_numpy(), axis=0); I.columns = [c + "_x_sc" for c in I.columns]
    ev("G+qtype_x_sc", pd.concat([G.reset_index(drop=True), I.reset_index(drop=True)], axis=1))
    # arm
    arm = pd.DataFrame({"is_mmedpo": (df["arm"] == "mmedpo").astype(float)})
    ev("G+arm", pd.concat([G.reset_index(drop=True), arm.reset_index(drop=True)], axis=1))

    # non-linear models on same features G
    from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier, RandomForestClassifier, GradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def oof_model(name, make_clf):
        o = np.zeros(len(y))
        for tr, va in GroupKFold(n_splits=5).split(G, y, g):
            clf = make_clf()
            clf.fit(G.to_numpy()[tr], y[tr])
            o[va] = clf.predict_proba(G.to_numpy()[va])[:, 1]
        res[name] = {"n_features": int(G.shape[1]), "auc": float(auc(y, o)), "aurc": float(aurc(y, o)), "err_at_10": float(err_at_coverage(y, o))}
        print(f"{name:42s} AUC={res[name]['auc']:.4f} AURC={res[name]['aurc']:.4f} err@10={res[name]['err_at_10']:.4f}", flush=True)

    oof_model("HistGB_G", lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0))
    oof_model("HistGB_G_l16", lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=2.0, random_state=1))
    oof_model("ExtraTrees_G", lambda: ExtraTreesClassifier(n_estimators=500, min_samples_leaf=5, random_state=0, n_jobs=-1))
    oof_model("RandomForest_G", lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=5, random_state=0, n_jobs=-1))
    oof_model("GradientBoosting_G", lambda: GradientBoostingClassifier(n_estimators=200, learning_rate=0.03, max_depth=2, random_state=0))
    save_json(r"D:\MML大作业\work\full\optimize_bec2_results.json", res)


if __name__ == "__main__":
    main()
