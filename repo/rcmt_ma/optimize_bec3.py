"""Third optimization round: full-feature screening + RF hyperparameter / ensemble."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .calibrate import build_df, oof_lr, onehot, design_base
from .common import save_json
from .optimize_bec import add_features
from .stats_tests import auc, aurc, err_at_coverage


def build_all():
    df = add_features(build_df("slake"))
    y = df["y"].to_numpy(); g = df["id"].to_numpy()
    base = design_base(df)
    Xkg = onehot(df, "kg_pred", "kgp")
    inter = Xkg.mul(df["sc_mode_share"].to_numpy(), axis=0); inter.columns = [c + "_x_sc" for c in inter.columns]
    A = pd.concat([base.reset_index(drop=True), Xkg.reset_index(drop=True), inter.reset_index(drop=True)], axis=1)
    ct = onehot(df, "content_type")
    logp = pd.DataFrame({"logprob_mean": df["logprob_mean"].to_numpy()})
    G = pd.concat([A.reset_index(drop=True), ct.reset_index(drop=True), logp.reset_index(drop=True)], axis=1)
    return df, y, g, G, A, ct


def main():
    df, y, g, G, A, ct = build_all()
    out = {}
    def ev(name, X):
        s = oof_lr(X, y, g)
        out[name] = {"n_features": int(X.shape[1]), "auc": float(auc(y, s)), "aurc": float(aurc(y, s)), "err_at_10": float(err_at_coverage(y, s))}
        print(f"{name:38s} n={X.shape[1]:2d} AUC={out[name]['auc']:.4f} AURC={out[name]['aurc']:.4f} err10={out[name]['err_at_10']:.4f}", flush=True)

    ev("G_base", G)
    extras = {
        "logprob_sum": df[["logprob_sum"]].reset_index(drop=True),
        "n_answer_tokens": df[["n_answer_tokens"]].reset_index(drop=True),
        "fmt_nwords_raw": df[["fmt_nwords"]].reset_index(drop=True),
        "sc_extra": df[["sc_polarity_mode", "sc_n_unique", "sc_entropy", "sc_yes_frac", "sc_no_frac", "sc_phrase_frac"]].reset_index(drop=True),
        "cross_extra": df[["agree_exact", "agree_pol_nonphrase_exact"]].reset_index(drop=True),
        "is_mmedpo": pd.DataFrame({"is_mmedpo": (df["arm"] == "mmedpo").astype(float)}),
    }
    for nm, X in extras.items():
        ev("G+" + nm, pd.concat([G.reset_index(drop=True), X], axis=1))
    allx = pd.concat([G.reset_index(drop=True)] + [v for v in extras.values()], axis=1)
    ev("G+all_extras", allx)
    # logprob_sum/sum+n tokens combined explicitly (likely relevant)
    ev("G+sum+tokens", pd.concat([G.reset_index(drop=True), extras["logprob_sum"], extras["n_answer_tokens"]], axis=1))

    # ---- choose best RF hyperparameters on G
    def oof_rf(name, X, **kw):
        params = dict(n_estimators=500, min_samples_leaf=5, random_state=0, n_jobs=-1)
        params.update(kw)
        Xv = np.asarray(X, float); o = np.zeros(len(y))
        for tr, va in GroupKFold(5).split(Xv, y, g):
            clf = RandomForestClassifier(**params); clf.fit(Xv[tr], y[tr]); o[va] = clf.predict_proba(Xv[va])[:, 1]
        out[name] = {"n_features": int(X.shape[1]), "auc": float(auc(y, o)), "aurc": float(aurc(y, o)), "err_at_10": float(err_at_coverage(y, o))}
        print(f"{name:38s} AUC={out[name]['auc']:.4f} AURC={out[name]['aurc']:.4f} err10={out[name]['err_at_10']:.4f}", flush=True)
        return o
    oof_rf("RF_G_base", G)
    for kw in [dict(n_estimators=800, max_features="sqrt"), dict(n_estimators=500, min_samples_leaf=3),
               dict(n_estimators=500, min_samples_leaf=10), dict(n_estimators=500, max_features=0.5),
               dict(n_estimators=500, min_samples_leaf=2, max_features=0.3), dict(n_estimators=1000, min_samples_leaf=3, max_features=0.5)]:
        nm = "RF_G_" + "_".join(f"{k}={v}" for k, v in kw.items())
        oof_rf(nm, G, **kw)
    # ensemble of RF and logistic (rank-average or prob average)
    from sklearn.pipeline import make_pipeline as mp
    from sklearn.preprocessing import StandardScaler as SS
    oof_lr_g = oof_lr(G, y, g)
    oof_rf0 = np.load(r"D:\MML大作业\work\full\_opt_oof_H_D_logprob_mean.npy") if False else None
    # recompute RF base oof via oof_rf return above? we did not keep variable; do ranking blend with saved file? simple just test blend of logistic and RF from an extra call
    # (we'll skip blend if not available)

    save_json(r"D:\MML大作业\work\full\optimize_bec3_results.json", out)


if __name__ == "__main__":
    main()
