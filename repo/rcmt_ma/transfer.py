"""Cross-dataset calibration transfer: SLAKE <-> VQA-RAD official 451.

The calibrator uses domain-agnostic features only (no SLAKE KG strata):
answer format (3), image quality, sequence log-likelihood, cross-arm agreement
and the CLOSED/OPEN type indicator.

Evaluated:
  * in-domain grouped 5-fold OOF AUC (source)
  * direct transfer AUC (score applied unchanged to the target domain)
  * unsupervised quantile alignment AUC
  * +10% target-domain labels (5 seeds, 45 questions each), evaluate on the
    remaining 90% of target questions
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import rankdata

from .calibrate import build_df
from .common import load_json, save_json
from .paths import WORK
from .stats_tests import auc


def _feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["fmt_starts_yn", "fmt_log_nwords", "fmt_hedge", "quality", "logprob_mean", "cross_agree"]
    X = df[cols].copy()
    X["is_closed"] = (df["qtype"].astype(str) == "CLOSED").astype(float)
    # fill any missing (should not happen for both final sets)
    X = X.fillna(X.median(numeric_only=True)).fillna(0.0)
    return X


CONT_COLS = ["fmt_log_nwords", "quality", "logprob_mean"]


def quantile_align(Xs: pd.DataFrame, Xt: pd.DataFrame) -> pd.DataFrame:
    """Map each continuous target feature to the source quantile distribution."""
    Xt2 = Xt.copy()
    grid = np.linspace(0, 1, 101)
    for c in CONT_COLS:
        if c not in Xt.columns:
            continue
        src = np.asarray(Xs[c], dtype=float)
        tgt = np.asarray(Xt[c], dtype=float)
        qs = np.quantile(src, grid)
        r = (rankdata(tgt, method="average") - 0.5) / len(tgt)
        Xt2[c] = np.interp(r, grid, qs)
    return Xt2


def _fit_pred(Xtr, ytr, Xte):
    pipe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    pipe.fit(np.asarray(Xtr, dtype=float), np.asarray(ytr).astype(int))
    return pipe.predict_proba(np.asarray(Xte, dtype=float))[:, 1]


def _oof(X, y, g):
    oof = np.full(len(y), np.nan)
    for tr, va in GroupKFold(n_splits=5).split(X, y, g):
        oof[va] = _fit_pred(X.iloc[tr], y[tr], X.iloc[va])
    return oof


def _few_shot(Xs, ys, Xt, yt, gt, n_seeds=5, frac=0.10):
    """+10% target labels: retrain on 10% target questions, evaluate on remaining 90%."""
    ids = np.unique(gt)
    outs = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        n_take = max(1, int(round(frac * len(ids))))
        take = set(rng.choice(ids, size=n_take, replace=False).tolist())
        m = np.array([g in take for g in gt])
        if m.all() or (~m).all():
            continue
        pt = _fit_pred(Xt[m], yt[m], Xt[~m])
        a_t = auc(yt[~m], pt)
        # source + 10% target
        Xc = pd.concat([Xs, Xt[m]], axis=0); yc = np.concatenate([ys, yt[m]])
        ps = _fit_pred(Xc, yc, Xt[~m])
        a_s = auc(yt[~m], ps)
        outs.append({"seed": seed, "n_target_train_q": n_take, "auc_target_only": float(a_t),
                     "auc_source_plus_target": float(a_s), "n_test_records": int((~m).sum())})
    ta = np.array([o["auc_target_only"] for o in outs]); sa = np.array([o["auc_source_plus_target"] for o in outs])
    return {"seeds": outs, "target_only_mean": float(ta.mean()), "target_only_std": float(ta.std(ddof=0)),
            "source_plus_target_mean": float(sa.mean()), "source_plus_target_std": float(sa.std(ddof=0))}


def run():
    df_s = build_df("slake")
    df_t = build_df("vqarad_official")
    Xs = _feature_frame(df_s); Xt = _feature_frame(df_t)
    ys = df_s["y"].to_numpy(); yt = df_t["y"].to_numpy()
    gs = df_s["id"].to_numpy(); gt = df_t["id"].to_numpy()
    out = {"features": list(Xs.columns), "n_source": int(len(df_s)), "n_target": int(len(df_t))}

    # ---- source in-domain OOF
    oof_s = _oof(Xs, ys, gs)
    out["source_indomain_auc"] = float(auc(ys, oof_s))
    # ---- direct transfer
    p_direct = _fit_pred(Xs, ys, Xt)
    out["direct_transfer_auc"] = float(auc(yt, p_direct))
    # ---- quantile alignment
    Xt_q = quantile_align(Xs, Xt)
    p_q = _fit_pred(Xs, ys, Xt_q)
    out["quantile_transfer_auc"] = float(auc(yt, p_q))
    # ---- target in-domain reference
    oof_t = _oof(Xt, yt, gt)
    out["target_indomain_auc"] = float(auc(yt, oof_t))
    # ---- few shot 10% target
    out["fewshot_10pct"] = _few_shot(Xs, ys, Xt, yt, gt, n_seeds=5, frac=0.10)

    # ================= reverse: VQA-RAD -> SLAKE =================
    oof_t2 = oof_t
    p_rev = _fit_pred(Xt, yt, Xs)
    out["reverse"] = {"source_indomain_auc": float(auc(yt, oof_t2)),
                      "direct_transfer_auc": float(auc(ys, p_rev))}
    Xs_q = quantile_align(Xt, Xs)
    p_rq = _fit_pred(Xt, yt, Xs_q)
    out["reverse"]["quantile_transfer_auc"] = float(auc(ys, p_rq))
    out["reverse"]["fewshot_10pct"] = _few_shot(Xt, yt, Xs, ys, gs, n_seeds=5, frac=0.10)

    save_json(WORK / "transfer.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "fewshot_10pct"}, indent=1)[:2000])
    print("fewshot:", out["fewshot_10pct"]["target_only_mean"], out["fewshot_10pct"]["target_only_std"])
    print("reverse fewshot:", out["reverse"]["fewshot_10pct"]["target_only_mean"], out["reverse"]["fewshot_10pct"]["target_only_std"])
    return out


if __name__ == "__main__":
    run()
