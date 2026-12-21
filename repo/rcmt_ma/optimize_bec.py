"""Optimization experiments on top of the reproduced BEC (CPU only).

No longer chasing the original paper's numbers: using the current data, try
richer feature sets for the same GroupKFold(5) OOF logistic calibration and
report AUC / AURC / err@10.  Reads only existing saved predictions.
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd

from .calibrate import build_df, oof_lr, onehot, design_base, KG_CLASSES
from .common import read_jsonl, save_json, norm_text, polarity, words
from .paths import SC_DIR, AUDIT_DIR, WORK
from .stats_tests import auc, aurc, err_at_coverage


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # ---- extra self-consistency features
    for arm in ["base", "mmedpo"]:
        sc = {int(r["id"]): r for r in read_jsonl(SC_DIR / f"slake_{arm}.jsonl")}
        for i, r in enumerate(df.itertuples(index=False)):
            if r.arm != arm:
                continue
            s = sc.get(int(r.id))
            if s is None:
                continue
            labs = s.get("labels") or []
            polys = s.get("polarity_labels") or []
            c = Counter(labs)
            p = Counter(polys)
            k = max(1, len(labs))
            # mode share among polarity labels (yes/no/phrase)
            df.loc[i, "sc_polarity_mode"] = max(p.values()) / k if p else 0.0
            df.loc[i, "sc_n_unique"] = len(c) / k
            probs = np.array(list(c.values())) / k
            df.loc[i, "sc_entropy"] = float(-(probs * np.log(probs + 1e-12)).sum()) if len(probs) else 0.0
    # ---- cross-model agreement variants
    base_pred = {int(r["id"]): r["pred"] for r in read_jsonl(WORK / "pred/slake_base.jsonl")}
    mm_pred = {int(r["id"]): r["pred"] for r in read_jsonl(WORK / "pred/slake_mmedpo.jsonl")}
    ex, pol_nonphr = [], []
    for r in df.itertuples(index=False):
        i = int(r.id)
        bp, mp = base_pred.get(i, ""), mm_pred.get(i, "")
        ex.append(float(norm_text(bp) == norm_text(mp)))
        pb, pm = polarity(bp), polarity(mp)
        if pb != "phrase" and pm != "phrase":
            pol_nonphr.append(float(pb == pm))
        else:
            pol_nonphr.append(float(norm_text(bp) == norm_text(mp)))
    df["agree_exact"] = ex
    df["agree_pol_nonphrase_exact"] = pol_nonphr
    return df


def main():
    df = build_df("slake")
    df = add_features(df)
    print("df", df.shape, "acc", df.y.mean())
    print("extra sc columns:", [c for c in df.columns if c.startswith("sc_") or c.startswith("agree_")])
    y = df["y"].to_numpy(); g = df["id"].to_numpy()
    base = design_base(df)                                    # fmt*3 + sc + cross + quality
    Xkg = onehot(df, "kg_pred", "kgp")
    inter = Xkg.mul(df["sc_mode_share"].to_numpy(), axis=0)
    inter.columns = [c + "_x_sc" for c in inter.columns]
    A = pd.concat([base.reset_index(drop=True), Xkg.reset_index(drop=True), inter.reset_index(drop=True)], axis=1)

    q = onehot(df, "qtype"); ct = onehot(df, "content_type"); arm = pd.DataFrame({"is_mmedpo": (df["arm"] == "mmedpo").astype(float)})
    logp = pd.DataFrame({"logprob_mean": df["logprob_mean"].to_numpy()})
    scex = df[["sc_polarity_mode", "sc_n_unique", "sc_entropy", "sc_yes_frac", "sc_no_frac", "sc_phrase_frac"]].copy()
    crossx = df[["agree_exact", "agree_pol_nonphrase_exact"]].copy()
    nw = pd.DataFrame({"fmt_nwords_raw": df["fmt_nwords"].to_numpy()})

    variants = {"A_current_BEC": A}
    variants["B_A+qtype"] = pd.concat([A.reset_index(drop=True), q.reset_index(drop=True)], axis=1)
    variants["C_A+content_type"] = pd.concat([A.reset_index(drop=True), ct.reset_index(drop=True)], axis=1)
    variants["D_A+qtype+content_type"] = pd.concat([A.reset_index(drop=True), q.reset_index(drop=True), ct.reset_index(drop=True)], axis=1)
    variants["E_D+is_mmedpo"] = pd.concat([A.reset_index(drop=True), q.reset_index(drop=True), ct.reset_index(drop=True), arm.reset_index(drop=True)], axis=1)
    variants["F_A+logprob_mean"] = pd.concat([A.reset_index(drop=True), logp.reset_index(drop=True)], axis=1)
    variants["G_C+logprob_mean"] = pd.concat([A.reset_index(drop=True), ct.reset_index(drop=True), logp.reset_index(drop=True)], axis=1)
    variants["H_D+logprob_mean"] = pd.concat([A.reset_index(drop=True), q.reset_index(drop=True), ct.reset_index(drop=True), logp.reset_index(drop=True)], axis=1)
    variants["I_A+sc_extra"] = pd.concat([A.reset_index(drop=True), scex.reset_index(drop=True)], axis=1)
    variants["J_A+cross_extra"] = pd.concat([A.reset_index(drop=True), crossx.reset_index(drop=True)], axis=1)
    variants["K_A+fmt_nwords_raw"] = pd.concat([A.reset_index(drop=True), nw.reset_index(drop=True)], axis=1)
    variants["L_H+arm+sc_extra+cross_extra"] = pd.concat([A.reset_index(drop=True), q.reset_index(drop=True), ct.reset_index(drop=True), logp.reset_index(drop=True), arm.reset_index(drop=True), scex.reset_index(drop=True), crossx.reset_index(drop=True)], axis=1)

    res = {}
    for name, X in variants.items():
        try:
            s = oof_lr(X, y, g)
            res[name] = {"n_features": int(X.shape[1]), "auc": float(auc(y, s)), "aurc": float(aurc(y, s)), "err_at_10": float(err_at_coverage(y, s))}
            print(f"{name:36s} n={X.shape[1]:2d} AUC={res[name]['auc']:.4f} AURC={res[name]['aurc']:.4f} err@10={res[name]['err_at_10']:.4f}")
            # save OOF for best references later? store all
            np.save(WORK / f"_opt_oof_{name.replace('+','_').replace(' ','_')}.npy", s)
        except Exception as e:
            print("ERR", name, e)
    save_json(WORK / "optimize_bec_results.json", res)
    # ---- C tuning for the best few
    best = sorted(res, key=lambda k: -res[k]["auc"])[:4]
    ctune = {}
    for name in best:
        X = variants[name]
        ctune[name] = {}
        for C in [0.1, 0.3, 1.0, 3.0, 10.0]:
            s = oof_lr(X, y, g, C=C)
            ctune[name][str(C)] = {"auc": float(auc(y, s)), "aurc": float(aurc(y, s)), "err_at_10": float(err_at_coverage(y, s))}
            print("C-tune", name, C, round(auc(y, s), 4))
    save_json(WORK / "optimize_bec_ctuning.json", ctune)


if __name__ == "__main__":
    main()
