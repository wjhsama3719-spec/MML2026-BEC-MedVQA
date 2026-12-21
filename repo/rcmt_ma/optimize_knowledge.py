"""Try to improve the knowledge-stratification part of BEC.

Question: current joint (continuous scalar) .6991 vs stratified .7044 (+.005)
vs stratified+interaction .7102.  Original reported .664 -> .720 -> .723.
Explore (a) honest scalar mapping (consistent/conflict only vs blind etc),
(b) richer knowledge features from the same KG links, (c) interactions.
All OOF with the same GroupKFold(5) by question id.
"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pandas as pd

from .calibrate import build_df, oof_lr, onehot, design_base
from .common import read_jsonl, save_json
from .paths import AUDIT_DIR, WORK
from .stats_tests import auc, aurc, err_at_coverage


def load_extra(df):
    g = read_jsonl(AUDIT_DIR / "kg_groups_slake.jsonl")
    gm = {(int(r["id"]), r["arm"]): r for r in g}
    out = {k: [] for k in ["q_has_ent", "a_has_ent", "n_q_ent", "n_a_ent", "min_hop", "tier"]}
    for r in df.itertuples(index=False):
        gr = gm[(int(r.id), r.arm)]
        qe = gr.get("question_entities") or []; ae = gr.get("pred_entities") or []
        out["q_has_ent"].append(float(len(qe) > 0)); out["a_has_ent"].append(float(len(ae) > 0))
        out["n_q_ent"].append(len(qe)); out["n_a_ent"].append(len(ae))
        out["min_hop"].append(-1.0 if gr.get("pred_min_hop") is None else float(gr["pred_min_hop"]))
        out["tier"].append(float(gr.get("pred_tier", 0.0)) if gr.get("pred_tier") is not None else 0.0)
    x = pd.DataFrame(out)
    return pd.concat([df.reset_index(drop=True), x.reset_index(drop=True)], axis=1)


def ev(name, X, y, g, res):
    try:
        s = oof_lr(X, y, g)
        res[name] = {"n_features": int(X.shape[1]), "auc": float(auc(y, s)), "aurc": float(aurc(y, s)),
                     "err_at_10": float(err_at_coverage(y, s))}
        print(f"{name:44s} n={X.shape[1]:2d} AUC={res[name]['auc']:.4f} AURC={res[name]['aurc']:.4f} err@10={res[name]['err_at_10']:.4f}", flush=True)
    except Exception as e:
        print("ERR", name, e)


def main():
    df = load_extra(build_df("slake"))
    y = df["y"].to_numpy(); g = df["id"].to_numpy()
    base = design_base(df)                            # fmt x3 + sc + cross + quality
    Xkg = onehot(df, "kg_pred", "kgp")               # six one-hot
    res = {}

    # --- reference: no knowledge at all
    ev("0_base_no_knowledge", base, y, g, res)
    # --- scalar mappings
    s_cur = df["kg_scalar_pred"].to_numpy(dtype=float)   # current (blind -1)
    s_orig = df["kg_pred"].map({"consistent": 1.0, "conflict": -1.0, "missing": 0.0}).fillna(0.0).to_numpy()
    s_binary = (df["kg_pred"] == "consistent").astype(float).to_numpy() - (df["kg_pred"].isin(["conflict", "blind_spot"])).astype(float).to_numpy()
    for nm, s in [("current_map", s_cur), ("orig_map_only_consistent_conflict", s_orig), ("binary_consistent_vs_bad", s_binary)]:
        X = base.copy(); X["kg_scalar"] = s
        ev("1_joint_scalar_" + nm, X, y, g, res)
    # --- one-hot strata (no interaction)
    Xs = pd.concat([base.reset_index(drop=True), Xkg.reset_index(drop=True)], axis=1)
    ev("2_stratified_onehot", Xs, y, g, res)
    # --- interaction with SC (current)
    I = Xkg.mul(df["sc_mode_share"].fillna(0).to_numpy(), axis=0); I.columns = [c + "_x_sc" for c in I.columns]
    ev("3_stratified_plus_group_x_sc", pd.concat([Xs.reset_index(drop=True), I.reset_index(drop=True)], axis=1), y, g, res)
    # --- interactions with all behaviour features
    Is = [I]
    for nm, col in [("fmt_starts", "fmt_starts_yn"), ("fmt_log", "fmt_log_nwords"), ("fmt_hedge", "fmt_hedge"), ("quality", "quality")]:
        I2 = Xkg.mul(df[col].to_numpy(), axis=0); I2.columns = [c + "_x_" + nm for c in I2.columns]; Is.append(I2)
    ev("4_stratified_plus_group_x_allbehav", pd.concat([Xs.reset_index(drop=True)] + [i.reset_index(drop=True) for i in Is], axis=1), y, g, res)
    # --- richer KG-derived numeric features (continuous only, no strata dummies)
    rich = df[["q_has_ent", "a_has_ent", "n_q_ent", "n_a_ent", "min_hop", "tier"]].reset_index(drop=True)
    ev("5_richKG_numeric_continuous", pd.concat([base.reset_index(drop=True), rich], axis=1), y, g, res)
    # --- rich + onehot
    ev("6_richKG_plus_strata", pd.concat([Xs.reset_index(drop=True), rich], axis=1), y, g, res)
    # --- numeric plus categorical flags: q_has/a_has as one-hot = qstate4
    qa = pd.DataFrame({
        "q0a0": ((df.q_has_ent == 0) & (df.a_has_ent == 0)).astype(float),
        "q0a1": ((df.q_has_ent == 0) & (df.a_has_ent == 1)).astype(float),
        "q1a0": ((df.q_has_ent == 1) & (df.a_has_ent == 0)).astype(float),
        "q1a1": ((df.q_has_ent == 1) & (df.a_has_ent == 1)).astype(float),
    })
    hop = pd.DataFrame({"hop0": (df.min_hop == 0).astype(float), "hop1": (df.min_hop == 1).astype(float),
                        "hop2": (df.min_hop == 2).astype(float), "hop_none": (df.min_hop < 0).astype(float),
                        "tier": df.tier.astype(float)})
    ev("7_qa4+hop_features", pd.concat([base.reset_index(drop=True), qa.reset_index(drop=True), hop.reset_index(drop=True)], axis=1), y, g, res)
    # Does knowledge help once content_type is present (optimized direction)?
    ct = onehot(df, "content_type")
    B = pd.concat([base.reset_index(drop=True), ct.reset_index(drop=True)], axis=1)
    ev("8_base+content_type (no knowledge)", B, y, g, res)
    ev("9_base+ct+kg_onehot", pd.concat([B.reset_index(drop=True), Xkg.reset_index(drop=True)], axis=1), y, g, res)
    ev("10_base+ct+kg_onehot+inter", pd.concat([B.reset_index(drop=True), Xkg.reset_index(drop=True), I.reset_index(drop=True)], axis=1), y, g, res)
    ev("11_base+ct+richKG", pd.concat([B.reset_index(drop=True), rich], axis=1), y, g, res)

    save_json(WORK / "optimize_knowledge_results.json", res)
    print("saved")


if __name__ == "__main__":
    main()
