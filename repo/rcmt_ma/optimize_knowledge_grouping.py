"""Modified (optimized) knowledge-dependent group definition.

Original/current implementation: blind_spot only when content_type == 'KG'.
Optimization: treat Organ / Abnormality / Position question types as also
'knowledge-dependent' (they ask anatomy, pathology, localisation which need
medical knowledge).  If the question links no KG entity and content_type is in
this set -> blind_spot.

Writes work/full/optimize_grouping_results.json
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from .calibrate import build_df, oof_lr, onehot, design_base
from .common import read_jsonl, save_json
from .paths import AUDIT_DIR, WORK
from .stats_tests import auc, aurc, err_at_coverage


def alt_labels(df, groups, S):
    out = []
    for r in df.itertuples(index=False):
        q = groups[(int(r.id), r.arm)]
        qe = q.get("question_entities") or []
        ae = q.get("pred_entities") or []
        if not qe:
            if r.content_type in S:
                out.append("blind_spot")
            elif ae:
                out.append("missing")
            else:
                out.append("knowledge_free")
        elif not ae:
            out.append("no_answer_entity")
        else:
            out.append(q["kg_pred"])
    return pd.Series(out)


def run(S, df, groups, y, g, base):
    lab = alt_labels(df, groups, S)
    d = df.assign(kga=lab)
    K = onehot(d, "kga", "kg")
    sc = ((d.kga == "consistent").astype(float) - d.kga.isin(["conflict", "blind_spot"]).astype(float)).to_numpy()
    joint = pd.concat([base.reset_index(drop=True), pd.DataFrame({"kgs": sc})], axis=1)
    st = pd.concat([base.reset_index(drop=True), K.reset_index(drop=True)], axis=1)
    I = K.mul(d.sc_mode_share.to_numpy(), axis=0); I.columns = [c + "_xsc" for c in I.columns]
    parts = [I]
    for nm, col in [("fmt_starts", "fmt_starts_yn"), ("fmt_log", "fmt_log_nwords"), ("fmt_hedge", "fmt_hedge"), ("quality", "quality")]:
        I2 = K.mul(d[col].to_numpy(), axis=0); I2.columns = [c + "_x_" + nm for c in I2.columns]; parts.append(I2)
    si = pd.concat([st.reset_index(drop=True), I.reset_index(drop=True)], axis=1)
    sall = pd.concat([st.reset_index(drop=True)] + [p.reset_index(drop=True) for p in parts], axis=1)
    out = {"S": sorted(S), "blind_n": int((lab == "blind_spot").sum()),
           "blind_acc": float(y[(lab == "blind_spot").to_numpy()].mean())}
    for nm, X in [("joint", joint), ("stratified", st), ("stratified_plus_sc", si), ("stratified_plus_all", sall)]:
        s = oof_lr(X, y, g)
        out[nm] = {"auc": float(auc(y, s)), "aurc": float(aurc(y, s)), "err_at_10": float(err_at_coverage(y, s))}
    return out


def main():
    df = build_df("slake"); y = df.y.to_numpy(); g = df.id.to_numpy(); base = design_base(df)
    groups = {(int(r["id"]), r["arm"]): r for r in read_jsonl(AUDIT_DIR / "kg_groups_slake.jsonl")}
    out = {"original_rule_KG_only": "current reproduced grouping (see calib_main.json)",
           "variants": {}}
    for name, S in {"KG+Organ+Abnormality": {"KG", "Organ", "Abnormality"},
                    "KG+Organ+Abnormality+Position": {"KG", "Organ", "Abnormality", "Position"}}.items():
        out["variants"][name] = run(S, df, groups, y, g, base)
        print(name, json.dumps(out["variants"][name], ensure_ascii=False))
    save_json(WORK / "optimize_grouping_results.json", out)


if __name__ == "__main__":
    main()
