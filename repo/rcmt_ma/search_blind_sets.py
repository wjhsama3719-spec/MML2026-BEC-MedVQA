"""Search over subsets of content types used as 'knowledge-dependent' for blind_spot.

For each subset S of the 10 SLAKE content types (question has no linked entity):
  content_type in S -> blind_spot
  else -> knowledge_free / missing as in the modified rule
Questions with entities -> unchanged no_answer_entity / consistent / conflict.

Evaluate stratified + group x all-behaviour logistic (same OOF folds) for every S,
save top results. NOTE: this is a data-driven post-hoc search, not a semantic
definition.
"""
from __future__ import annotations

import itertools
import json
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .calibrate import build_df, design_base
from .common import read_jsonl, save_json, norm_text
from .paths import AUDIT_DIR, WORK
from .stats_tests import auc, aurc, err_at_coverage


def main():
    df = build_df("slake"); y = df.y.to_numpy(); g = df.id.to_numpy()
    groups = {(int(r["id"]), r["arm"]): r for r in read_jsonl(AUDIT_DIR / "kg_groups_slake.jsonl")}
    base = design_base(df).to_numpy(dtype=float)
    ctypes = sorted(df.content_type.dropna().unique().tolist())
    # record-level state arrays
    ct_arr = df.content_type.to_numpy()
    qno = np.array([len(groups[(int(r.id), r.arm)].get("question_entities") or []) == 0 for r in df.itertuples(index=False)])
    aeno = np.array([len(groups[(int(r.id), r.arm)].get("pred_entities") or []) == 0 for r in df.itertuples(index=False)])
    orig_kg = np.array([groups[(int(r.id), r.arm)]["kg_pred"] for r in df.itertuples(index=False)], dtype=object)
    classes = ["knowledge_free", "no_answer_entity", "missing", "consistent", "conflict", "blind_spot"]
    class_to_i = {c: i for i, c in enumerate(classes)}
    # interaction columns (5 behaviours)
    beh = np.column_stack([df.sc_mode_share.to_numpy(float), df.fmt_starts_yn.to_numpy(float),
                           df.fmt_log_nwords.to_numpy(float), df.fmt_hedge.to_numpy(float), df.quality.to_numpy(float)])
    folds = list(GroupKFold(5).split(base, y, g))

    def labels_for(Sset):
        lab = np.empty(len(df), dtype=int)
        for i in range(len(df)):
            if qno[i]:
                if ct_arr[i] in Sset: lab[i] = class_to_i["blind_spot"]
                elif aeno[i]: lab[i] = class_to_i["knowledge_free"]
                else: lab[i] = class_to_i["missing"]
            elif aeno[i]: lab[i] = class_to_i["no_answer_entity"]
            else: lab[i] = class_to_i[orig_kg[i]]
        return lab

    def oof_auc(lab):
        K = np.zeros((len(df), 6)); K[np.arange(len(df)), lab] = 1.0
        X = np.column_stack([base, K] + [K * beh[:, j:j + 1] for j in range(5)])
        o = np.zeros(len(df))
        for tr, va in folds:
            pipe = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
            pipe.fit(X[tr], y[tr]); o[va] = pipe.predict_proba(X[va])[:, 1]
        return float(auc(y, o)), float(aurc(y, o)), float(err_at_coverage(y, o))

    t0 = time.time(); results = []
    for r in range(1, len(ctypes) + 1):
        for comb in itertools.combinations(ctypes, r):
            S = set(comb); lab = labels_for(S)
            a, ar, er = oof_auc(lab)
            results.append({"S": list(comb), "n_blind": int((lab == class_to_i["blind_spot"]).sum()),
                            "auc": a, "aurc": ar, "err_at_10": er})
            if len(results) % 50 == 0:
                best = max(results, key=lambda x: x["auc"])
                print(f"[{len(results)}] elapsed {time.time()-t0:.0f}s best {best['auc']:.4f} {best['S']}", flush=True)
        print("size", r, "done", time.time() - t0, flush=True)
    results.sort(key=lambda x: -x["auc"])
    save_json(WORK / "search_blind_sets_results.json", {"n_subsets": len(results), "top20": results[:20],
                                                        "all": results})
    for x in results[:20]:
        print(round(x["auc"], 4), x["n_blind"], x["S"])


if __name__ == "__main__":
    main()
