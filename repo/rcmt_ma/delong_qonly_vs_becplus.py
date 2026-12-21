"""DeLong test + paired (question-clustered) bootstrap CI:
   BEC+ RF 40-d (.8498) vs question-only RF + q_nwords (.8140).

Recomputes the question-only OOF exactly as question_only_baseline.py
(same 5-fold GroupKFold by question id), saves it, then compares the two OOF
score vectors on the same 2,122 records.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

from .calibrate import build_df, onehot
from .common import read_jsonl, save_json, write_jsonl
from .dataset_io import load_questions
from .paths import CALIB_DIR, WORK
from .stats_tests import auc, aurc, err_at_coverage, delong_test


def main():
    df = build_df("slake"); y = df.y.to_numpy(); g = df.id.to_numpy()
    qs = {int(r["id"]): r for r in load_questions("slake")}
    df = df.copy()
    df["location"] = [qs[int(i)].get("location") for i in df.id]
    df["modality"] = [qs[int(i)].get("modality") for i in df.id]
    qtype = onehot(df, "qtype"); ct = onehot(df, "content_type")
    loc = onehot(df, "location"); mod = onehot(df, "modality")
    df["q_nwords"] = df["question"].str.split().str.len().astype(float)
    X = pd.concat([qtype.reset_index(drop=True), ct.reset_index(drop=True),
                   loc.reset_index(drop=True), mod.reset_index(drop=True),
                   df[["q_nwords"]].reset_index(drop=True)], axis=1)
    Xv = np.asarray(X, float)
    s_q = np.zeros(len(y))
    for tr, va in GroupKFold(5).split(Xv, y, g):
        clf = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, max_features=0.3,
                                     random_state=0, n_jobs=-1)
        clf.fit(Xv[tr], y[tr]); s_q[va] = clf.predict_proba(Xv[va])[:, 1]
    # BEC+ OOF
    bec = pd.read_json(CALIB_DIR / "calib_optimized4_oof.jsonl", lines=True)
    # align by (id, arm); df order is expected same, check
    bmap = {(int(r.id), r.arm): float(r.score_optimized4) for r in bec.itertuples(index=False)}
    s_b = np.array([bmap[(int(i), a)] for i, a in zip(df.id, df.arm)])
    y_b = np.array([1 if bool(r.y) else 0 for r in bec.itertuples(index=False)])
    assert np.array_equal(y_b, y.astype(int)), (y_b.sum(), y.sum())

    write_jsonl(CALIB_DIR / "question_only_qwords_oof.jsonl",
                [{"id": int(df.id.iloc[i]), "arm": df.arm.iloc[i], "qtype": df.qtype.iloc[i],
                  "y": int(y[i]), "score_qonly": float(s_q[i])} for i in range(len(df))])

    dl = delong_test(y, s_b, s_q)
    # paired bootstrap by question id (same resampled questions for both scores)
    rng = np.random.default_rng(20261221)
    uniq = np.unique(g); gidx = {gg: np.where(g == gg)[0] for gg in uniq}
    dif = []; bs = []
    for _ in range(5000):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([gidx[gg] for gg in pick])
        a = roc_auc_score(y[idx], s_b[idx]); b = roc_auc_score(y[idx], s_q[idx])
        dif.append(a - b); bs.append((a, b))
    dif = np.array(dif)
    ci = np.percentile(dif, [2.5, 97.5])
    # one-sided bootstrap p for H0: delta<=0 = P(delta_boot<=0)
    p_boot_le = float((dif <= 0).mean())
    out = {
        "comparison": "BEC+ RF (40d) vs question-only RF + q_nwords",
        "n": int(len(y)),
        "becplus_auc": float(auc(y, s_b)), "qonly_auc": float(auc(y, s_q)),
        "becplus_aurc": float(aurc(y, s_b)), "qonly_aurc": float(aurc(y, s_q)),
        "becplus_err10": float(err_at_coverage(y, s_b)), "qonly_err10": float(err_at_coverage(y, s_q)),
        "delong": dl,
        "paired_bootstrap_delta_auc": {
            "n_boot": 5000, "seed": 20261221, "unit": "question id (both arms of a question resampled together)",
            "mean": float(dif.mean()), "ci_lo": float(ci[0]), "ci_hi": float(ci[1]),
            "p_one_sided_delta_le_0": p_boot_le,
            "becplus_boot_mean": float(np.mean([x[0] for x in bs])),
            "qonly_boot_mean": float(np.mean([x[1] for x in bs])),
        },
    }
    save_json(WORK / "delong_becplus_vs_qonly.json", out)
    print(out)


if __name__ == "__main__":
    main()
