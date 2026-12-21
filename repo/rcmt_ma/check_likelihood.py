"""Post-hoc checks requested after Stage 08 (likelihood definition / length confound / err@10).

Reads only existing work/full files, writes work/full/checks_stage08.json.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .stats_tests import auc, aurc, err_at_coverage
from .common import words

BASE = r"D:\MML大作业\work\full"


def load():
    P, L = {}, {}
    for arm in ["base", "mmedpo"]:
        for line in open(fr"{BASE}\pred\slake_{arm}.jsonl", encoding="utf-8"):
            r = json.loads(line); P[(arm, int(r["id"]))] = r
        for line in open(fr"{BASE}\logprob\slake_{arm}.jsonl", encoding="utf-8"):
            r = json.loads(line); L[(arm, int(r["id"]))] = r
    keys = list(P)
    y = np.array([int(bool(P[k]["correct"])) for k in keys])
    S = np.array([L[k]["logprob_sum"] for k in keys])
    M = np.array([L[k]["logprob_mean"] for k in keys])
    N = np.array([L[k]["n_answer_tokens"] for k in keys])
    W = np.array([len(words(P[k]["pred"])) for k in keys])
    C = np.array([len(P[k]["pred"]) for k in keys])
    T = np.array([P[k]["qtype"] for k in keys])
    arms = np.array([k[0] for k in keys])
    return keys, y, S, M, N, W, C, T, arms, P, L


def a(y, s):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def group_aucs(y, s, groups):
    """unweighted mean and n-weighted mean of within-group AUC."""
    vals = []
    for g in np.unique(groups):
        m = groups == g
        if m.sum() >= 2 and len(np.unique(y[m])) == 2:
            vals.append((len(y[m]), a(y[m], s[m])))
    if not vals:
        return None
    wsum = sum(n for n, _ in vals)
    return {"n_groups": len(vals), "weighted_auc": float(sum(n * v for n, v in vals) / wsum),
            "unweighted_auc": float(np.mean([v for _, v in vals])),
            "groups": [{"n": int(n), "auc": float(v)} for n, v in vals]}


def main():
    keys, y, S, M, N, W, C, T, arms, P, L = load()
    out = {"n": int(len(y)), "acc": float(y.mean()), "overall_error": float(1 - y.mean())}
    # ---------- (1) -L logistic ----------
    out["length_auc"] = {
        "auc_minus_n_answer_tokens": a(y, -N.astype(float)),
        "auc_n_answer_tokens": a(y, N.astype(float)),
        "auc_minus_word_count": a(y, -W.astype(float)),
        "auc_minus_char_count": a(y, -C.astype(float)),
        "auc_sum": a(y, S), "auc_mean": a(y, M),
    }
    # correlations
    out["corr"] = {"pearson_sum_L": float(np.corrcoef(S, N)[0, 1]),
                   "spearman_sum_L": float(__import__("scipy.stats", fromlist=["spearmanr"]).spearmanr(S, N).statistic),
                   "pearson_mean_L": float(np.corrcoef(M, N)[0, 1])}
    # ---------- (2) by qtype ----------
    bytype = {}
    for qt in sorted(set(T)):
        m = T == qt
        bytype[qt] = {"n": int(m.sum()), "acc": float(y[m].mean()),
                      "auc_sum": a(y[m], S[m]), "auc_mean": a(y[m], M[m]),
                      "auc_minus_L": a(y[m], -N[m].astype(float)),
                      "aurc_mean": float(aurc(y[m], M[m])), "err10_mean": float(err_at_coverage(y[m], M[m])),
                      "aurc_sum": float(aurc(y[m], S[m])), "err10_sum": float(err_at_coverage(y[m], S[m]))}
    out["by_type"] = bytype
    # per arm + type
    byarm = {}
    for arm in ["base", "mmedpo"]:
        m = arms == arm
        byarm[arm] = {"n": int(m.sum()), "acc": float(y[m].mean()),
                      "auc_sum": a(y[m], S[m]), "auc_mean": a(y[m], M[m]),
                      "auc_minus_L": a(y[m], -N[m].astype(float)),
                      "aurc_mean": float(aurc(y[m], M[m])), "err10_mean": float(err_at_coverage(y[m], M[m])),
                      "aurc_sum": float(aurc(y[m], S[m])), "err10_sum": float(err_at_coverage(y[m], S[m]))}
        for qt in sorted(set(T)):
            mm = m & (T == qt)
            byarm[arm][qt] = {"n": int(mm.sum()), "auc_sum": a(y[mm], S[mm]), "auc_mean": a(y[mm], M[mm]),
                               "auc_minus_L": a(y[mm], -N[mm].astype(float))}
    out["by_arm"] = byarm
    # ---------- (3) sum AUC within fixed token-length strata ----------
    strata = {}
    for qt in ["ALL", "CLOSED", "OPEN"]:
        m = (T == qt) if qt != "ALL" else np.ones(len(y), dtype=bool)
        ga = group_aucs(y[m], S[m], N[m])
        strata[qt] = ga
    out["sum_auc_within_token_length"] = strata
    # coarse length bins (e.g. quintile within each qtype) for readability
    bins = {}
    for qt in ["CLOSED", "OPEN"]:
        m = T == qt
        yy = y[m]; ss = S[m]; nn = N[m]
        qs = np.quantile(nn, [0, .2, .4, .6, .8, 1.0])
        rows = []
        for i in range(5):
            lo, hi = qs[i], qs[i + 1]
            mm = (nn >= lo) & (nn <= hi) if i == 4 else (nn >= lo) & (nn < hi)
            if mm.sum() >= 5 and len(np.unique(yy[mm])) == 2:
                rows.append({"bin": [float(lo), float(hi)], "n": int(mm.sum()), "auc_sum": a(yy[mm], ss[mm]),
                             "auc_mean": a(yy[mm], ((M[m])[mm])), "acc": float(yy[mm].mean())})
        bins[qt] = rows
    out["sum_auc_by_length_quintile"] = bins
    # logistic regression coefficient check: y ~ sum + L  and y ~ mean + L (standardized)
    def logit_check(s):
        from sklearn.preprocessing import StandardScaler
        X = np.column_stack([s, N.astype(float)])
        sc = StandardScaler().fit(X); Xs = sc.transform(X)
        lr = LogisticRegression(max_iter=2000).fit(Xs, y)
        return {"coef_score_std": float(lr.coef_[0, 0]), "coef_L_std": float(lr.coef_[0, 1]),
                "intercept": float(lr.intercept_[0])}
    out["logit_with_length_control"] = {"sum": logit_check(S), "mean": logit_check(M)}
    # ---------- (4) err@10 / composition / ties for mean and sum ----------
    def top10(s):
        k = max(1, int(round(0.10 * len(s))))
        order = np.argsort(-s, kind="stable")[:k]
        thr = s[order[-1]]
        return {"k": k, "err": float(1 - y[order].mean()), "acc": float(y[order].mean()),
                "threshold": float(thr),
                "n_tied_at_threshold": int(np.sum(s == thr)),
                "type_counts": dict(Counter(T[order].tolist())),
                "by_type_err": {qt: float(1 - y[order[T[order] == qt]].mean()) for qt in set(T[order].tolist())},
                "by_type_n": {qt: int(np.sum(T[order] == qt)) for qt in set(T[order].tolist())},
                "n_unique_scores": int(len(np.unique(s))),
                "n_duplicated_score_values": int(len(s) - len(np.unique(s)))}
    out["top10_mean"] = top10(M); out["top10_sum"] = top10(S)
    out["by_type_overall"] = {qt: {"n": int(np.sum(T == qt)), "acc": float(y[T == qt].mean()),
                                    "err": float(1 - y[T == qt].mean())} for qt in sorted(set(T))}
    # tie perturbation: random tie-breaking among equal scores around top10 boundary
    rng = np.random.default_rng(0); errs = []
    for _ in range(500):
        jitter = rng.random(len(M)) * 1e-12
        s2 = M + jitter
        order = np.argsort(-s2, kind="stable")[: out["top10_mean"]["k"]]
        errs.append(1 - y[order].mean())
    out["tie_random_break_err10_mean_range"] = [float(min(errs)), float(max(errs))]
    # compare top10 by type-specific cutoff: per-type top10%
    pertype = {}
    for qt in sorted(set(T)):
        m = T == qt; s = M[m]; yy = y[m]; k = max(1, int(round(.1 * len(yy)))); o = np.argsort(-s, kind="stable")[:k]
        pertype[qt] = {"n": int(len(yy)), "k": k, "err_top10_within_type": float(1 - yy[o].mean())}
    out["top10_mean_within_type"] = pertype

    # save
    with open(fr"{BASE}\checks_stage08.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
