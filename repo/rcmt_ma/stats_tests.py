"""Statistical tools: AUC / AURC / err@k / ECE / Wilson / McNemar / DeLong / paired bootstrap."""
from __future__ import annotations

import json
import math
from typing import Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score


# ------------------------------------------------------------------ core metrics
def auc(y_true, y_score) -> float:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(y_score, dtype=float)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


def aurc(y_true, score) -> float:
    """Area under the risk-coverage curve = mean cumulative error rate.

    Instances are sorted by descending confidence (higher score = more
    confidently correct); risk at coverage k is the error rate among the top k.
    """
    y = np.asarray(y_true).astype(float)
    s = np.asarray(score, dtype=float)
    order = np.argsort(-s, kind="stable")
    err = 1.0 - y[order]
    cum = np.cumsum(err) / np.arange(1, len(err) + 1)
    return float(np.mean(cum))


def weighted_aurc(y_true, score, weights) -> float:
    """Cost-sensitive AURC: cumulative (weighted error) / cumulative weight."""
    y = np.asarray(y_true).astype(float)
    s = np.asarray(score, dtype=float)
    w = np.asarray(weights, dtype=float)
    order = np.argsort(-s, kind="stable")
    err = (1.0 - y[order]) * w[order]
    cum = np.cumsum(err) / np.cumsum(w[order])
    return float(np.mean(cum))


def err_at_coverage(y_true, score, frac: float = 0.1) -> float:
    y = np.asarray(y_true).astype(float)
    s = np.asarray(score, dtype=float)
    n = len(y)
    k = max(1, int(round(n * frac)))
    order = np.argsort(-s, kind="stable")[:k]
    return float(np.mean(1.0 - y[order]))


def auc_at_k_coverage(y_true, score, frac: float = 0.1) -> float:
    y = np.asarray(y_true).astype(float)
    s = np.asarray(score, dtype=float)
    k = max(1, int(round(len(y) * frac)))
    order = np.argsort(-s, kind="stable")[:k]
    return float(np.mean(y[order]))


def ece(y_true, probs, n_bins: int = 10) -> float:
    y = np.asarray(y_true).astype(float)
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    out = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        if mask.sum() == 0:
            continue
        out += (mask.sum() / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(out)


def metrics(y_true, score) -> dict:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(score, dtype=float)
    return {
        "n": int(len(y)),
        "auc": auc(y, s),
        "aurc": aurc(y, s),
        "err_at_10": err_at_coverage(y, s, 0.10),
        "acc": float(y.mean()) if len(y) else float("nan"),
    }


# ------------------------------------------------------------------ intervals / tests
def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (centre - half, centre + half)


def two_proportion_test(k1: int, n1: int, k2: int, n2: int) -> dict:
    """Pooled two-proportion z-test, two-sided normal p-value."""
    if n1 == 0 or n2 == 0:
        return {"diff": float("nan"), "z": float("nan"), "p": float("nan")}
    p1, p2 = k1 / n1, k2 / n2
    pp = (k1 + k2) / (n1 + n2)
    se = math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    if se == 0:
        return {"diff": p1 - p2, "z": 0.0, "p": 1.0}
    z = (p1 - p2) / se
    return {"diff": p1 - p2, "z": float(z), "p": float(2 * stats.norm.sf(abs(z)))}


def mcnemar_exact(y_a, y_b) -> dict:
    """Exact binomial McNemar test on paired binary correctness arrays.

    b = a correct & b wrong ; c = a wrong & b correct.
    """
    a = np.asarray(y_a).astype(int)
    b_ = np.asarray(y_b).astype(int)
    b = int(np.sum((a == 1) & (b_ == 0)))
    c = int(np.sum((a == 0) & (b_ == 1)))
    n = b + c
    p = float(stats.binomtest(b, n, 0.5).pvalue) if n > 0 else 1.0
    return {"b": b, "c": c, "delta_acc": float((c - b) / max(1, len(a))), "p": p}


# ------------------------------------------------------------------ DeLong
def _compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=np.float64)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=np.float64)
    T2[J] = T
    return T2


def _fastDeLong(predictions_sorted_transposed, label_1_count):
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive_examples = predictions_sorted_transposed[:, :m]
    negative_examples = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]
    tx = np.empty([k, m])
    ty = np.empty([k, n])
    tz = np.empty([k, m + n])
    for r in range(k):
        tx[r, :] = _compute_midrank(positive_examples[r, :])
        ty[r, :] = _compute_midrank(negative_examples[r, :])
        tz[r, :] = _compute_midrank(predictions_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_test(y_true, score1, score2) -> dict:
    """DeLong test for two correlated ROC curves on the same samples."""
    y = np.asarray(y_true).astype(int)
    order = np.argsort(-y, kind="stable")
    m = int(y.sum())
    preds = np.vstack([np.asarray(score1, dtype=float)[order],
                       np.asarray(score2, dtype=float)[order]])
    aucs, cov = _fastDeLong(preds, m)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / math.sqrt(max(var, 1e-300))
    p = float(2 * stats.norm.sf(abs(z)))
    return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "delta": float(aucs[0] - aucs[1]),
            "z": float(z), "p": p, "se": float(math.sqrt(max(var, 1e-300)))}


def paired_bootstrap_auc(y_true, score_a, score_b, groups=None, n_boot: int = 5000,
                          seed: int = 0, alpha: float = 0.05) -> dict:
    """Paired bootstrap over groups (question ids) for delta AUC = AUC(a)-AUC(b)."""
    y = np.asarray(y_true).astype(int)
    a = np.asarray(score_a, dtype=float)
    b = np.asarray(score_b, dtype=float)
    n = len(y)
    if groups is None:
        groups = np.arange(n)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    # precompute group index lists
    gidx = {g: np.where(groups == g)[0] for g in uniq}
    deltas = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([gidx[g] for g in pick])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        deltas.append(roc_auc_score(yy, a[idx]) - roc_auc_score(yy, b[idx]))
    d = np.asarray(deltas)
    lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    # one-sided bootstrap p for H0: delta<=0 (fraction of boot deltas <=0)
    p_one = float((d <= 0).mean()) if len(d) else float("nan")
    return {"delta": float(roc_auc_score(y, a) - roc_auc_score(y, b)),
            "ci_lo": float(lo), "ci_hi": float(hi), "p_boot_one_sided": p_one,
            "n_boot_effective": int(len(d)), "n_boot": int(n_boot), "seed": int(seed)}


def bootstrap_ci_metric(y_true, score, metric_fn=auc, groups=None, n_boot: int = 5000,
                        seed: int = 0, alpha: float = 0.05) -> dict:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(score, dtype=float)
    n = len(y)
    if groups is None:
        groups = np.arange(n)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    gidx = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([gidx[g] for g in pick])
        try:
            v = metric_fn(y[idx], s[idx])
        except Exception:
            continue
        if np.isfinite(v):
            vals.append(v)
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"point": float(metric_fn(y, s)), "ci_lo": float(lo), "ci_hi": float(hi)}


if __name__ == "__main__":
    # tiny self-test of DeLong against sklearn AUC
    rng = np.random.default_rng(0)
    yy = (rng.random(300) < 0.5).astype(int)
    s1 = rng.normal(size=300) + yy * 0.8
    s2 = rng.normal(size=300) + yy * 0.3
    print("auc1", auc(yy, s1), "auc2", auc(yy, s2))
    print(delong_test(yy, s1, s2))
# ------------------------------------------------------------------ report builder
def build_report():
    """Compute DeLong / bootstrap / McNemar tables and write work/full/stats.json."""
    import pandas as pd
    from .common import read_jsonl, save_json, load_json
    from .paths import CALIB_DIR, WORK, PRED_DIR
    from .eval_common import pred_file
    from .dataset_io import arm_slug

    oof = read_jsonl(CALIB_DIR / "calib_oof.jsonl")
    df = pd.DataFrame(oof)
    yv = df["y"].to_numpy().astype(int)
    res = {"n": int(len(df))}
    variants = {
        "likelihood": "score_likelihood", "format": "score_format", "type_prior": "score_type_prior",
        "joint": "score_joint", "stratified": "score_stratified",
        "stratified_interaction": "score_stratified_interaction",
        "gold_stratified": "score_gold_stratified",
        "gold_stratified_interaction": "score_gold_stratified_interaction",
        "knowledge_pred_only": "score_knowledge_pred_only",
    }
    res["aucs_overall"] = {k: float(auc(yv, df[c])) for k, c in variants.items()}
    res["aucs_by_arm"] = {}
    for arm in ["base", "mmedpo"]:
        m = (df["arm"] == arm).to_numpy()
        res["aucs_by_arm"][arm] = {k: float(auc(yv[m], df.loc[m, c])) for k, c in variants.items()}
    bec = df["score_stratified_interaction"].to_numpy()
    res["delong"] = {}
    for other in ["likelihood", "format", "type_prior", "joint", "stratified", "gold_stratified_interaction"]:
        os_ = df[variants[other]].to_numpy()
        r = {"overall": delong_test(yv, bec, os_)}
        for arm in ["base", "mmedpo"]:
            m = (df["arm"] == arm).to_numpy()
            r[arm] = delong_test(yv[m], bec[m], os_[m])
        res["delong"][other] = r
    # bootstrap paired delta AUC (grouped by question id)
    res["bootstrap"] = {}
    for other in ["likelihood", "format", "type_prior"]:
        os_ = df[variants[other]].to_numpy()
        res["bootstrap"][other] = {
            "overall": paired_bootstrap_auc(yv, bec, os_, groups=df["id"].to_numpy(), n_boot=5000, seed=0),
        }
        for arm in ["base", "mmedpo"]:
            m = (df["arm"] == arm).to_numpy()
            res["bootstrap"][other][arm] = paired_bootstrap_auc(yv[m], bec[m], os_[m], groups=None, n_boot=5000, seed=0)
    res["bootstrap_auc_bec"] = bootstrap_ci_metric(yv, bec, auc, groups=df["id"].to_numpy(), n_boot=2000, seed=0)
    # McNemar base vs mmedpo on SLAKE
    pv = df.pivot_table(index="id", columns="arm", values="y", aggfunc="first").dropna()
    res["mcnemar_slake"] = {"overall": mcnemar_exact(pv["base"], pv["mmedpo"])}
    for qt in df["qtype"].dropna().unique():
        sub = df[df["qtype"] == qt]
        p2 = sub.pivot_table(index="id", columns="arm", values="y", aggfunc="first").dropna()
        res["mcnemar_slake"][qt] = mcnemar_exact(p2["base"], p2["mmedpo"])
    res["accuracy_slake"] = {"overall_base": float(pv["base"].mean()), "overall_mmedpo": float(pv["mmedpo"].mean()),
                             "n_paired": int(len(pv))}
    for qt in df["qtype"].dropna().unique():
        sub = df[df["qtype"] == qt]
        p2 = sub.pivot_table(index="id", columns="arm", values="y", aggfunc="first").dropna()
        res["accuracy_slake"][qt] = {"base": float(p2["base"].mean()), "mmedpo": float(p2["mmedpo"].mean())}

    # VQA-RAD official McNemar + acc
    try:
        vb = {int(r["id"]): int(bool(r["correct"])) for r in read_jsonl(pred_file("vqarad_official", "base"))}
        vm = {int(r["id"]): int(bool(r["correct"])) for r in read_jsonl(pred_file("vqarad_official", "mmedpo"))}
        common_ids = sorted(set(vb) & set(vm))
        yb = np.array([vb[i] for i in common_ids]); ym = np.array([vm[i] for i in common_ids])
        res["mcnemar_vqarad_official"] = mcnemar_exact(yb, ym)
        res["accuracy_vqarad_official"] = {"base": float(yb.mean()), "mmedpo": float(ym.mean()), "n_paired": len(common_ids)}
    except Exception as e:
        res["vqarad_error"] = repr(e)
    save_json(WORK / "stats.json", res)
    print(json.dumps({k: v for k, v in res.items() if k in ("aucs_overall", "aucs_by_arm")}, indent=1)[:3000])
    return res


if __name__ == "__main__":
    import sys
    if "--report" in sys.argv:
        build_report()
    else:
        rng = np.random.default_rng(0)
        yy = (rng.random(300) < 0.5).astype(int)
        s1 = rng.normal(size=300) + yy * 0.8
        s2 = rng.normal(size=300) + yy * 0.3
        print("auc1", auc(yy, s1), "auc2", auc(yy, s2))
        print(delong_test(yy, s1, s2))
