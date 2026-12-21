"""Split-sample selective-risk certification (Learn-then-Test style) for existing OOF scores.

For each method and arm, repeatedly split the 1061 questions 50/50 into calibration/test
(seeded, question-level), pick the most permissive threshold lambda on the calibration
set whose binomial upper confidence bound on selective risk is <= alpha, then report
test coverage (=fraction accepted) and test error among accepted.

Two variants:
  * nominal: Clopper-Pearson UCB at delta for each threshold (no multiplicity correction;
             exploratory, analogous to LTT's single-threshold screen).
  * bonferroni: UCB at delta / (#candidate thresholds) (family-wise over thresholds).
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
from scipy.stats import beta


def cp_upper(e, n, delta):
    if n == 0:
        return 1.0
    if e >= n:
        return 1.0
    return float(beta.ppf(1 - delta, e + 1, n - e))


def pick_threshold(scores_cal, y_cal, alpha, delta, multiplicity=False):
    """Return (threshold, cal_coverage, cal_risk, ucb) or None if nothing qualifies."""
    # sort descending and look at each distinct threshold (group boundary)
    order = np.argsort(-np.asarray(scores_cal, dtype=float), kind="mergesort")
    s = np.asarray(scores_cal, dtype=float)[order]; yy = np.asarray(y_cal, dtype=float)[order]
    ends = np.flatnonzero(np.r_[s[:-1] != s[1:], True]) + 1
    ns = ends
    es = np.cumsum(1.0 - yy)[ends - 1]
    m = len(ends)
    d = delta / m if multiplicity else delta
    # vector of Clopper-Pearson UCB for each candidate threshold
    ucb = np.array([1.0 if e >= n else float(beta.ppf(1 - d, e + 1, n - e)) for e, n in zip(es, ns)])
    ok = np.flatnonzero(ucb <= alpha)
    if len(ok) == 0:
        return None
    j = ok[-1]  # ends are increasing coverage -> pick largest coverage satisfying UCB constraint
    thr = s[ends[j] - 1]; n = int(ends[j]); e = float(es[j])
    return float(thr), n / len(scores_cal), e / n, float(ucb[j])


def evaluate(scores, y, qids, method, arm, alphas=(0.1, 0.2, 0.3), delta=0.05, n_splits=20):
    out = {}
    uniq_q = np.array(sorted(set(qids)))
    rng = np.random.default_rng(12345)
    splits = [rng.permutation(uniq_q) for _ in range(n_splits)]
    for alpha in alphas:
        for mult in [False, True]:
            covs, risks, pass_rate, ok_covs = [], [], [], []
            for perm in splits:
                nq = len(perm); half = nq // 2
                cal_q = set(perm[:half].tolist()); test_q = set(perm[half:].tolist())
                cm = np.array([q in cal_q for q in qids]); tm = ~cm
                sel = pick_threshold(scores[cm], y[cm], alpha, delta, multiplicity=mult)
                if sel is None:
                    thr = math.inf
                else:
                    thr = sel[0]
                pred_sel = scores[tm] >= thr
                nc = int(pred_sel.sum()); nt = int(tm.sum())
                cov = nc / nt
                r = float((1 - y[tm][pred_sel]).sum() / nc) if nc else float("nan")
                covs.append(cov); risks.append(r)
                pass_rate.append(float(r <= alpha) if nc else float("nan"))
                ok_covs.append(cov if (nc and r <= alpha) else 0.0)
            key = f"a{alpha}_{'bonf' if mult else 'nominal'}"
            out[key] = {
                "alpha": alpha,
                "mean_test_coverage": float(np.nanmean(covs)),
                "sd_test_coverage": float(np.nanstd(covs)),
                "mean_test_risk_when_any": float(np.nanmean(risks)),
                "sd_test_risk": float(np.nanstd(risks)),
                "fraction_test_risk_le_alpha": float(np.nanmean([x for x in pass_rate if not math.isnan(x)])),
                "mean_coverage_when_risk_le_alpha": float(np.mean(ok_covs)),
            }
    return out


def main():
    cal = {int(r["id"]): r for r in map(json.loads, open(r"D:\MML大作业\work\full\calib\calib_oof.jsonl", encoding="utf-8"))}
    kopt = {int(r["id"]): r for r in map(json.loads, open(r"D:\MML大作业\work\full\calib\calib_optimized_knowledge_oof.jsonl", encoding="utf-8"))}
    rf = {int(r["id"]): r for r in map(json.loads, open(r"D:\MML大作业\work\full\calib\calib_optimized4_oof.jsonl", encoding="utf-8"))}
    # Build per-record frame from whatever file carries each score
    dfs = []
    for arm in ["base", "mmedpo"]:
        for rec in map(json.loads, open(fr"D:\MML大作业\work\full\pred\slake_{arm}.jsonl", encoding="utf-8")):
            i = int(rec["id"])
            dfs.append({"id": i, "arm": arm, "y": int(bool(rec["correct"])),
                        "score_format": cal[i]["score_format"], "score_likelihood": cal[i]["score_likelihood"],
                        "score_type_prior": cal[i]["score_type_prior"],
                        "score_BEC_original": cal[i]["score_stratified_interaction"],
                        "score_BEC_modified": kopt[i]["score"],
                        "score_BECplus_RF": rf[i]["score_optimized4"]})
    df = pd.DataFrame(dfs)
    methods = ["score_likelihood", "score_type_prior", "score_format", "score_BEC_original",
               "score_BEC_modified", "score_BECplus_RF"]
    out = {}
    for m in methods:
        out[m] = {}
        for arm in ["base", "mmedpo"]:
            d = df[df.arm == arm]
            out[m][arm] = evaluate(d[m].to_numpy(float), d.y.to_numpy(float), d.id.to_numpy(), m, arm)
            print(m, arm, {k: round(v["mean_test_coverage"], 3) for k, v in out[m][arm].items() if "nominal" in k}, flush=True)
    with open(r"D:\MML大作业\work\full\ltt_certified_coverage_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
