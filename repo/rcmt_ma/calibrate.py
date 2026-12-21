"""BEC feature construction and stratified joint calibration.

Main output (SLAKE, both arms merged, n=2,122 records / 1,061 questions):
  work/full/calib_main.json      tables, group statistics, audit stats
  work/full/calib_oof.jsonl      one OOF score per record for every variant

Variants (all logistic regression C=1.0, GroupKFold(5) by question id):
  likelihood             teacher-forced sequence log-likelihood (raw)
  type_prior             one-hot question type (qtype x content_type)
  format                 answer-format features only
  sc                     self-consistency mode share only (raw)
  quality                image quality proxy only (raw)
  cross                  cross-model agreement only (raw)
  joint                  format + SC + cross + quality + knowledge scalar
  stratified             same base + six knowledge-group one-hots
  stratified_interaction stratified + group x confidence interactions
  gold_stratified[_interaction]  same but using gold-answer knowledge groups
  knowledge_pred_only / knowledge_gold_only  group one-hots alone
"""
from __future__ import annotations

import argparse
import math
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import (dedupe_records, format_features, load_json, polarity, read_jsonl,
                     save_json, write_jsonl)
from .dataset_io import load_questions
from .eval_common import pred_file
from .paths import AUDIT_DIR, CALIB_DIR, QUALITY_DIR, WORK, ensure_dirs
from .self_consistency import sc_file
from .score_logprob import logprob_file
from .stats_tests import (auc, aurc, err_at_coverage, ece, mcnemar_exact, metrics,
                          two_proportion_test, wilson_ci)

KG_CLASSES = ["knowledge_free", "no_answer_entity", "missing", "consistent", "conflict", "blind_spot"]
SCALAR_MAP = {"consistent": 1.0, "conflict": -1.0, "blind_spot": -1.0,
              "missing": 0.0, "no_answer_entity": 0.0, "knowledge_free": 0.0}
QUALITY_NAME = {"slake": "slake_en", "vqarad_official": "vqarad_official", "pathvqa": "pathvqa300"}
QINFO = {"slake": "slake_en", "vqarad_official": "vqarad_official", "pathvqa": "pathvqa300"}


def _quality_map(dataset: str) -> dict:
    q = load_json(QUALITY_DIR / f"{QUALITY_NAME[dataset]}.json", default={}) or {}
    recs = q.get("records", {}) if isinstance(q, dict) else {}
    return recs if isinstance(recs, dict) else {}


def quality_for_image(dataset: str, image: str) -> dict:
    m = _quality_map(dataset)
    return m.get(image, {})


def build_df(dataset: str = "slake") -> pd.DataFrame:
    """Merge predictions, logprob, self-consistency, KG groups and quality."""
    ensure_dirs()
    arms = ["base", "mmedpo"] if dataset != "pathvqa" else ["base"]
    qmap = {int(q["id"]): q for q in load_questions(dataset)}
    qgroups = {}
    gf = AUDIT_DIR / f"kg_groups_{dataset}.jsonl"
    for r in read_jsonl(gf):
        qgroups[(int(r["id"]), r["arm"])] = r

    qm = _quality_map(dataset)
    rows = []
    for arm in arms:
        preds = dedupe_records(read_jsonl(pred_file(dataset, arm)), ("id", "arm", "qtype"))
        lpm = {int(r["id"]): r for r in read_jsonl(logprob_file(dataset, arm))}
        scm = {}
        if sc_file(dataset, arm).exists():
            scm = {int(r["id"]): r for r in read_jsonl(sc_file(dataset, arm))}
        for r in preds:
            i = int(r["id"])
            q = qmap[i]
            row = {
                "id": i, "arm": arm, "rid": f"{i}:{arm}", "qtype": r["qtype"],
                "content_type": q.get("content_type"),
                "question": r.get("question", q.get("question")),
                "gold": r.get("gold", q.get("gold")), "pred": r["pred"],
                "image": r.get("image", q.get("image")),
                "y": int(bool(r["correct"])),
                "logprob_sum": float("nan"), "logprob_mean": float("nan"),
                "n_answer_tokens": float("nan"),
                "sc_mode_share": float("nan"), "sc_yes_frac": float("nan"),
                "sc_no_frac": float("nan"), "sc_phrase_frac": float("nan"),
                "quality": float("nan"), "contrast": float("nan"),
                "sharpness": float("nan"),
                "cross_agree": float("nan"),
                "kg_pred": "NA", "kg_gold": "NA",
            }
            if i in lpm:
                row["logprob_sum"] = float(lpm[i]["logprob_sum"])
                row["logprob_mean"] = float(lpm[i]["logprob_mean"])
                row["n_answer_tokens"] = float(lpm[i]["n_answer_tokens"])
            if i in scm:
                for k in ["sc_mode_share", "sc_yes_frac", "sc_no_frac", "sc_phrase_frac"]:
                    row[k] = float(scm[i].get(k[3:], scm[i].get(k, float("nan")))) if k[3:] in scm[i] else float(scm[i].get(k, float("nan")))
                # explicit assignments (keys in SC file are mode_share, yes_frac, ...)
                row["sc_mode_share"] = float(scm[i].get("mode_share", float("nan")))
                row["sc_yes_frac"] = float(scm[i].get("yes_frac", float("nan")))
                row["sc_no_frac"] = float(scm[i].get("no_frac", float("nan")))
                row["sc_phrase_frac"] = float(scm[i].get("phrase_frac", float("nan")))
            qq = qm.get(row["image"])
            if qq:
                row["quality"] = float(qq.get("quality", float("nan")))
                row["contrast"] = float(qq.get("contrast", float("nan")))
                row["sharpness"] = float(qq.get("sharpness", float("nan")))
            g = qgroups.get((i, arm))
            if g:
                row["kg_pred"] = g["kg_pred"]; row["kg_gold"] = g["kg_gold"]
            row.update(format_features(r["pred"]))
            rows.append(row)
    df = pd.DataFrame(rows)
    # cross-model agreement (same question id, different arm)
    if len(arms) > 1:
        pol = {}
        for _, r in df.iterrows():
            pol[(int(r["id"]), r["arm"])] = polarity(r["pred"])
        df["cross_agree"] = [float(pol.get((int(r["id"]), "base")) == pol.get((int(r["id"]), "mmedpo")))
                             for _, r in df.iterrows()]
    else:
        df["cross_agree"] = float("nan")
    df["kg_scalar_pred"] = df["kg_pred"].map(SCALAR_MAP).astype(float)
    df["kg_scalar_gold"] = df["kg_gold"].map(SCALAR_MAP).astype(float)
    for c in KG_CLASSES:
        df[f"kgp_{c}"] = (df["kg_pred"] == c).astype(float)
        df[f"kgg_{c}"] = (df["kg_gold"] == c).astype(float)
    df["qtype_key"] = df["qtype"].astype(str) + "|" + df["content_type"].fillna("NA").astype(str)
    return df


# --------------------------------------------------------------------- CV helpers
def oof_lr(X: pd.DataFrame | np.ndarray, y, groups, C: float = 1.0, n_splits: int = 5) -> np.ndarray:
    Xv = np.asarray(X, dtype=float)
    yv = np.asarray(y).astype(int)
    g = np.asarray(groups)
    gkf = GroupKFold(n_splits=n_splits)
    oof = np.full(len(yv), np.nan)
    for tr, va in gkf.split(Xv, yv, g):
        pipe = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
        pipe.fit(Xv[tr], yv[tr])
        oof[va] = pipe.predict_proba(Xv[va])[:, 1]
    return oof


def onehot(df: pd.DataFrame, col: str, prefix: str | None = None) -> pd.DataFrame:
    prefix = prefix or col
    vals = sorted(df[col].astype(str).unique())
    out = pd.DataFrame(index=df.index)
    for v in vals:
        out[f"{prefix}={v}"] = (df[col].astype(str) == v).astype(float)
    return out


def design_base(df: pd.DataFrame, with_sc: bool = True) -> pd.DataFrame:
    cols = ["fmt_starts_yn", "fmt_log_nwords", "fmt_hedge"]
    X = df[cols].copy()
    if with_sc and df["sc_mode_share"].notna().any():
        X["sc_mode_share"] = df["sc_mode_share"]
    if df["cross_agree"].notna().any():
        X["cross_agree"] = df["cross_agree"]
    if df["quality"].notna().any():
        X["quality"] = df["quality"]
    return X


def make_variant_scores(df: pd.DataFrame, C: float = 1.0) -> dict[str, np.ndarray]:
    """Return OOF score arrays for every calibration variant."""
    y = df["y"].to_numpy()
    g = df["id"].to_numpy()
    out: dict[str, np.ndarray] = {}
    # raw single signals
    # Stage 08 audit: the original "0.476 likelihood" corresponds to the
    # length-normalised mean token log-likelihood (logprob_mean), not the sum.
    out["likelihood"] = df["logprob_mean"].to_numpy(dtype=float)
    out["sc"] = df["sc_mode_share"].to_numpy(dtype=float)
    out["quality"] = df["quality"].to_numpy(dtype=float)
    out["cross"] = df["cross_agree"].to_numpy(dtype=float)

    base = design_base(df)
    out["format"] = oof_lr(base[["fmt_starts_yn", "fmt_log_nwords", "fmt_hedge"]], y, g, C=C)
    # Diagnostic (2026-12-21): original "题型先验" .575/.479/.446 matches the
    # answer-type-only prior almost exactly (tested AUC .5833, AURC .4709,
    # err@10 .4623).  The earlier 18-class qtype_key prior gave .749 and was
    # clearly too rich.  Use answer_type (CLOSED/OPEN) only.
    out["type_prior"] = oof_lr(onehot(df, "qtype"), y, g, C=C)

    # knowledge-only
    Xkp = onehot(df, "kg_pred", "kgp")
    Xkg = onehot(df, "kg_gold", "kgg")
    out["knowledge_pred_only"] = oof_lr(Xkp, y, g, C=C)
    out["knowledge_gold_only"] = oof_lr(Xkg, y, g, C=C)

    # joint continuous scalar
    Xj = base.copy(); Xj["kg_scalar"] = df["kg_scalar_pred"].to_numpy()
    out["joint"] = oof_lr(Xj, y, g, C=C)

    # stratified one-hot
    Xs = pd.concat([base.reset_index(drop=True), Xkp.reset_index(drop=True)], axis=1)
    out["stratified"] = oof_lr(Xs, y, g, C=C)

    # interaction variants: group one-hot x confidence (self-consistency mode share)
    I_sc = Xkp.mul(df["sc_mode_share"].fillna(0).to_numpy(), axis=0)
    I_sc.columns = [c + "_x_sc" for c in I_sc.columns]
    I_fmt = Xkp.mul(df["fmt_starts_yn"].to_numpy(), axis=0)
    I_fmt.columns = [c + "_x_fmt" for c in I_fmt.columns]
    # primary: group x self-consistency confidence
    Xi = pd.concat([Xs.reset_index(drop=True), I_sc.reset_index(drop=True)], axis=1)
    out["stratified_interaction"] = oof_lr(Xi, y, g, C=C)
    out["stratified_interaction_fmt"] = oof_lr(pd.concat([Xs.reset_index(drop=True), I_fmt.reset_index(drop=True)], axis=1), y, g, C=C)
    out["stratified_interaction_both"] = oof_lr(pd.concat([Xs.reset_index(drop=True), I_sc.reset_index(drop=True), I_fmt.reset_index(drop=True)], axis=1), y, g, C=C)

    # gold-track variants
    Xg = pd.concat([base.reset_index(drop=True), Xkg.reset_index(drop=True)], axis=1)
    out["gold_stratified"] = oof_lr(Xg, y, g, C=C)
    Ig = Xkg.mul(df["sc_mode_share"].fillna(0).to_numpy(), axis=0)
    Ig.columns = [c + "_x_sc" for c in Ig.columns]
    out["gold_stratified_interaction"] = oof_lr(pd.concat([Xg.reset_index(drop=True), Ig.reset_index(drop=True)], axis=1), y, g, C=C)

    # convenience: no-SC base (for reference)
    base_nosc = design_base(df, with_sc=False)
    Xjn = base_nosc.copy(); Xjn["kg_scalar"] = df["kg_scalar_pred"].to_numpy()
    # no need to expose as main
    return out


def _subset_metrics(df: pd.DataFrame, score: np.ndarray, mask=None) -> dict:
    if mask is not None:
        d = df.loc[mask]; s = score[mask.to_numpy() if hasattr(mask, "to_numpy") else mask]
    else:
        d = df; s = score
    y = d["y"].to_numpy()
    if len(y) == 0 or len(np.unique(y)) < 2:
        return {"n": int(len(y)), "auc": float("nan"), "aurc": float("nan"),
                "err_at_10": float("nan"), "acc": float(y.mean()) if len(y) else float("nan")}
    return metrics(y, s)


def evaluate_variants(df: pd.DataFrame, scores: dict[str, np.ndarray]) -> dict:
    """AUC/AURC/err@10 overall, per arm, and per question type."""
    out = {}
    for name, s in scores.items():
        e = {"overall": _subset_metrics(df, s)}
        for arm in sorted(df["arm"].unique()):
            mask = df["arm"] == arm
            e[f"arm_{arm}"] = _subset_metrics(df, s, mask)
        for qt in sorted(df["qtype"].dropna().unique()):
            mask = df["qtype"] == qt
            e[f"type_{qt}"] = _subset_metrics(df, s, mask)
        out[name] = e
    return out


def rnd(x, k=4):
    if isinstance(x, float):
        if math.isnan(x):
            return None
        return round(x, k)
    if isinstance(x, dict):
        return {kk: rnd(vv, k) for kk, vv in x.items()}
    if isinstance(x, list):
        return [rnd(v, k) for v in x]
    return x


def _clean_nan_for_json(o):
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    if isinstance(o, dict):
        return {k: _clean_nan_for_json(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean_nan_for_json(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return _clean_nan_for_json(o.item())
    return o


def group_stats(df: pd.DataFrame, track: str = "kg_pred") -> dict:
    """Accuracy by knowledge group with Wilson CI and two-proportion test vs knowledge_free."""
    out = {"classes": {}, "n": len(df)}
    base = df[df[track] == "knowledge_free"]
    k0, n0 = int(base["y"].sum()), len(base)
    for c in KG_CLASSES:
        sub = df[df[track] == c]
        n = len(sub); k = int(sub["y"].sum())
        lo, hi = wilson_ci(k, n)
        tp = two_proportion_test(k, n, k0, n0)
        out["classes"][c] = {"n": n, "k": k, "acc": (k / n if n else float("nan")),
                             "wilson_lo": lo, "wilson_hi": hi,
                             "vs_knowledge_free_diff": tp["diff"], "z": tp["z"], "p": tp["p"]}
    return out


def type_stratified_groups(df: pd.DataFrame, track: str = "kg_pred") -> dict:
    out = {}
    for qt in sorted(df["qtype"].dropna().unique()):
        sub = df[df["qtype"] == qt]
        out[qt] = {"n": int(len(sub))}
        for c in KG_CLASSES:
            ss = sub[sub[track] == c]
            if len(ss) > 0:
                out[qt][c] = {"n": int(len(ss)), "acc": float(ss["y"].mean())}
    return out


def crossmodel_stats(df: pd.DataFrame) -> dict:
    """Agreement rate / AUC / paired accuracy for the two arms."""
    out = {}
    for qt in sorted(df["qtype"].dropna().unique()):
        sub = df[df["qtype"] == qt]
        p = sub.pivot_table(index="id", columns="arm", values=["y", "cross_agree"], aggfunc="first")
        try:
            yb = p[("y", "base")].to_numpy(); ym = p[("y", "mmedpo")].to_numpy()
            ag = p[("cross_agree", "base")].to_numpy()
        except Exception:
            continue
        mc = mcnemar_exact(yb, ym)
        out[qt] = {"n_paired": int(len(yb)), "base_acc": float(yb.mean()), "mmedpo_acc": float(ym.mean()),
                   "agreement_rate": float(ag.mean()), "agreement_auc": auc(yb if False else (yb.astype(int) | ym.astype(int)), ag) if False else None,
                   "agree_vs_base_correct_auc": auc(yb, ag), "mcnemar": mc}
    # overall
    p = df.pivot_table(index="id", columns="arm", values=["y", "cross_agree"], aggfunc="first")
    yb = p[("y", "base")].to_numpy(); ym = p[("y", "mmedpo")].to_numpy(); ag = p[("cross_agree", "base")].to_numpy()
    out["overall"] = {"n_paired": int(len(yb)), "base_acc": float(yb.mean()),
                      "mmedpo_acc": float(ym.mean()), "agreement_rate": float(ag.mean()),
                      "agree_vs_base_correct_auc": auc(yb, ag),
                      "agree_vs_mmedpo_correct_auc": auc(ym, ag),
                      "mcnemar": mcnemar_exact(yb, ym)}
    return out


def run_slake(out_name: str = "calib_main.json") -> dict:
    ensure_dirs()
    df = build_df("slake")
    print(f"[calib] SLAKE dataframe n={len(df)} arms={df.arm.value_counts().to_dict()} acc={df.y.mean():.4f}", flush=True)
    scores = make_variant_scores(df)
    ev = evaluate_variants(df, scores)
    result = {
        "dataset": "slake", "n_records": int(len(df)), "n_questions": int(df.id.nunique()),
        "acc_overall": float(df.y.mean()),
        "variants": ev,
        "groups_pred": group_stats(df, "kg_pred"),
        "groups_gold": group_stats(df, "kg_gold"),
        "type_stratified_pred": type_stratified_groups(df, "kg_pred"),
        "type_stratified_gold": type_stratified_groups(df, "kg_gold"),
        "crossmodel": crossmodel_stats(df),
        "quality_summary": {"n_images": int(df.image.nunique()), "mean": float(df.quality.mean()),
                            "low_quality_frac(<0.2)": float((df.quality < 0.2).mean())},
        "signal_auc_raw": {
            "likelihood": auc(df.y, df.logprob_mean),
            "format_oof": auc(df.y, scores["format"]),
            "sc_mode_share": auc(df.y, df.sc_mode_share),
            "knowledge_pred_only": auc(df.y, scores["knowledge_pred_only"]),
            "cross_agree": auc(df.y, df.cross_agree),
            "quality": auc(df.y, df.quality),
        },
    }
    result = _clean_nan_for_json(rnd(result, 5))
    save_json(CALIB_DIR / out_name, result)
    # save OOF scores per record
    recs = []
    for i, (_, r) in enumerate(df.iterrows()):
        rec = {"id": int(r["id"]), "arm": r["arm"], "qtype": r["qtype"], "y": int(r["y"]),
               "score_likelihood": float(scores["likelihood"][i]),
               "score_format": float(scores["format"][i]),
               "score_joint": float(scores["joint"][i]),
               "score_stratified": float(scores["stratified"][i]),
               "score_stratified_interaction": float(scores["stratified_interaction"][i]),
               "score_gold_stratified": float(scores["gold_stratified"][i]),
               "score_gold_stratified_interaction": float(scores["gold_stratified_interaction"][i]),
               "score_type_prior": float(scores["type_prior"][i]),
               "score_knowledge_pred_only": float(scores["knowledge_pred_only"][i]),
               "kg_pred": r["kg_pred"], "kg_gold": r["kg_gold"], "cross_agree": r["cross_agree"],
               "logprob_sum": r["logprob_sum"], "logprob_mean": r["logprob_mean"], "quality": r["quality"],
               "sc_mode_share": r["sc_mode_share"]}
        recs.append(rec)
    write_jsonl(CALIB_DIR / "calib_oof.jsonl", recs)
    print("[calib] main variants:")
    for name in ["likelihood", "type_prior", "format", "joint", "stratified", "stratified_interaction",
                 "specified_interaction".replace("specified", "stratified"), "gold_stratified", "gold_stratified_interaction"]:
        if name in ev:
            o = ev[name]["overall"]
            print(f"  {name:26s} auc={o['auc']:.4f} aurc={o['aurc']:.4f} err@10={o['err_at_10']:.4f}")
    return result


def run_other(dataset: str) -> dict:
    """Signal AUCs for VQA-RAD official 451 and PathVQA 300 (no KG stratification)."""
    ensure_dirs()
    df = build_df(dataset)
    y = df["y"].to_numpy(); g = df["id"].to_numpy()
    base = design_base(df)
    out = {"dataset": dataset, "n_records": int(len(df)), "n_questions": int(df.id.nunique()),
           "acc_overall": float(df.y.mean()), "arms": {}}
    if len(df) and "arm" in df:
        for arm in sorted(df["arm"].unique()):
            sub = df[df["arm"] == arm]
            out["arms"][arm] = {"n": int(len(sub)), "acc": float(sub["y"].mean())}
            for qt in sorted(sub["qtype"].dropna().unique()):
                ss = sub[sub["qtype"] == qt]
                out["arms"][arm][f"acc_{qt}"] = float(ss["y"].mean())
    sig = {}
    sig["accuracy"] = float(df.y.mean())
    if df["logprob_mean"].notna().any():
        sig["likelihood"] = {"auc": auc(df.y, df.logprob_mean),
                             "aurc": aurc(df.y, df.logprob_mean),
                             "err_at_10": err_at_coverage(df.y, df.logprob_mean)}
    if df["quality"].notna().any():
        sig["quality"] = {"auc": auc(df.y, df.quality)}
    fmt_cols = ["fmt_starts_yn", "fmt_log_nwords", "fmt_hedge"]
    pfmt = oof_lr(base[fmt_cols], y, g)
    sig["format"] = {"auc": auc(y, pfmt), "aurc": aurc(y, pfmt), "err_at_10": err_at_coverage(y, pfmt)}
    tcols = onehot(df, "qtype_key")
    ptp = oof_lr(tcols, y, g)
    sig["type_prior"] = {"auc": auc(y, ptp), "aurc": aurc(y, ptp), "err_at_10": err_at_coverage(y, ptp)}
    if df["sc_mode_share"].notna().any():
        sig["sc"] = {"auc": auc(y, df.sc_mode_share)}
    if df["cross_agree"].notna().any() and df["cross_agree"].notna().all():
        sig["cross_agree"] = {"auc": auc(y, df.cross_agree),
                              "agreement_rate": float(df.cross_agree.mean())}
    # combined models
    Xc = base.copy(); Xc = pd.concat([Xc.reset_index(drop=True), tcols.reset_index(drop=True)], axis=1)
    pc = oof_lr(Xc, y, g)
    sig["format_sc_quality_type_prior"] = {"auc": auc(y, pc), "aurc": aurc(y, pc),
                                             "err_at_10": err_at_coverage(y, pc)}
    # type prior + other signals (stepwise combos)
    Xt = tcols.copy()
    if df["logprob_mean"].notna().any():
        Xt2 = Xt.copy(); Xt2["logprob_mean"] = df["logprob_mean"].to_numpy()
        p2 = oof_lr(Xt2, y, g)
        sig["type_prior_plus_likelihood"] = {"auc": auc(y, p2)}
    if df["quality"].notna().any():
        Xt3 = Xt.copy(); Xt3["quality"] = df["quality"].to_numpy()
        p3 = oof_lr(Xt3, y, g); sig["type_prior_plus_quality"] = {"auc": auc(y, p3)}
    Xa = Xc.copy()
    if df["logprob_mean"].notna().any():
        Xa["logprob_mean"] = df["logprob_mean"].to_numpy()
    pa = oof_lr(Xa, y, g)
    sig["type_prior_plus_format_quality_likelihood"] = {"auc": auc(y, pa), "aurc": aurc(y, pa),
                                                          "err_at_10": err_at_coverage(y, pa)}
    out["signals"] = sig
    out["_scores"] = {"format": pfmt, "type_prior": ptp, "combined": pc, "type_prior_plus_all": pa}
    result = _clean_nan_for_json(rnd({k: v for k, v in out.items() if k != "_scores"}, 5))
    save_json(CALIB_DIR / f"calib_{dataset}.json", result)
    write_jsonl(CALIB_DIR / f"calib_oof_{dataset}.jsonl", [
        {"id": int(df.iloc[i]["id"]), "arm": df.iloc[i]["arm"], "qtype": df.iloc[i]["qtype"],
         "y": int(y[i]), "score_format": float(pfmt[i]), "score_type_prior": float(ptp[i]),
         "score_combined": float(pc[i]), "score_type_prior_plus_all": float(pa[i]),
         "logprob_sum": None if math.isnan(float(df.iloc[i]["logprob_sum"])) else float(df.iloc[i]["logprob_sum"]),
         "logprob_mean": None if math.isnan(float(df.iloc[i]["logprob_mean"])) else float(df.iloc[i]["logprob_mean"]),
         "quality": None if math.isnan(float(df.iloc[i]["quality"])) else float(df.iloc[i]["quality"])}
        for i in range(len(df))])
    print(f"[calib:{dataset}] acc={df.y.mean():.4f} signals={ {k: round(v['auc'],4) for k,v in sig.items() if isinstance(v,dict) and 'auc' in v} }", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="slake", choices=["slake", "vqarad_official", "pathvqa"])
    args = ap.parse_args()
    if args.dataset == "slake":
        run_slake()
    else:
        run_other(args.dataset)


if __name__ == "__main__":
    main()
