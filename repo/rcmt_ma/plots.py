"""Generate all figures (data visualisation + experiment result plots).

Every figure is written as PNG under D:\\MML大作业\\figures.  The function is
tolerant: plots whose input JSON is missing are skipped with a message.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

from .paths import CALIB_DIR, EXP_DIR, FIGURES, WORK, ensure_dirs
from .common import load_json, read_jsonl

rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False
COL = {"likelihood": "#8c8c8c", "type_prior": "#b48ead", "format": "#5e81ac",
       "joint": "#d08770", "stratified": "#a3be8c", "stratified_interaction": "#bf616a",
       "gold_stratified_interaction": "#ebcb8b"}


def _save(fig, name: str):
    ensure_dirs()
    p = FIGURES / name
    fig.tight_layout()
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[figure] {p}", flush=True)


def plot_data():
    st = load_json(WORK / "data_stats.json")
    if not st:
        return
    # content type
    try:
        items = list(st["content_type"].items())
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar([k for k, v in items], [v for k, v in items], color="#5e81ac")
        ax.set_ylabel("count"); ax.set_title("SLAKE test content_type distribution (n=2094)")
        ax.tick_params(axis="x", rotation=35)
        _save(fig, "fig01_data_content_type.png")
    except Exception as e:
        print("plot content:", e)
    # coverage heatmap
    try:
        ht = st["hit_by_lang_type"]
        langs = sorted(st["hit_by_lang"].keys())
        ats = sorted(set(k.split("|")[1] for k in ht))
        M = np.array([[ht.get(f"{l}|{a}", {}).get("rate", np.nan) for a in ats] for l in langs])
        fig, ax = plt.subplots(figsize=(6, 3.2))
        im = ax.imshow(M, cmap="YlGnBu", vmin=0, vmax=1)
        ax.set_xticks(range(len(ats)), ats); ax.set_yticks(range(len(langs)), langs)
        for i in range(len(langs)):
            for j in range(len(ats)):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", color="black")
        ax.set_title("Knowledge entity hit rate by language x answer_type")
        fig.colorbar(im, ax=ax, label="hit rate")
        _save(fig, "fig02_data_coverage_heatmap.png")
    except Exception as e:
        print("plot heatmap:", e)
    # by language bar
    try:
        bl = st["hit_by_lang"]
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.bar(list(bl), [v["rate"] for v in bl.values()], color=["#5e81ac", "#bf616a"])
        ax.set_ylim(0, 1); ax.set_ylabel("entity hit rate")
        ax.set_title(f"SLAKE KG entity coverage overall={st['hit_overall']['rate']*100:.1f}%")
        _save(fig, "fig03_data_coverage_by_lang.png")
    except Exception as e:
        print("plot bloom", e)
    # kvqa relations
    try:
        g = st["kvqa"]["groups"]
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(list(g.keys()), list(g.values()), color="#a3be8c")
        ax.set_title("SLAKE KVQA official relation groups (n=267)")
        _save(fig, "fig04_data_kvqa_relation.png")
    except Exception as e:
        print("plot kvqa rel:", e)


def _rc(y, score):
    y = np.asarray(y, dtype=float); s = np.asarray(score, dtype=float)
    o = np.argsort(-s, kind="stable")
    err = 1 - y[o]
    risk = np.cumsum(err) / np.arange(1, len(err) + 1)
    cov = np.arange(1, len(err) + 1) / len(err)
    return cov, risk


def plot_main():
    oof = read_jsonl(CALIB_DIR / "calib_oof.jsonl")
    if not oof:
        return
    y = np.array([r["y"] for r in oof]); ids = np.array([r["id"] for r in oof])
    # signal AUC bars
    keys = [("likelihood", "score_likelihood"), ("type_prior", "score_type_prior"),
            ("format", "score_format"), ("joint", "score_joint"),
            ("stratified", "score_stratified"),
            ("stratified_interaction", "score_stratified_interaction")]
    from sklearn.metrics import roc_auc_score
    aucs = {k: roc_auc_score(y, [r[c] for r in oof]) for k, c in keys}
    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(aucs); vals = [aucs[k] for k in names]
    ax.bar(names, vals, color=[COL.get(n, "#4c566a") for n in names])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=9)
    ax.axhline(0.5, ls="--", color="gray", lw=1)
    ax.set_ylim(0.4, 0.8); ax.set_ylabel("error-detection AUC")
    ax.set_title("SLAKE (n=2122): single signals vs. BEC calibration variants")
    ax.tick_params(axis="x", rotation=20)
    _save(fig, "fig10_main_auc_bars.png")

    # risk coverage
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for name in ["likelihood", "type_prior", "format", "joint", "stratified", "stratified_interaction"]:
        cov, risk = _rc(y, [r["score_" + name] for r in oof])
        ax.plot(cov, risk, label=f"{name} (AUC {aucs[name]:.3f})", color=COL.get(name), lw=1.6)
    ax.set_xlabel("coverage"); ax.set_ylabel("error rate among covered")
    ax.legend(fontsize=8); ax.set_title("Risk-coverage curves, SLAKE two-arm merged")
    _save(fig, "fig11_risk_coverage.png")

    # aurc bars
    from .stats_tests import aurc
    aur = {k: aurc(y, [r[c] for r in oof]) for k, c in keys}
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(list(aur), list(aur.values()), color=[COL.get(n, "#4c566a") for n in aur])
    for i, v in enumerate(aur.values()):
        ax.text(i, v + 0.003, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylabel("AURC (lower is better)"); ax.tick_params(axis="x", rotation=20)
    ax.set_title("AURC comparison on SLAKE two-arm merged")
    _save(fig, "fig12_aurc_bars.png")

    # reliability diagram (quantile bins) before/after? simple calibration curve
    try:
        p = np.array([r["score_stratified_interaction"] for r in oof])
        ranks = np.argsort(np.argsort(p))
        bins = np.array_split(np.argsort(p), 8)
        xs, ys = [], []
        for b in bins:
            xs.append(p[b].mean()); ys.append(y[b].mean())
        fig, ax = plt.subplots(figsize=(4.5, 4.2))
        ax.plot([0, 1], [0, 1], ls="--", color="gray")
        ax.plot(xs, ys, "o-", color=COL["stratified_interaction"])
        ax.set_xlabel("mean predicted p(correct) (OOF)"); ax.set_ylabel("observed accuracy")
        ax.set_title("BEC reliability diagram (8 quantile bins)")
        _save(fig, "fig13_reliability_diagram.png")
    except Exception as e:
        print("reliability:", e)


def plot_groups():
    st = load_json(CALIB_DIR / "calib_main.json")
    if not st:
        return
    gp = st["groups_pred"]["classes"]; gg = st["groups_gold"]["classes"]
    classes = list(gp.keys())
    for nm, g in [("pred", gp), ("gold", gg)]:
        fig, ax = plt.subplots(figsize=(8, 4))
        accs = [g[c]["acc"] for c in classes]
        err = [[g[c]["acc"] - g[c]["wilson_lo"] for c in classes],
               [g[c]["wilson_hi"] - g[c]["acc"] for c in classes]]
        ax.bar(classes, accs, color="#5e81ac", yerr=err, capsize=3)
        for i, c in enumerate(classes):
            ax.text(i, accs[i] + 0.02, f"{g[c]['n']} | {accs[i]:.2f}", ha="center", fontsize=8)
        ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.05)
        ax.set_title(f"Group accuracy with Wilson 95% CI ({nm} track, SLAKE n=2122)")
        ax.tick_params(axis="x", rotation=25)
        _save(fig, f"fig20_group_accuracy_{nm}.png")
    # type-stratified
    try:
        ts = st["type_stratified_pred"]
        qts = list(ts.keys())
        fig, ax = plt.subplots(figsize=(8, 4))
        width = 0.8 / max(1, len(qts))
        for j, qt in enumerate(qts):
            vals = [ts[qt].get(c, {}).get("acc", np.nan) for c in classes]
            xs = np.arange(len(classes)) + j * width - 0.4
            ax.bar(xs, vals, width=width, label=f"{qt} (n={ts[qt]['n']})")
        ax.set_xticks(np.arange(len(classes)), classes, rotation=25)
        ax.set_ylim(0, 1); ax.legend(); ax.set_title("Group accuracy within question type (pred track)")
        _save(fig, "fig21_type_stratified_groups.png")
    except Exception as e:
        print("ts groups:", e)
    # cross model accuracy
    try:
        cm = st["crossmodel"]
        fig, ax = plt.subplots(figsize=(5, 3.5))
        names = ["base", "mmedpo"]; vals = [cm["overall"]["base_acc"], cm["overall"]["mmedpo_acc"]]
        ax.bar(names, vals, color=["#5e81ac", "#bf616a"])
        for i, v in enumerate(vals):
            ax.text(i, v + 0.005, f"{v:.3f}", ha="center")
        ax.set_title("SLAKE accuracy: base vs MMedPO aligned arm"); ax.set_ylim(0, 0.7)
        _save(fig, "fig22_arms_accuracy.png")
        # agreement by qtype
        d = {k: v for k, v in cm.items() if k != "overall"}
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.bar(list(d), [v["agreement_rate"] for v in d.values()], color="#a3be8c")
        ax.set_title("Cross-arm polarity agreement by question type")
        _save(fig, "fig23_agreement_by_type.png")
    except Exception as e:
        print("crossmodel plots:", e)


def plot_robustness():
    rb = load_json(WORK / "robustness.json")
    if rb:
        try:
            ts = rb["threshold_sensitivity"]
            fig, ax = plt.subplots(figsize=(6, 4))
            for ds in ts:
                xs = sorted(float(k) for k in ts[ds])
                ys = [ts[ds][str(x)]["overall"] for x in xs] if str(xs[0]) in ts[ds] else [ts[ds][x]["overall"] for x in xs]
                ax.plot(xs, ys, "o-", label=ds)
            ax.set_xlabel("gold-word coverage threshold"); ax.set_ylabel("accuracy")
            ax.legend(); ax.set_title("Open-answer correctness threshold sensitivity")
            _save(fig, "fig30_threshold_sensitivity.png")
        except Exception as e:
            print("threshold plot:", e)
        try:
            ks = rb["k_sweep"]
            fig, ax = plt.subplots(figsize=(5, 3.5))
            xs = [2, 3, 4, 5]
            for grp, col in [("merged", "#bf616a"), ("base", "#5e81ac"), ("mmedpo", "#a3be8c")]:
                ys = [ks[str(k)].get(grp, {}).get("auc", np.nan) for k in xs]
                ax.plot(xs, ys, "o-", label=grp, color=col)
            ax.set_xlabel("k samples"); ax.set_ylabel("AUC of mode share")
            ax.legend(); ax.set_title("Self-consistency sample count vs error-detection AUC")
            _save(fig, "fig31_k_sweep.png")
        except Exception as e:
            print("k plot:", e)
        try:
            cs = rb["cost_sensitive"]
            fig, ax = plt.subplots(figsize=(6, 3.5))
            names = [f"{ds}\nunweighted" for ds in cs] + [f"{ds}\nmiss x2" for ds in cs]
            vals = [cs[ds]["aurc_unweighted"] for ds in cs] + [cs[ds]["aurc_weighted_miss_x2"] for ds in cs]
            ax.bar(names, vals, color=["#5e81ac", "#a3be8c", "#bf616a", "#d08770"][:len(names)])
            ax.set_ylabel("AURC")
            ax.set_title("Cost-sensitive AURC (missed-diagnosis weight x2)")
            _save(fig, "fig32_cost_sensitive.png")
        except Exception as e:
            print("cost plot:", e)
        try:
            ie = rb["isotonic_ece"]
            fig, ax = plt.subplots(figsize=(6, 3.5))
            names = list(ie.keys())
            x = np.arange(len(names)); w = 0.35
            ax.bar(x - w / 2, [ie[n].get("ece_before", np.nan) for n in names], w, label="before", color="#5e81ac")
            ax.bar(x + w / 2, [ie[n].get("ece_after_isotonic_group2fold", np.nan) for n in names], w, label="after isotonic", color="#a3be8c")
            ax.set_xticks(x, names); ax.set_ylabel("ECE"); ax.legend()
            ax.set_title("Expected calibration error before/after isotonic")
            _save(fig, "fig33_isotonic_ece.png")
        except Exception as e:
            print("ece plot:", e)


def plot_transfer():
    tr = load_json(WORK / "transfer.json")
    if not tr:
        return
    try:
        fig, ax = plt.subplots(figsize=(7, 4))
        labels = ["source\nin-domain", "direct\ntransfer", "quantile\naligned", "10% target\nlabeled"]
        vals = [tr["source_indomain_auc"], tr["direct_transfer_auc"], tr["quantile_transfer_auc"],
                tr["fewshot_10pct"]["target_only_mean"]]
        errs = [0, 0, 0, tr["fewshot_10pct"]["target_only_std"]]
        ax.bar(labels, vals, yerr=errs, color=["#5e81ac", "#bf616a", "#d08770", "#a3be8c"], capsize=3)
        for i, v in enumerate(vals):
            ax.text(i, v + 0.008, f"{v:.3f}", ha="center")
        ax.set_ylabel("AUC"); ax.set_ylim(0.3, 0.8)
        ax.set_title("SLAKE -> VQA-RAD official 451: calibration transfer")
        _save(fig, "fig40_transfer_slake_to_vqarad.png")
    except Exception as e:
        print("transfer plot:", e)


def plot_exp():
    im = load_json(EXP_DIR / "ablation_image.json")
    if im:
        try:
            fig, ax = plt.subplots(figsize=(6, 3.7))
            ax.bar(["normal image", "black image", "Describe the image."],
                   [im["base_acc"], im["black_acc"], im["describe_acc"]],
                   color=["#5e81ac", "#4c566a", "#bf616a"])
            for i, v in enumerate([im["base_acc"], im["black_acc"], im["describe_acc"]]):
                ax.text(i, v + 0.008, f"{v:.3f}", ha="center")
            ax.set_ylim(0, max(0.5, max(im["base_acc"], im["black_acc"], im["describe_acc"]) + 0.1))
            ax.set_ylabel("accuracy"); ax.set_title("Image ablation (SLAKE base, n=%d)" % im["n"])
            _save(fig, "fig50_image_ablation.png")
        except Exception as e:
            print("exp img plot:", e)
    cf = load_json(EXP_DIR / "counterfactual_organ.json")
    if cf:
        try:
            fig, ax = plt.subplots(figsize=(6, 3.7))
            ax.bar(["original pairing", "cross-organ swap"], [cf["base_acc"], cf["swapped_acc"]],
                   color=["#5e81ac", "#bf616a"])
            for i, v in enumerate([cf["base_acc"], cf["swapped_acc"]]):
                ax.text(i, v + 0.008, f"{v:.3f}", ha="center")
            ax.set_title(f"Counterfactual image swap (flip rate {cf['flip_rate_exact_norm']*100:.1f}%)")
            ax.set_ylabel("accuracy")
            _save(fig, "fig51_counterfactual_organ_swap.png")
        except Exception as e:
            print("cf plot:", e)
    kv = load_json(EXP_DIR / "kvqa_injection.json")
    if kv:
        try:
            fig, ax = plt.subplots(figsize=(6, 3.7))
            names = ["overall", "real-knowledge subset"]
            b = [kv["base_acc"], kv["real_knowledge_base_acc"] or 0]
            a = [kv["inject_acc"], kv["real_knowledge_inject_acc"] or 0]
            x = np.arange(2)
            ax.bar(x - 0.2, b, 0.4, label="no knowledge", color="#5e81ac")
            ax.bar(x + 0.2, a, 0.4, label="+ retrieved triples", color="#bf616a")
            ax.set_xticks(x, names); ax.legend(); ax.set_ylabel("accuracy")
            ax.set_title("Knowledge injection into KVQA prompt (SLAKE base)")
            _save(fig, "fig52_kvqa_injection.png")
        except Exception as e:
            print("kv plot:", e)


def plot_other():
    for ds, fn in [("vqarad_official", "calib_vqarad_official.json"), ("pathvqa", "calib_pathvqa.json")]:
        st = load_json(CALIB_DIR / fn)
        if not st:
            continue
        try:
            sig = st.get("signals", {})
            vals = {k: v["auc"] for k, v in sig.items() if isinstance(v, dict) and "auc" in v}
            if not vals:
                continue
            fig, ax = plt.subplots(figsize=(max(6, len(vals) * 0.8), 3.8))
            ax.bar(list(vals), list(vals.values()), color="#5e81ac")
            for i, v in enumerate(vals.values()):
                ax.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=8)
            ax.axhline(0.5, ls="--", color="gray", lw=1)
            ax.set_ylim(0.35, 1.0); ax.set_ylabel("AUC"); ax.tick_params(axis="x", rotation=25)
            ax.set_title(f"{ds}: signal AUCs (single signals / combined)")
            _save(fig, f"fig60_{ds}_signals.png")
        except Exception as e:
            print("other plot:", e)


def main():
    ensure_dirs()
    for fn in [plot_data, plot_main, plot_groups, plot_robustness, plot_transfer, plot_exp, plot_other]:
        try:
            fn()
        except Exception as e:  # keep producing whatever is possible
            import traceback
            print(f"[plots] {fn.__name__} failed: {type(e).__name__}: {e}")
            traceback.print_exc()


if __name__ == "__main__":
    main()
