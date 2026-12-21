"""Extra experiments requiring model calls: modality ablations, counterfactual image swap,
and knowledge injection on the KVQA subset.

Usage:
    python -m rcmt_ma.exp_extra --part all

Outputs (work/full/exp/):
  ablation_image.json        black image / "Describe the image." question swap
  counterfactual_organ.json  cross-organ image pairing
  kvqa_injection.json        retrieved triples concatenated into the prompt
"""
from __future__ import annotations

import argparse
import random
from collections import defaultdict

import numpy as np
from PIL import Image

from .common import is_correct, norm_text, read_jsonl, save_json, write_jsonl
from .dataset_io import load_questions
from .eval_common import pred_file, run_greedy
from .paths import DATA, EXP_DIR, WORK, ensure_dirs
from .stats_tests import auc, mcnemar_exact


def _sample_ids(n: int = 300, seed: int = 0) -> list[int]:
    qs = load_questions("slake")
    ids = sorted(int(q["id"]) for q in qs)
    return sorted(random.Random(seed).sample(ids, n))


def _base_accuracy_on(ids: list[int]) -> dict:
    m = {int(r["id"]): r for r in read_jsonl(pred_file("slake", "base"))}
    cs = [int(bool(m[i]["correct"])) for i in ids if i in m]
    return {"n": len(cs), "acc": float(np.mean(cs)) if cs else float("nan")}


def run_image_ablation(engine=None):
    ensure_dirs()
    ids = _sample_ids(300, 0)
    from .llava_med import make_engine
    if engine is None:
        engine = make_engine("slake", "base")

    def black_image(r):
        return Image.new("RGB", (336, 336), (0, 0, 0))

    run_greedy("slake", "base", suffix="_black", engine=engine, only_ids=ids,
               image_fn=black_image, quiet_every=10)
    run_greedy("slake", "base", suffix="_describe", engine=engine, only_ids=ids,
               question_fn=lambda r: "Describe the image.", max_new_override=24, quiet_every=10)

    base = {int(r["id"]): r for r in read_jsonl(pred_file("slake", "base"))}
    black = {int(r["id"]): r for r in read_jsonl(pred_file("slake", "base", "_black"))}
    desc = {int(r["id"]): r for r in read_jsonl(pred_file("slake", "base", "_describe"))}
    common = [i for i in ids if i in base and i in black and i in desc]
    yb = np.array([int(bool(base[i]["correct"])) for i in common])
    yk = np.array([int(bool(black[i]["correct"])) for i in common])
    yd = np.array([int(bool(desc[i]["correct"])) for i in common])
    res = {"sample": "300 random SLAKE English questions (random.Random(0).sample)", "n": len(common),
           "ids_seed": 0, "base_acc": float(yb.mean()), "black_acc": float(yk.mean()),
           "describe_acc": float(yd.mean()),
           "mcnemar_base_vs_black": mcnemar_exact(yb, yk),
           "mcnemar_base_vs_describe": mcnemar_exact(yb, yd),
           "delta_black": float(yk.mean() - yb.mean()), "delta_describe": float(yd.mean() - yb.mean()),
           "note": "base accuracy is on the same 300-question sample"}
    save_json(EXP_DIR / "ablation_image.json", res)
    print("[exp_extra] image ablation:", res, flush=True)
    return res


def run_counterfactual(engine=None):
    ensure_dirs()
    ids = _sample_ids(300, 0)
    qmap = {int(q["id"]): q for q in load_questions("slake")}
    allq = load_questions("slake")
    rng = random.Random(0)
    donors = {}
    for i in ids:
        q = qmap[i]
        loc = q.get("location")
        cand = [x for x in allq if x["image"] != q["image"] and (loc is None or x.get("location") != loc)]
        if not cand:
            cand = [x for x in allq if x["image"] != q["image"]]
        donors[i] = rng.choice(cand)["image_abs"]
    save_json(EXP_DIR / "counterfactual_donors.json", {str(k): v for k, v in donors.items()})
    from .llava_med import make_engine
    if engine is None:
        engine = make_engine("slake", "base")
    run_greedy("slake", "base", suffix="_organswap", engine=engine, only_ids=ids,
               image_fn=lambda r: donors[int(r["id"])], quiet_every=10)
    base = {int(r["id"]): r for r in read_jsonl(pred_file("slake", "base"))}
    swap = {int(r["id"]): r for r in read_jsonl(pred_file("slake", "base", "_organswap"))}
    common = [i for i in ids if i in base and i in swap]
    yb = np.array([int(bool(base[i]["correct"])) for i in common])
    ys = np.array([int(bool(swap[i]["correct"])) for i in common])
    flip_exact = np.mean([norm_text(base[i]["pred"]) != norm_text(swap[i]["pred"]) for i in common])
    from .common import polarity
    flip_pol = np.mean([polarity(base[i]["pred"]) != polarity(swap[i]["pred"]) for i in common])
    res = {"sample": "300 random SLAKE English questions (seed 0)", "n": len(common),
           "base_acc": float(yb.mean()), "swapped_acc": float(ys.mean()),
           "flip_rate_exact_norm": float(flip_exact), "flip_rate_polarity": float(flip_pol),
           "mcnemar": mcnemar_exact(yb, ys),
           "note": "each question is paired with a random image from a different organ/location"}
    save_json(EXP_DIR / "counterfactual_organ.json", res)
    print("[exp_extra] counterfactual:", res, flush=True)
    return res


def _load_kvqa():
    recs = []
    for r in read_jsonl(WORK / "slake_questions_all.jsonl"):
        if str(r.get("base_type")) == "kvqa" or str(r.get("content_type")) == "KG":
            rr = dict(r)
            rr["qtype"] = str(rr.get("answer_type", "OPEN")).strip()
            rr["image_abs"] = str(DATA / rr["image"])
            recs.append(rr)
    return recs


_REL_MAP = {
    "belong to": {"belong to", "part of", "属于"},
    "part of": {"belong to", "part of", "属于"},
    "function": {"function", "effect", "role", "can", "could", "be used for", "功能", "作用", "可以", "被用于"},
    "effect": {"function", "effect", "role", "can", "could", "be used for", "功能", "作用", "可以", "被用于"},
    "role": {"function", "effect", "role", "can", "could", "be used for", "功能", "作用", "可以", "被用于"},
    "treat": {"treat", "prevent", "治疗", "预防"},
    "prevent": {"treat", "prevent", "治疗", "预防"},
    "damage": {"damage", "伤害"},
    "symptom": {"symptom", "症状"},
    "cause": {"cause", "病因"},
}


def build_knowledge_text(q: dict, kg) -> str:
    """Very simple retrieval: explicit real tail if available + KG triples tied to
    the question's entities / location with the matching relation."""
    out = []
    triple = q.get("triple") or []
    loc = q.get("location")
    if len(triple) == 3 and triple[2] not in ("ktail", "_", "vhead", ""):
        out.append(f"{loc or 'entity'} {triple[1]} {triple[2]}")
    ents = set(kg.link(q.get("question", ""))) | set(kg.link(q.get("gold", "")))
    if loc:
        ents.add(str(loc))
    rel = str(triple[1]) if len(triple) == 3 else ""
    allowed = _REL_MAP.get(rel.lower(), {rel.lower()})
    lang_wanted = "zh" if q.get("q_lang") == "zh" else "en"
    cand = []
    for t in kg.triples:
        if t["lang"] != lang_wanted:
            continue
        subj = t["subject"]
        if subj not in ents:
            continue
        if len(t["object"]) > 160:
            continue
        score = (2 if t["relation"].lower() in allowed else 0) + (1 if loc and subj.lower() == str(loc).lower() else 0)
        cand.append((score, t))
    cand.sort(key=lambda x: -x[0])
    for sc, t in cand[:3]:
        out.append(f"{t['subject']} {t['relation']} {t['object']}")
    # dedupe keep order
    out = list(dict.fromkeys(out))
    return "; ".join(out)[:600]


def run_kvqa(engine=None):
    ensure_dirs()
    from .llava_med import make_engine
    from .data.slake_kg import load_kg_index
    if engine is None:
        engine = make_engine("slake", "base")
    kg = load_kg_index()
    recs = _load_kvqa()
    tex = {int(r["id"]): build_knowledge_text(r, kg) for r in recs}
    save_json(EXP_DIR / "kvqa_knowledge_text.json", {"n": len(recs),
                                                     "n_with_text": sum(1 for v in tex.values() if v),
                                                     "texts": {str(k): v for k, v in list(tex.items())[:50]}})
    run_greedy("slake", "base", suffix="_kvqa_base", records=recs, engine=engine,
               extra_fields={"kvqa": True}, quiet_every=20)

    def aug_question(r):
        t = tex[int(r["id"])]
        if not t:
            return r["question"]
        return r["question"].strip() + "\nRelevant knowledge: " + t

    run_greedy("slake", "base", suffix="_kvqa_inject", records=recs, engine=engine,
               question_fn=aug_question, extra_fields={"kvqa": True}, quiet_every=20)
    base = {int(r["id"]): r for r in read_jsonl(pred_file("slake", "base", "_kvqa_base"))}
    inj = {int(r["id"]): r for r in read_jsonl(pred_file("slake", "base", "_kvqa_inject"))}
    common = [i for i in base if i in inj]
    yb = np.array([int(bool(base[i]["correct"])) for i in common])
    yi = np.array([int(bool(inj[i]["correct"])) for i in common])
    real = []
    qmap = {int(q["id"]): q for q in recs}
    for i in common:
        tr = qmap[i].get("triple") or []
        if len(tr) == 3 and tr[2] not in ("ktail", "_", "vhead", ""):
            real.append(i)
    real_arr = np.array([i in set(real) for i in common])
    flips = np.mean([norm_text(base[i]["pred"]) != norm_text(inj[i]["pred"]) for i in common])
    res = {"n": len(common), "base_acc": float(yb.mean()), "inject_acc": float(yi.mean()),
           "flip_rate": float(flips), "mcnemar": mcnemar_exact(yb, yi),
           "n_real_knowledge": int(real_arr.sum()),
           "real_knowledge_base_acc": float(yb[real_arr].mean()) if real_arr.any() else None,
           "real_knowledge_inject_acc": float(yi[real_arr].mean()) if real_arr.any() else None,
           "n_with_any_text": int(sum(1 for i in common if tex.get(i)))}
    save_json(EXP_DIR / "kvqa_injection.json", res)
    print("[exp_extra] kvqa:", res, flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["all", "image", "counterfactual", "kvqa"])
    args = ap.parse_args()
    ensure_dirs()
    engine = None
    if args.part in ("all", "image"):
        from .llava_med import make_engine
        if engine is None:
            engine = make_engine("slake", "base")
        run_image_ablation(engine)
    if args.part in ("all", "counterfactual"):
        if engine is None:
            from .llava_med import make_engine
            engine = make_engine("slake", "base")
        run_counterfactual(engine)
    if args.part in ("all", "kvqa"):
        if engine is None:
            from .llava_med import make_engine
            engine = make_engine("slake", "base")
        run_kvqa(engine)


if __name__ == "__main__":
    main()
