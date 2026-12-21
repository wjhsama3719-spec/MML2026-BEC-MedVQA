"""Dual-track knowledge conflict stratification (pred track / gold track).

Six classes (prediction-answer track unless stated otherwise):
  knowledge_free    question links no entity and answer links no entity (not blind spot)
  blind_spot        question links no entity but the question type should rely on KG
                    (SLAKE content_type == "KG") -- defined by the question only
  missing           question links no entity but the answer does (incomplete alignment)
  no_answer_entity  question links entity, answer links none
  consistent        both sides link entities, graph distance <= 2 (same / 1-hop / shared neighbour)
  conflict          both sides link entities but neighbourhoods are disjoint

Distance tiers described in the record: same entity 0.0, one hop 0.2, shared
neighbourhood 0.5, disjoint 1.0.  We use these tiers as a graded severity.
"""
from __future__ import annotations

import argparse
import collections

from ..common import append_jsonl, read_jsonl, save_json, write_jsonl
from ..dataset_io import arm_slug, load_questions
from ..eval_common import pred_file
from ..paths import AUDIT_DIR, ensure_dirs
from .slake_kg import KGIndex, load_kg_index

CLASSES = ["knowledge_free", "no_answer_entity", "missing", "consistent", "conflict", "blind_spot"]
DISTANCE_TIER = {"consistent": {0: 0.0, 1: 0.2, 2: 0.5}, "conflict": 1.0}
# continuous scalar encoding used by the "joint (not stratified)" baseline
SCALAR_MAP = {"consistent": 1.0, "conflict": -1.0, "blind_spot": -1.0,
              "missing": 0.0, "no_answer_entity": 0.0, "knowledge_free": 0.0}
KNOWLEDGE_DEPENDENT_TYPES = {"KG"}


def classify(question: str, answer: str, content_type, kg: KGIndex) -> dict:
    qe = kg.link(question)
    ae = kg.link(answer)
    ct = str(content_type or "")
    if not qe:
        if ct in KNOWLEDGE_DEPENDENT_TYPES:
            return {"cls": "blind_spot", "qe": qe, "ae": ae, "min_hop": None, "tier": 1.0}
        if not ae:
            return {"cls": "knowledge_free", "qe": qe, "ae": ae, "min_hop": None, "tier": 0.0}
        return {"cls": "missing", "qe": qe, "ae": ae, "min_hop": None, "tier": 0.0}
    if not ae:
        return {"cls": "no_answer_entity", "qe": qe, "ae": ae, "min_hop": None, "tier": 0.0}
    best = None
    for a in qe[:12]:
        for b in ae[:12]:
            d = kg.hop_distance(a, b)
            if d is None:
                continue
            if best is None or d < best:
                best = d
            if best == 0:
                break
        if best == 0:
            break
    if best is None:
        return {"cls": "conflict", "qe": qe, "ae": ae, "min_hop": None, "tier": 1.0}
    cls = "consistent" if best <= 2 else "conflict"
    tier = DISTANCE_TIER["consistent"].get(best, 1.0)
    return {"cls": cls, "qe": qe, "ae": ae, "min_hop": best, "tier": tier}


def groups_file(dataset: str):
    return AUDIT_DIR / f"kg_groups_{dataset}.jsonl"


def build_groups(dataset: str, kg: KGIndex | None = None) -> list[dict]:
    """Compute kg_pred and kg_gold for every merged prediction record."""
    ensure_dirs()
    if kg is None:
        kg = load_kg_index()
    arms = ["base", "mmedpo"] if dataset != "pathvqa" else ["base"]
    qs = {int(q["id"]): q for q in load_questions(dataset)}
    rows = []
    for arm in arms:
        for r in read_jsonl(pred_file(dataset, arm)):
            q = qs[int(r["id"])]
            gp = classify(q["question"], r["pred"], q.get("content_type"), kg)
            gg = classify(q["question"], q["gold"], q.get("content_type"), kg)
            rows.append({
                "id": int(r["id"]), "arm": arm_slug(arm), "qtype": r["qtype"],
                "content_type": q.get("content_type"), "kg_pred": gp["cls"], "kg_gold": gg["cls"],
                "pred_min_hop": gp["min_hop"], "gold_min_hop": gg["min_hop"],
                "pred_tier": gp["tier"], "gold_tier": gg["tier"],
                "pred_entities": gp["ae"], "gold_entities": gg["ae"],
                "question_entities": gp["qe"],
            })
    write_jsonl(groups_file(dataset), rows)
    return rows


def summary(rows: list[dict]) -> dict:
    out = {}
    for track in ["kg_pred", "kg_gold"]:
        c = collections.Counter(r[track] for r in rows)
        out[track] = {"counts": {k: c.get(k, 0) for k in CLASSES},
                      "acc_by_class": {}, "n": len(rows)}
    for track in ["kg_pred", "kg_gold"]:
        for cls in CLASSES:
            sub = [r for r in rows if r[track] == cls]
            if sub:
                out[track]["acc_by_class"][cls] = {"n": len(sub), "acc": sum(bool(s.get("correct")) for s in sub) / len(sub)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="slake", choices=["slake", "vqarad_official", "pathvqa"])
    args = ap.parse_args()
    rows = build_groups(args.dataset)
    print(dataset_summary := collections.Counter(r["kg_pred"] for r in rows))
    print(collections.Counter(r["kg_gold"] for r in rows))
    save_json(AUDIT_DIR / f"kg_groups_{args.dataset}_stats.json",
              {"pred_counts": dict(collections.Counter(r["kg_pred"] for r in rows)),
               "gold_counts": dict(collections.Counter(r["kg_gold"] for r in rows)), "n": len(rows)})


if __name__ == "__main__":
    main()
