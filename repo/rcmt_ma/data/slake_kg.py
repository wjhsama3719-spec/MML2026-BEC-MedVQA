"""SLAKE knowledge graph index, entity linker, and question-set preparation.

KG.zip contains six EAV tables (organ / organ relation / disease, English and
Chinese).  Parsing them gives exactly 5,226 triples over 3,844 entities, the
numbers quoted in the experiment record.

Entity linking: longest-match forward scanning on a normalised alias index;
aliases are augmented by removing parentheses, taking parenthetical content,
and splitting on slashes / semicolons / commas.

CLI:
    python -m rcmt_ma.data.slake_kg
writes work/full/kg/{triples.jsonl,entities.json,alias_stats.json}, the
prepared question files, and work/full/data_stats.json.
"""
from __future__ import annotations

import collections
import csv
import io
import json
import re
import zipfile
from pathlib import Path

from ..paths import DATA, KG_DIR, SLAKE_KG_ZIP, SLAKE_IMAGES, SLAKE_TEST_JSON, WORK, ensure_dirs
from ..common import save_json, write_jsonl

EN_TABLES = ["KG/en_organ_rel.csv", "KG/en_organ.csv", "KG/en_disease.csv"]
ZH_TABLES = ["KG/organ_rel.csv", "KG/organ.csv", "KG/disease.csv"]

# semantic grouping of official KVQA relations (for visualisation only)
REL_GROUPS = {
    "function": ["effect", "function", "be used for", "role", "can", "could",
                 "功能", "被用于", "可以", "作用"],
    "anatomy": ["belong to", "part of", "属于"],
    "treatment": ["prevent", "treat", "预防", "治疗"],
    "harm": ["damage", "伤害"],
    "symptom": ["symptom", "症状"],
    "cause": ["cause", "病因"],
}


def load_triples() -> list[dict]:
    z = zipfile.ZipFile(SLAKE_KG_ZIP)
    triples: list[dict] = []
    for name in EN_TABLES:
        txt = z.read(name).decode("utf-8-sig", errors="replace")
        lines = txt.splitlines()
        for line in lines[1:]:
            if not line.strip():
                continue
            parts = line.split("#", 2)
            if len(parts) != 3:
                # malformed continuation lines are extremely rare; skip
                continue
            s, p, o = (x.strip() for x in parts)
            triples.append({"subject": s, "relation": p, "object": o, "lang": "en", "table": name.split("/")[-1]})
    for name in ZH_TABLES:
        txt = z.read(name).decode("utf-8-sig", errors="replace")
        rows = list(csv.reader(io.StringIO(txt)))
        for r in rows[1:]:
            if len(r) < 3 or not any(x.strip() for x in r):
                continue
            s, p, o = r[0].strip(), r[1].strip(), r[2].strip()
            triples.append({"subject": s, "relation": p, "object": o, "lang": "zh", "table": name.split("/")[-1]})
    return triples


def _norm_link(s: str) -> str:
    s = str(s or "").lower()
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _alias_variants(e: str) -> set[str]:
    e = str(e or "").strip()
    if not e:
        return set()
    raw = {e}
    # remove parenthetical content and keep the outside part
    if "(" in e:
        raw.add(re.sub(r"\([^)]*\)", " ", e))
        for m in re.findall(r"\(([^)]*)\)", e):
            raw.add(m)
    for sep in ["/", ";", ","]:
        if sep in e:
            raw.update(x.strip() for x in e.split(sep))
    out = set()
    for r in raw:
        n = _norm_link(r)
        if not n:
            continue
        # require alnum/CJK content
        core = n.replace(" ", "")
        if len(core) < 2:
            continue
        if len(n) > 64:
            continue
        out.add(n)
    return out


class KGIndex:
    def __init__(self, triples: list[dict]):
        self.triples = triples
        ents = set()
        for t in triples:
            ents.add(t["subject"])
            ents.add(t["object"])
        self.entities = sorted(ents)
        self.entity_index = {e: i for i, e in enumerate(self.entities)}
        self.alias_map: dict[str, set[int]] = collections.defaultdict(set)
        for i, e in enumerate(self.entities):
            for a in _alias_variants(e):
                self.alias_map[a].add(i)
        self.max_alias_len = max((len(a) for a in self.alias_map), default=0)
        # undirected adjacency over entity names
        self.adj: dict[str, set[str]] = collections.defaultdict(set)
        for t in triples:
            s, o = t["subject"], t["object"]
            if s == o:
                continue
            self.adj[s].add(o)
            self.adj[o].add(s)

    def link(self, text: str) -> list[str]:
        """Longest-match forward entity linking.  Returns entity names."""
        s = _norm_link(text)
        if not s:
            return []
        n = len(s)
        i = 0
        found: list[str] = []
        seen = set()
        while i < n:
            if s[i] == " ":
                i += 1
                continue
            best = None
            upper = min(self.max_alias_len, n - i)
            for L in range(upper, 0, -1):
                sub = s[i:i + L]
                if sub in self.alias_map:
                    # ASCII word boundaries
                    if sub[0].isascii() and sub[0].isalnum() and i > 0 and s[i - 1].isascii() and s[i - 1].isalnum():
                        continue
                    if sub[-1].isascii() and sub[-1].isalnum() and i + L < n and s[i + L].isascii() and s[i + L].isalnum():
                        continue
                    best = sub
                    break
            if best is not None:
                for idx in self.alias_map[best]:
                    e = self.entities[idx]
                    if e not in seen:
                        seen.add(e)
                        found.append(e)
                i += len(best)
            else:
                i += 1
        return found

    def hop_distance(self, a: str, b: str) -> int | None:
        """Graph distance between two entity names (0/1/2 or None if >2)."""
        if a == b:
            return 0
        if b in self.adj.get(a, set()):
            return 1
        na = self.adj.get(a, set())
        nb = self.adj.get(b, set())
        if na & nb:
            return 2
        return None


def build_kg() -> KGIndex:
    ensure_dirs()
    triples = load_triples()
    idx = KGIndex(triples)
    write_jsonl(KG_DIR / "triples.jsonl", triples)
    save_json(KG_DIR / "entities.json", idx.entities)
    save_json(KG_DIR / "alias_stats.json", {
        "n_triples": len(triples), "n_entities": len(idx.entities), "n_aliases": len(idx.alias_map),
        "max_alias_len": idx.max_alias_len,
        "tables": dict(collections.Counter(t["table"] for t in triples)),
        "languages": dict(collections.Counter(t["lang"] for t in triples)),
    })
    return idx


def load_kg_index() -> KGIndex:
    p = KG_DIR / "triples.jsonl"
    if not p.exists():
        return build_kg()
    triples = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                triples.append(json.loads(line))
    return KGIndex(triples)


# ----------------------------------------------------------------------------
def _load_test():
    return json.loads(Path(SLAKE_TEST_JSON).read_text(encoding="utf-8"))


def prepare_questions():
    """Write normalised SLAKE question files (English eval subset + all test)."""
    ensure_dirs()
    test = _load_test()
    all_recs, en_recs = [], []
    missing_images = 0
    for r in test:
        rel = "slake/images/imgs/" + str(r["img_name"])
        if not (DATA / rel).exists():
            missing_images += 1
        rec = {
            "id": int(r["qid"]),
            "question": str(r["question"]).strip(),
            "gold": str(r["answer"]).strip(),
            "answer_type": str(r["answer_type"]).strip(),
            "content_type": r.get("content_type"),
            "base_type": r.get("base_type"),
            "q_lang": r.get("q_lang"),
            "location": r.get("location"),
            "modality": r.get("modality"),
            "triple": r.get("triple"),
            "image": rel,
        }
        all_recs.append(rec)
        if r.get("q_lang") == "en":
            en_recs.append(rec)
    write_jsonl(WORK / "slake_questions_all.jsonl", all_recs)
    write_jsonl(WORK / "slake_questions_en.jsonl", en_recs)
    print(f"[slake] all={len(all_recs)} en={len(en_recs)} missing_images={missing_images}", flush=True)
    return all_recs, en_recs


def data_stats(idx: KGIndex | None = None) -> dict:
    """Coverage / distribution statistics used by the data-visualisation plots."""
    if idx is None:
        idx = load_kg_index()
    test = _load_test()
    content_dist = collections.Counter(r["content_type"] for r in test)
    lang_dist = collections.Counter(r["q_lang"] for r in test)
    # entity hit rate by (language, answer_type)
    hit = collections.defaultdict(lambda: [0, 0])
    overall = [0, 0]
    for r in test:
        at = str(r["answer_type"]).strip()
        lang = r["q_lang"]
        qe = idx.link(r["question"])
        ae = idx.link(r["answer"])
        h = bool(qe or ae)
        hit[(lang, at)][0] += int(h); hit[(lang, at)][1] += 1
        overall[0] += int(h); overall[1] += 1
    hit_table = {f"{k[0]}|{k[1]}": {"hit": v[0], "n": v[1], "rate": v[0] / max(1, v[1])} for k, v in hit.items()}
    by_lang = collections.defaultdict(lambda: [0, 0])
    for (lang, at), v in hit.items():
        by_lang[lang][0] += v[0]; by_lang[lang][1] += v[1]
    stats = {
        "n_test": len(test), "n_images": len(set(r["img_name"] for r in test)),
        "content_type": dict(content_dist.most_common()),
        "q_lang": dict(lang_dist),
        "languages": lang_dist,
        "hit_overall": {"hit": overall[0], "n": overall[1], "rate": overall[0] / max(1, overall[1])},
        "hit_by_lang": {k: {"hit": v[0], "n": v[1], "rate": v[0] / max(1, v[1])} for k, v in by_lang.items()},
        "hit_by_lang_type": hit_table,
    }
    # KVQA relation distribution
    kv = [r for r in test if r.get("base_type") == "kvqa"]
    rel = collections.Counter(str(r["triple"][1]) for r in kv)
    group = collections.Counter()
    for k, v in rel.items():
        g = "other"
        for gg, names in REL_GROUPS.items():
            if k in names:
                g = gg
                break
        group[g] += v
    stats["kvqa"] = {"n": len(kv), "relations": dict(rel), "groups": dict(group)}
    # answer type / base type counts and trailing-space check
    trailing = sum(1 for r in _load_test() if r["answer_type"] != r["answer_type"].strip())
    stats["answer_type_raw_trailing_space"] = trailing
    save_json(WORK / "data_stats.json", stats)
    return stats


def main():
    ensure_dirs()
    idx = build_kg()
    all_recs, en_recs = prepare_questions()
    stats = data_stats(idx)
    print(json.dumps({k: stats[k] for k in ["n_test", "n_images", "hit_overall", "hit_by_lang"]}, ensure_ascii=False))
    print("content_type:", stats["content_type"])
    print("kvqa groups:", stats["kvqa"]["groups"])


if __name__ == "__main__":
    main()
