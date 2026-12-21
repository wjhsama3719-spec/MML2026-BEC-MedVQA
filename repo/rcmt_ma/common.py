"""Shared utilities: normalisation, correctness, answer-format features, JSON IO."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

WORD_RE = re.compile(r"[a-z0-9]+")

# Small English function-word list used only for the open-ended "gold word
# coverage" metric.  Content words (including numbers) are kept.
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "to", "in", "on", "at", "for", "with", "by", "from", "as", "and",
    "or", "but", "this", "that", "these", "those", "there", "here", "it",
    "its", "his", "her", "their", "our", "your", "my", "i", "you", "he",
    "she", "they", "we", "do", "does", "did", "has", "have", "had", "can",
    "could", "should", "would", "will", "may", "might", "me", "him", "them",
    "us", "into", "than", "then", "so", "if", "not", "no", "yes",
}

# Hedging / uncertainty words.  The list is deliberately conservative: a
# confident crisp answer (e.g. "yes", "liver", "cardiomegaly") never triggers it.
HEDGE_PATTERNS = [
    "maybe", "possibly", "probably", "perhaps", "likely", "unlikely",
    "uncertain", "unsure", "not sure", "may be", "might be", "could be",
    "it appears", "appears to", "appear to", "suggests", "suggest",
    "cannot", "can not", "can't", "unable", "hard to", "difficult to",
    "unclear", "not clear", "not certain", "not known", "unknown",
    "no idea", "it depends", "depending", "presumably", "seems", "seem to",
    "looks like", "not possible", "impossible", "hardly", "barely",
    "possible", "potentially",
]

# Words that often make an answer look "confident" when it starts with them.
YES_WORDS = {"yes", "yeah", "yep", "correct", "true"}
NO_WORDS = {"no", "nope", "nah", "false", "incorrect"}


def norm_text(s: Any) -> str:
    """Lower-case, strip punctuation, collapse whitespace."""
    if s is None:
        return ""
    s = str(s).lower()
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def words(s: Any) -> list[str]:
    return WORD_RE.findall(str(s or "").lower())


def content_words(s: Any) -> list[str]:
    ws = words(s)
    out = []
    for w in ws:
        if w in STOPWORDS:
            continue
        if len(w) < 2 and not w.isdigit():
            continue
        out.append(w)
    return out


def polarity(s: Any) -> str:
    """Polarity label of one answer: 'yes' / 'no' / 'phrase'.

    Polarity rather than first-token matching: look at the first six words
    for a yes/no cue (an answer like "The image shows ... No ..." still gets
    its polarity).  This is the definition used for self-consistency and
    cross-model agreement.
    """
    ws = words(s)
    for w in ws[:6]:
        if w in YES_WORDS:
            return "yes"
        if w in NO_WORDS:
            return "no"
    return "phrase"


def mode_share(labels: Iterable[str]) -> float:
    labels = list(labels)
    if not labels:
        return 0.0
    c = Counter(labels)
    return max(c.values()) / len(labels)


def label_distribution(labels: Iterable[str]) -> dict:
    labels = list(labels)
    c = Counter(labels)
    n = max(1, len(labels))
    return {"mode_share": max(c.values()) / n if labels else 0.0,
            "yes_frac": c.get("yes", 0) / n,
            "no_frac": c.get("no", 0) / n,
            "phrase_frac": c.get("phrase", 0) / n}


def gold_word_coverage(gold: Any, pred: Any) -> float:
    gw = content_words(gold)
    if not gw:
        return 0.0
    pw = set(words(pred))
    hit = sum(1 for w in gw if w in pw)
    return hit / len(gw)


def is_correct(answer_type: Any, gold: Any, pred: Any, threshold: float = 0.6) -> bool:
    """Judge one prediction.

    CLOSED: yes/no polarity matching (gold starts with yes/no -> corresponding
            polarity word among the first six words of the prediction).
    OPEN:   gold content-word coverage >= threshold (default 0.6).
    """
    at = str(answer_type or "").strip().upper()
    gold_pol = polarity(gold)
    if at.startswith("CLOSED"):
        if gold_pol in ("yes", "no"):
            return polarity(pred) == gold_pol
        # fallback for unusual closed answers
        return gold_word_coverage(gold, pred) >= threshold
    return gold_word_coverage(gold, pred) >= threshold


def answer_type_for(answer: Any, question: Any = None) -> str:
    """Heuristic answer type when the source does not provide one."""
    a = norm_text(answer)
    if a in ("yes", "no"):
        return "CLOSED"
    return "OPEN"


def format_features(answer: Any) -> dict:
    """Behavioural answer-format channel.

    * starts with a crisp yes/no
    * normalised answer length (word count)
    * hedge / uncertainty wording
    """
    s = str(answer or "").strip()
    ws = words(s)
    low = " " + norm_text(s) + " "
    starts = 1 if (ws and (ws[0] in YES_WORDS or ws[0] in NO_WORDS)) else 0
    n = len(ws)
    hedge = 1 if any((" " + p + " ") in low or p in s.lower() for p in HEDGE_PATTERNS) else 0
    return {
        "fmt_starts_yn": starts,
        "fmt_nwords": n,
        "fmt_log_nwords": math.log1p(n),
        "fmt_hedge": hedge,
    }


# ----------------------------------------------------------------------------
# JSON / JSONL helpers
# ----------------------------------------------------------------------------
def save_json(path: Path | str, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def load_json(path: Path | str, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path | str) -> list[dict]:
    path = Path(path)
    out: list[dict] = []
    if not path.exists():
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                # tolerate a partially written last line after a crash
                continue
    return out


def append_jsonl(path: Path | str, rec: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()


def write_jsonl(path: Path | str, recs: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def stable_hash_int(*parts: Any, mod: int = 2**31 - 1) -> int:
    h = hashlib.md5(("|".join(str(p) for p in parts)).encode("utf-8")).hexdigest()
    return int(h[:12], 16) % mod


def dedupe_records(recs: list[dict], keys: tuple[str, ...] = ("id", "arm", "qtype")) -> list[dict]:
    """Drop duplicate prediction records, keeping first occurrence order."""
    seen = set()
    out = []
    for r in recs:
        key = tuple(r.get(k) for k in keys)
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")
