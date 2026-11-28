"""Card tags, from facts where possible and the LLM only where judgment is unavoidable.

Measured against reviewer labels on 15 papers (2026-11-28): asking the 8B model to apply the
tag definitions directly was right on 20/45 decisions (it tags nearly everything); ranking a
batch per tag, 30/45 (mostly by saying no). These rules: 38/45. Caveat: the rules were shaped
on those same 15 papers, so expect lower on new days.

    work           a topic keyword (sources.toml [tag_rules] work_keywords) in title or abstract
    implementable  full text available and no heavy-compute cue (large pretraining, GPU-hours,
                   datacenter GPUs, full fine-tuning, training from scratch)
    frontier       posted by a major lab's blog, OR the LLM classifies the main contribution as a
                   general model / architecture / training method AND it trains at scale
"""

import re
import sqlite3

# Heavy-compute cues: reproducing this needs more than one consumer GPU.
HEAVY = re.compile(
    r"\b(pre-?train(ing|ed on)\b|\d+(\.\d+)?\s?[BT][- ]?tokens?|GPU[- ]hours?|"
    r"\d+\s?(x\s?)?(H100|H200|B200|A800|A100)s?\b|(H100|H200|B200|A800|A100)\s?GPUs|"
    r"\b\d{2,}\s?GPUs|full(y)? fine-?tun\w*|from scratch|trillion)", re.I)
# Labs whose own blog posts count as frontier by definition.
MAJOR_LABS = {"openai", "deepmind", "anthropic", "meta_ai", "google_research"}

CATEGORY_PROMPT = """Classify the MAIN contribution of this AI paper into exactly one category:
A. general: a new general-purpose model, architecture, scaling result, or training / reasoning method for foundation models (useful across many tasks)
B. evaluation: a benchmark, dataset, evaluation method, or empirical study of existing models
C. application: a system, pipeline or method for one specific domain or task (e.g. medicine, video editing, documents, robotics, 3D, matting), including agent systems built on existing models

Title: {title}
Abstract: {abstract}

Answer with JSON only: {{"category": "A" or "B" or "C"}}"""


def keyword_regex(keywords: list[str]) -> re.Pattern | None:
    """Each keyword matches at a word start, any ending: "rerank" finds "reranking"."""
    if not keywords:
        return None
    return re.compile(r"\b(" + "|".join(re.escape(k) for k in keywords) + r")\w*", re.I)


def heavy_cues(full_text: str) -> int:
    return len(HEAVY.findall(full_text))


def category(model, title: str, abstract: str) -> str | None:
    """'A' / 'B' / 'C', or None if the model is unavailable or answered badly."""
    if not model:
        return None
    answer = model.json(CATEGORY_PROMPT.format(title=title, abstract=abstract[:3000]))
    cat = str((answer or {}).get("category", "")).strip()[:1].upper()
    return cat if cat in ("A", "B", "C") else None


def tags_for(conn: sqlite3.Connection, key: str, card: dict, signals: dict, model,
             work_re: re.Pattern | None, full_text: str | None) -> tuple[list[str], dict]:
    """(tags, facts) for one paper. `facts` is cached on the card so the LLM runs once per paper."""
    title, abstract = conn.execute("SELECT title, abstract FROM papers WHERE key = ?", (key,)).fetchone()
    facts = dict(card.get("tag_facts", {}))
    if "heavy" not in facts and full_text:
        facts["heavy"] = heavy_cues(full_text)
    if facts.get("category") is None:
        facts["category"] = category(model, title, abstract)

    tags = []
    if work_re and work_re.search(f"{title} {abstract}"):
        tags.append("work")
    if "heavy" in facts and facts["heavy"] == 0:  # no full text = can't judge = no tag
        tags.append("implementable")
    if signals.get("lab") in MAJOR_LABS or (facts.get("category") == "A" and facts.get("heavy", 0) >= 1):
        tags.append("frontier")
    return sorted(tags), facts
