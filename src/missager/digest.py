"""The daily digest: top-ranked papers with their cards and tags, written as static JSON.

GitHub Pages serves the JSON next to the viewer page (index.html), so the phone needs no
backend: the daily job writes digest/latest.json (plus a dated copy) and pushes the repo.
"""

import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from . import cards, db, pdfs, scoring, tagging

SCHEMA_VERSION = 3  # 2: ranked_at, explore, explore_p per paper; 3: day, times_shown

# Display-only cleanup of LaTeX left in abstracts and arXiv HTML ("21\%~\rightarrow~56\%",
# "256times256", "\leq 10B"). The DB keeps the verbatim text; only the digest is tidied.
_LATEX = [
    # (?![a-zA-Z]) not \b: "\leq10B" has no word boundary between "q" and "1".
    (r"\\?rightarrow|\\to(?![a-zA-Z])", "→"), (r"\\?leftarrow", "←"), (r"\\leq?(?![a-zA-Z])", "≤"),
    (r"\\geq?(?![a-zA-Z])", "≥"), (r"\\approx(?![a-zA-Z])|\\sim(?![a-zA-Z])", "≈"),
    (r"\\pm(?![a-zA-Z])", "±"), (r"\\times(?![a-zA-Z])", "×"), (r"(?<=\d)times(?=\d)", "×"),
    (r"\\%", "%"), (r"\\,|\\;|\\!|~", " "), (r"\\(?:text|mathrm|mathbf|textbf|emph)\{([^}]*)\}", r"\1"),
    (r"\$", ""), (r"\^\{([^}]*)\}", r"^\1"), (r"_\{([^}]*)\}", r"_\1"),
]


def clean(s: str) -> str:
    for pattern, repl in _LATEX:
        s = re.sub(pattern, repl, s)
    return re.sub(r"\s{2,}", " ", s).strip()


def _signals(conn: sqlite3.Connection, key: str) -> dict:
    """Raw, human-readable signals (the scaled ones in scoring.Features are for ranking)."""
    out: dict = {"sources": []}
    for source, sig in conn.execute("SELECT source, signals FROM sightings WHERE paper_key = ?", (key,)):
        sig = json.loads(sig)
        out["sources"].append(source)
        if source == "hf_daily":
            out.update(upvotes=sig.get("upvotes", 0), comments=sig.get("comments", 0),
                       github_stars=sig.get("github_stars"))
        elif source.startswith("lab:"):
            out["lab"] = source.removeprefix("lab:")
    out["sources"].sort()
    return out


def _full_text(cache_dir: Path | None, key: str) -> str | None:
    """The paper's own text (no related work or bibliography) from the fulltext cache, if any."""
    if not cache_dir:
        return None
    stem = key.replace(":", "_")
    txt, pdf = cache_dir / f"{stem}.txt", cache_dir / f"{stem}.pdf"
    if txt.exists() and txt.stat().st_size:
        raw = txt.read_text(encoding="utf-8")
    elif pdf.exists():
        raw = pdfs.text(pdf)
    else:
        return None
    secs = cards.split_sections(raw)
    return "\n".join(v for k, v in secs.items() if k not in ("related", "background"))


def tag_papers(conn: sqlite3.Connection, papers: list[dict], cards_by_key: dict, model,
               work_keywords: list[str], cache_dir: Path | None) -> None:
    """Fill each paper's "tags" in place (see tagging.py); LLM facts are cached on the card."""
    work_re = tagging.keyword_regex(work_keywords)
    for p in papers:
        card = cards_by_key.get(p["key"], {})
        tags, facts = tagging.tags_for(conn, p["key"], card, p["signals"], model, work_re,
                                       _full_text(cache_dir, p["key"]))
        p["tags"] = tags
        if card and facts != card.get("tag_facts"):
            db.save_card(conn, p["key"], card | {"tag_facts": facts})


def build(conn: sqlite3.Connection, ranked: list, model=None, tag_defs: dict | None = None,
          work_keywords: list[str] | None = None, cache_dir: Path | None = None,
          explore_picks: list | None = None, now: datetime | None = None) -> dict:
    """The ranked papers ((score, Features) pairs from scoring.rank), then any explore picks
    ((explore.PoolItem, probability) pairs) after them. The caller ranks once and passes the
    same list here that it built cards for. Every entry says whether it is an explore pick
    and where it sits in the full ranking, so votes can later be told apart:
    liked-because-shown-first vs. liked-anyway."""
    now = now or datetime.now(timezone.utc)
    main = [(score, f, i + 1, None) for i, (score, f) in enumerate(ranked)]
    extra = [(it.score, it.features, it.rank, p) for it, p in (explore_picks or [])]
    papers, cards_by_key = [], {}
    for score, f, ranked_at, explore_p in main + extra:
        row = conn.execute(
            "SELECT url, pdf_url, code_url, authors, published FROM papers WHERE key = ?",
            (f.key,)).fetchone()
        card_row = conn.execute("SELECT card FROM cards WHERE paper_key = ?", (f.key,)).fetchone()
        card = json.loads(card_row[0]) if card_row else {}
        cards_by_key[f.key] = card
        authors = json.loads(row["authors"])
        papers.append({
            "key": f.key,
            "title": f.title,
            "url": row["url"],
            "pdf_url": row["pdf_url"],
            "code_url": row["code_url"],
            "authors": authors[:4],
            "n_authors": len(authors),
            "published": row["published"],
            "age_days": round(f.age_days, 1),
            "score": round(score, 3),
            "signals": _signals(conn, f.key),
            "tags": [],  # filled by tag_papers below, across the whole batch
            "card": {k: [clean(s) for s in card.get(k, [])]
                     for k in ("contributions", "key_result", "limitations")},
            "card_source": card.get("via", "none"),  # html / pdf / abstract / none
            "ranked_at": ranked_at,  # position in the full ranking (explore picks: below n)
            "explore": explore_p is not None,
            "explore_p": round(explore_p, 6) if explore_p is not None else None,
            "times_shown": f.times_shown,  # earlier days it was in a digest
        })
    tag_papers(conn, papers, cards_by_key, model, work_keywords or [], cache_dir)
    return {
        "schema": SCHEMA_VERSION,
        "generated_at": now.isoformat(timespec="seconds"),  # UTC; votes refer to it
        "day": scoring.local_day(now),  # local calendar day: names the dated copy
        "tags": sorted(tag_defs or {}),
        "papers": papers,
    }


def write(digest: dict, out_dir: Path) -> list[Path]:
    """latest.json for the viewer, plus a dated copy so past digests can be compared later.
    The copy is named by local day: a rebuild later the same day replaces it, the next day's
    doesn't (by UTC date, a run at 00:30 overwrote the previous day's file)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / "latest.json", out_dir / f"{digest['day']}.json"]
    text = json.dumps(digest, ensure_ascii=False, indent=1)
    for p in paths:
        p.write_text(text, encoding="utf-8")
    return paths
