"""Missager: daily paper triage feed."""

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import httpx

from . import arxiv_html, cards, config, db, digest, explore, llm, pdfs, scoring
from .collectors import arxiv, github, hf_daily, labs

# Filled by the labs collector with every tag it sees, before filtering.
tags_seen: dict[str, set[str]] = {}

# Each collector gets the HTTP client and the parsed sources.toml.
COLLECTORS = {
    "hf_daily": lambda client, cfg: hf_daily.collect(client),
    "arxiv": lambda client, cfg: arxiv.collect(client, cfg["arxiv"]["categories"]),
    "labs": lambda client, cfg: labs.collect(client, cfg["labs"], tags_seen),
    "github": lambda client, cfg: github.collect(client, cfg["github"]["repos"]),
}


def _headline_chooser(cfg: dict):
    """The LLM's pick_headline, bound to a paper later; None if disabled or unreachable."""
    llm_cfg = cfg.get("llm", {})
    if not llm_cfg.get("enabled", False):
        return None
    model = llm.Ollama(llm_cfg.get("url", llm.DEFAULT_URL), llm_cfg.get("model", llm.DEFAULT_MODEL))
    if not model.available():
        print(f"  llm: {model.model} not reachable at {model.url}, using rules only")
        return None
    return model


def build_cards(conn, client: httpx.Client, targets: list, cache_dir: Path, cfg: dict) -> None:
    """Cards for the given papers (scoring.Features) that don't have one yet.
    Full text: arXiv HTML first (small, sectioned), PDF as fallback, abstract as last resort."""
    model = _headline_chooser(cfg)
    for f in targets:
        if db.has_card(conn, f.key):
            continue
        row = conn.execute("SELECT abstract, pdf_url FROM papers WHERE key = ?", (f.key,)).fetchone()
        abstract, pdf_url = row["abstract"], row["pdf_url"]
        body, via = None, "abstract"
        if f.key.startswith("arxiv:"):
            body = arxiv_html.fetch(client, f.key, cache_dir)
            via = "html" if body else via
        if not body and pdf_url:
            path = pdfs.fetch(client, f.key, pdf_url, cache_dir)
            if path:
                body, via = pdfs.text(path), "pdf"
        chooser = limit_chooser = None
        if model:
            chooser = lambda cands, t=f.title, a=abstract: model.pick_headline(t, a, cands)
            limit_chooser = lambda cands, t=f.title, a=abstract: model.pick_limitations(t, a, cands)
        card = cards.build(abstract, body, chooser, limit_chooser)
        db.save_card(conn, f.key, card.to_dict() | {"via": via})
        filled = sum(bool(getattr(card, k)) for k in ("contributions", "key_result", "limitations"))
        print(f"  {via:8} {filled}/3 slots  result:{card.key_result_by:5} limits:{card.limitations_by:5}"
              f"  {f.title[:56]}")


HEADERS = {"User-Agent": "missager/0.1 (personal research digest)"}
PUBLISHED = Path("digest")  # the folder GitHub Pages serves; only builds here count as shown


def collect(conn, cfg: dict, only: list[str] | None = None) -> None:
    with httpx.Client(headers=HEADERS, timeout=30, follow_redirects=True) as client:
        for name in only or COLLECTORS:
            try:
                items = COLLECTORS[name](client, cfg)
            except httpx.HTTPError as exc:
                # One source being down shouldn't sink the whole daily run.
                print(f"{name}: failed ({exc})")
                continue
            new, merged = db.save(conn, items)
            print(f"{name}: {len(items)} fetched, {new} new, {merged} already known")
        for source, tags in db.record_tags(conn, tags_seen).items():
            print(f"  NEW TAG on {source}: {', '.join(sorted(tags))}  (check filters.py)")


def make_digest(conn, cfg: dict, n: int, cache_dir: Path, out_dir: Path, record: bool = True) -> None:
    """Top n plus explore picks: cards (built only where missing), tags, then the JSON.
    Everything uses one clock reading and one ranking, so cards are built for exactly the
    papers the digest shows, even when the run crosses midnight."""
    now = datetime.now(timezone.utc)
    ranked = scoring.rank(conn, n, now)
    picks = explore.choose(conn, n, cfg.get("explore", {}).get("k", 0), now)
    targets = [f for _, f in ranked] + [it.features for it, _ in picks]
    with httpx.Client(headers=HEADERS, timeout=30, follow_redirects=True) as client:
        build_cards(conn, client, targets, cache_dir, cfg)
    model = _headline_chooser(cfg)  # same model, reused for tagging; None = rules-only tags
    result = digest.build(conn, ranked, model, cfg.get("tags", {}),
                          cfg.get("tag_rules", {}).get("work_keywords", []), cache_dir, picks, now)
    tagged = sum(bool(p["tags"]) for p in result["papers"])
    repeats = sum(p["times_shown"] > 0 for p in result["papers"])
    for p in digest.write(result, out_dir):
        print(f"wrote {p}  ({len(result['papers'])} papers incl. {len(picks)} explore, "
              f"{tagged} with tags, {repeats} shown on an earlier day)")
    # After writing, so a run that fails halfway doesn't count as having shown anything.
    if record:
        db.record_shown(conn, result, result["day"])
    else:
        print(f"  not recorded as shown: {out_dir} isn't the published digest folder")


def main() -> None:
    parser = argparse.ArgumentParser(prog="missager")
    parser.add_argument("command", choices=["collect", "rank", "cards", "digest", "daily",
                                            "import-votes"],
                        help="daily = collect, then digest; import-votes reads the viewer's "
                             "'Copy votes' JSON from --file (default: stdin)")
    parser.add_argument("--file", type=Path, help="votes JSON for import-votes")
    parser.add_argument("--db", type=Path, default=Path("data/missager.db"))
    parser.add_argument("--only", choices=list(COLLECTORS), action="append")
    parser.add_argument("-n", type=int, default=15, help="how many papers (rank/cards/digest)")
    parser.add_argument("--out", type=Path, default=PUBLISHED, help="where digest JSON goes; anywhere "
                        "other than the default is a preview and isn't recorded as shown")
    args = parser.parse_args()

    conn = db.connect(args.db)
    cfg = config.load()
    cache_dir = args.db.parent / "fulltext"
    if args.command == "cards":
        with httpx.Client(headers=HEADERS, timeout=30, follow_redirects=True) as client:
            build_cards(conn, client, [f for _, f in scoring.rank(conn, args.n)], cache_dir, cfg)
    elif args.command == "rank":
        for s, f in scoring.rank(conn, args.n):
            where = f"lab:{f.lab}" if f.lab else ("hf" if f.on_hf else "arxiv")
            seen = f"seen {f.times_shown}d" if f.times_shown else ""
            vote = f.vote or ""
            print(f"{s:6.2f}  {f.age_days:5.1f}d  {where:20}  {seen:8} {vote:5}  {f.title[:80]}")
    elif args.command == "collect":
        collect(conn, cfg, args.only)
    elif args.command == "digest":
        make_digest(conn, cfg, args.n, cache_dir, args.out, args.out.resolve() == PUBLISHED.resolve())
    elif args.command == "import-votes":
        raw = args.file.read_text(encoding="utf-8") if args.file else sys.stdin.read()
        new, dup, bad = db.import_votes(conn, json.loads(raw))
        counts = Counter(db.current_votes(conn).values())
        print(f"{new} new events, {dup} already imported, {bad} rejected; "
              f"current: {counts.get('up', 0)} up, {counts.get('down', 0)} down, "
              f"{counts.get('later', 0)} later")
    elif args.command == "daily":
        collect(conn, cfg, args.only)
        make_digest(conn, cfg, args.n, cache_dir, args.out, args.out.resolve() == PUBLISHED.resolve())
