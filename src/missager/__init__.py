"""Missager: daily paper triage feed."""

import argparse
from pathlib import Path

import httpx

from . import arxiv_html, cards, config, db, pdfs, scoring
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


def build_cards(conn, client: httpx.Client, n: int, cache_dir: Path) -> None:
    """Cards for the top-n ranked papers that don't have one yet.
    Full text: arXiv HTML first (small, sectioned), PDF as fallback, abstract as last resort."""
    for s, f in scoring.rank(conn, n):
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
        card = cards.build(abstract, body)
        db.save_card(conn, f.key, card.to_dict() | {"via": via})
        filled = sum(bool(getattr(card, k)) for k in ("contributions", "key_result", "limitations"))
        print(f"  {via:8} {filled}/3 slots  {f.title[:70]}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="missager")
    parser.add_argument("command", choices=["collect", "rank", "cards"])
    parser.add_argument("--db", type=Path, default=Path("data/missager.db"))
    parser.add_argument("--only", choices=list(COLLECTORS), action="append")
    parser.add_argument("-n", type=int, default=15, help="how many cards to show (rank)")
    args = parser.parse_args()

    conn = db.connect(args.db)
    if args.command == "cards":
        with httpx.Client(headers={"User-Agent": "missager/0.1 (personal research digest)"},
                          timeout=30, follow_redirects=True) as client:
            build_cards(conn, client, args.n, args.db.parent / "fulltext")
        return
    if args.command == "rank":
        for s, f in scoring.rank(conn, args.n):
            where = f"lab:{f.lab}" if f.lab else ("hf" if f.on_hf else "arxiv")
            print(f"{s:6.2f}  {f.age_days:5.1f}d  {where:20}  {f.title[:80]}")
        return

    cfg = config.load()
    headers = {"User-Agent": "missager/0.1 (personal research digest)"}
    with httpx.Client(headers=headers, timeout=30, follow_redirects=True) as client:
        for name in args.only or COLLECTORS:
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
