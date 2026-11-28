"""Missager: daily paper triage feed."""

import argparse
from pathlib import Path

import httpx

from . import config, db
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


def main() -> None:
    parser = argparse.ArgumentParser(prog="missager")
    parser.add_argument("command", choices=["collect"])
    parser.add_argument("--db", type=Path, default=Path("data/missager.db"))
    parser.add_argument("--only", choices=list(COLLECTORS), action="append")
    args = parser.parse_args()

    conn = db.connect(args.db)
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
