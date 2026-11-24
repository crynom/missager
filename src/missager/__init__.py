"""Missager: daily paper triage feed."""

import argparse
from pathlib import Path

import httpx

from . import db
from .collectors import arxiv, hf_daily

COLLECTORS = {"hf_daily": hf_daily.collect, "arxiv": arxiv.collect}


def main() -> None:
    parser = argparse.ArgumentParser(prog="missager")
    parser.add_argument("command", choices=["collect"])
    parser.add_argument("--db", type=Path, default=Path("data/missager.db"))
    parser.add_argument("--only", choices=list(COLLECTORS), action="append")
    args = parser.parse_args()

    conn = db.connect(args.db)
    headers = {"User-Agent": "missager/0.1 (personal research digest)"}
    with httpx.Client(headers=headers, timeout=30, follow_redirects=True) as client:
        for name in args.only or COLLECTORS:
            try:
                items = COLLECTORS[name](client)
            except httpx.HTTPError as exc:
                # One source being down shouldn't sink the whole daily run.
                print(f"{name}: failed ({exc})")
                continue
            new, merged = db.save(conn, items)
            print(f"{name}: {len(items)} fetched, {new} new, {merged} already known")
