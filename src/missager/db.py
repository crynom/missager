"""SQLite storage: one row per paper, one row per sighting of it in a source."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .dedup import canonical_key
from .models import Item

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    key         TEXT PRIMARY KEY,        -- canonical_key(): 'arxiv:2611.28167', 'doi:...', 'title:...'
    title       TEXT NOT NULL,
    url         TEXT NOT NULL,
    authors     TEXT NOT NULL DEFAULT '[]',
    abstract    TEXT NOT NULL DEFAULT '',
    published   TEXT,
    pdf_url     TEXT,
    code_url    TEXT,
    first_seen  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sightings (
    source      TEXT NOT NULL,
    source_id   TEXT NOT NULL,
    paper_key   TEXT NOT NULL REFERENCES papers(key),
    signals     TEXT NOT NULL DEFAULT '{}',
    seen_at     TEXT NOT NULL,
    PRIMARY KEY (source, source_id)
);
CREATE INDEX IF NOT EXISTS sightings_paper ON sightings(paper_key);
CREATE TABLE IF NOT EXISTS cards (           -- extractive card per paper, built once
    paper_key   TEXT PRIMARY KEY REFERENCES papers(key),
    card        TEXT NOT NULL,               -- JSON: contributions, key_result, limitations, from_pdf
    built_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS votes (           -- every tap in the viewer, append-only
    paper_key   TEXT NOT NULL,
    vote        TEXT NOT NULL,               -- up / down / later / clear (= undo)
    at          TEXT NOT NULL,               -- when it was tapped (ISO, from the phone)
    digest      TEXT,                        -- generated_at of the digest it was shown in
    rank        INTEGER,                     -- position in that digest, 1 = top
    explore     INTEGER,                     -- 1 if shown as an explore pick
    explore_p   REAL,                        -- its probability of having been picked
    imported_at TEXT NOT NULL,
    PRIMARY KEY (paper_key, at)
);
CREATE TABLE IF NOT EXISTS shown (           -- every paper in every digest that was built
    paper_key   TEXT NOT NULL,
    digest      TEXT NOT NULL,               -- generated_at of that digest
    day         TEXT NOT NULL,               -- its local calendar day (what repeats count)
    rank        INTEGER NOT NULL,            -- position in that digest, 1 = top (as in votes)
    ranked_at   INTEGER,                     -- position in the full ranking (explore: below n)
    explore     INTEGER NOT NULL,            -- 1 if shown as an explore pick
    PRIMARY KEY (paper_key, digest)
);
CREATE INDEX IF NOT EXISTS shown_day ON shown(day);
CREATE TABLE IF NOT EXISTS tags (            -- every tag a source has used, before filtering
    source      TEXT NOT NULL,
    tag         TEXT NOT NULL,
    first_seen  TEXT NOT NULL,
    PRIMARY KEY (source, tag)
);
"""


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    _add_missing_columns(conn)
    return conn


# Columns added after a table first shipped. CREATE TABLE IF NOT EXISTS leaves an existing
# table as it was, so databases created earlier get these added here, once.
_LATER_COLUMNS = {"votes": [("explore", "INTEGER"), ("explore_p", "REAL")]}


def _add_missing_columns(conn: sqlite3.Connection) -> None:
    for table, cols in _LATER_COLUMNS.items():
        have = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        for name, decl in cols:
            if name not in have:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")
    conn.commit()


VALID_VOTES = {"up", "down", "later", "clear"}


def import_votes(conn: sqlite3.Connection, export: dict) -> tuple[int, int, int]:
    """Store events from the viewer's "Copy votes" JSON. Returns (new, already had, rejected).
    Re-importing the same export is harmless: (paper, tap time) identifies an event."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    new = dup = bad = 0
    with conn:
        for e in export.get("events", []):
            if not (isinstance(e, dict) and e.get("vote") in VALID_VOTES
                    and isinstance(e.get("key"), str) and isinstance(e.get("at"), str)):
                bad += 1
                continue
            rank = e.get("rank") if isinstance(e.get("rank"), int) else None
            explore_p = e.get("explore_p") if isinstance(e.get("explore_p"), (int, float)) else None
            cur = conn.execute(
                "INSERT OR IGNORE INTO votes (paper_key, vote, at, digest, rank, explore, explore_p,"
                " imported_at) VALUES (?,?,?,?,?,?,?,?)",
                (e["key"], e["vote"], e["at"], e.get("digest"), rank,
                 int(bool(e.get("explore"))), explore_p, now))
            new += cur.rowcount
            dup += 1 - cur.rowcount
    return new, dup, bad


def current_votes(conn: sqlite3.Connection) -> dict[str, str]:
    """Each paper's latest vote, with undone votes ("clear") dropped."""
    latest: dict[str, str] = {}
    for key, vote in conn.execute("SELECT paper_key, vote FROM votes ORDER BY at"):
        latest[key] = vote
    return {k: v for k, v in latest.items() if v != "clear"}


def record_shown(conn: sqlite3.Connection, digest: dict, day: str) -> int:
    """Remember which papers a digest showed, so tomorrow's ranking knows what's a repeat.
    Like the dated digest file, a day keeps only its last build: a rebuild replaces that
    day's rows, so test builds and redone runs don't count papers nobody was shown.
    Returns the rows written."""
    with conn:
        conn.execute("DELETE FROM shown WHERE day = ?", (day,))
        cur = conn.executemany(
            "INSERT OR IGNORE INTO shown (paper_key, digest, day, rank, ranked_at, explore)"
            " VALUES (?,?,?,?,?,?)",
            [(p["key"], digest["generated_at"], day, i, p.get("ranked_at"), int(bool(p.get("explore"))))
             for i, p in enumerate(digest["papers"], 1)])
    return cur.rowcount


def has_card(conn: sqlite3.Connection, key: str) -> bool:
    return conn.execute("SELECT 1 FROM cards WHERE paper_key = ?", (key,)).fetchone() is not None


def save_card(conn: sqlite3.Connection, key: str, card: dict) -> None:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with conn:
        conn.execute("INSERT OR REPLACE INTO cards (paper_key, card, built_at) VALUES (?,?,?)",
                     (key, json.dumps(card), now))


def record_tags(conn: sqlite3.Connection, tags: dict[str, set[str]]) -> dict[str, set[str]]:
    """Remember every tag a source has used, kept posts or not; return the ones never
    seen before. A source's first run returns nothing: with no history, all are "new"."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    fresh = {}
    with conn:
        for source, found in tags.items():
            seen = {r[0] for r in conn.execute("SELECT tag FROM tags WHERE source = ?", (source,))}
            if seen and found - seen:
                fresh[source] = found - seen
            conn.executemany("INSERT OR IGNORE INTO tags (source, tag, first_seen) VALUES (?,?,?)",
                             [(source, t, now) for t in found])
    return fresh


def save(conn: sqlite3.Connection, items: list[Item]) -> tuple[int, int]:
    """Store items; returns (new papers, duplicate sightings merged into existing papers)."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    new = merged = 0
    with conn:
        for it in items:
            key = canonical_key(it)
            cur = conn.execute(
                "INSERT OR IGNORE INTO papers (key, title, url, authors, abstract, published,"
                " pdf_url, code_url, first_seen) VALUES (?,?,?,?,?,?,?,?,?)",
                (key, it.title, it.url, json.dumps(it.authors), it.abstract, it.published,
                 it.pdf_url, it.code_url, now),
            )
            if cur.rowcount:
                new += 1
            else:
                merged += 1
                # A later source may know things the first one didn't (e.g. HF knows the repo).
                conn.execute(
                    "UPDATE papers SET code_url = COALESCE(code_url, ?), pdf_url = COALESCE(pdf_url, ?),"
                    " abstract = CASE WHEN abstract = '' THEN ? ELSE abstract END WHERE key = ?",
                    (it.code_url, it.pdf_url, it.abstract, key),
                )
            # Re-sighting from the same source refreshes its signals (upvotes keep climbing).
            conn.execute(
                "INSERT INTO sightings (source, source_id, paper_key, signals, seen_at) VALUES (?,?,?,?,?)"
                " ON CONFLICT(source, source_id) DO UPDATE SET signals = excluded.signals,"
                " seen_at = excluded.seen_at",
                (it.source, it.source_id, key, json.dumps(it.signals), now),
            )
    return new, merged
