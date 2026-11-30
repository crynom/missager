"""Scoring: turn each paper's sightings into features, then into one number to rank by.

Two steps, kept apart on purpose:
    features()  facts, measured and scaled to 0..1 (no opinions here)
    score()     your weighting of those facts (all the opinions live here)
Phase 3 tunes score() from your votes; features() should rarely change.

rank() then applies your votes and the digest history (issue #1, repeated cards): papers
voted "Not for me" never come back, and repeat_factor() scales papers already shown.
"""

import json
import math
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone

from . import db

# Caps for log scaling, picked from the data on 2026-11-28:
# HF upvotes median 5, 90th percentile 47, max 134; GitHub stars mostly < 110, a few > 2000.
UPVOTE_CAP = 100
STAR_CAP = 1000


def _log_scale(x: float | None, cap: float) -> float:
    """0 -> 0.0, cap or more -> 1.0, log in between (so 5 -> 0.39, 47 -> 0.84 upvotes)."""
    if not x or x <= 0:
        return 0.0
    return min(1.0, math.log1p(x) / math.log1p(cap))


@dataclass
class Features:
    """Everything known about one paper, each value already scaled."""

    key: str
    title: str
    age_days: float  # days since published (or first seen, if the source gave no date)
    upvotes: float  # 0..1, log-scaled HF upvotes; 0.0 if not on HF
    comments: int  # raw HF comment count (0..~6 in practice)
    stars: float  # 0..1, log-scaled GitHub stars of the linked repo; 0.0 if none
    on_hf: bool  # featured on HF Daily Papers (a human curator picked it)
    has_code: bool  # a code repository is linked
    lab: str | None  # e.g. "openai" if a lab blog posted about it, else None
    n_sources: int  # how many distinct sources saw it (1 = only one)
    is_release: bool  # a GitHub release, not a paper
    times_shown: int  # earlier days (before today) it was in a digest, main list or explore
    vote: str | None  # your current vote: "up", "down" or "later"; None if none or undone


def local_day(now: datetime) -> str:
    """The calendar day on this machine's clock, e.g. "2026-11-30". A run at 00:30 belongs
    to the new day, as you'd expect; the UTC date would still say yesterday."""
    return now.astimezone().date().isoformat()


def _age_days(published: str | None, first_seen: str, now: datetime) -> float:
    raw = published or first_seen
    try:
        when = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        when = datetime.fromisoformat(first_seen)
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (now - when).total_seconds() / 86400)


def features(conn: sqlite3.Connection, now: datetime | None = None) -> list[Features]:
    now = now or datetime.now(timezone.utc)
    rows = conn.execute(
        "SELECT p.key, p.title, p.published, p.first_seen, p.code_url,"
        " json_group_array(json_object('source', s.source, 'signals', json(s.signals))) AS seen"
        " FROM papers p JOIN sightings s ON s.paper_key = p.key GROUP BY p.key"
    ).fetchall()
    # Days count once however many times the digest was rebuilt that day; today is left
    # out, so rebuilding today's digest gives the same ranking.
    shown = dict(conn.execute(
        "SELECT paper_key, COUNT(DISTINCT day) FROM shown WHERE day < ? GROUP BY paper_key",
        (local_day(now),)).fetchall())
    votes = db.current_votes(conn)

    out = []
    for r in rows:
        seen = json.loads(r["seen"])
        sources = {s["source"] for s in seen}
        hf = next((s["signals"] for s in seen if s["source"] == "hf_daily"), {})
        lab = next((s["source"].removeprefix("lab:") for s in seen if s["source"].startswith("lab:")), None)
        out.append(Features(
            key=r["key"],
            title=r["title"],
            age_days=_age_days(r["published"], r["first_seen"], now),
            upvotes=_log_scale(hf.get("upvotes"), UPVOTE_CAP),
            comments=hf.get("comments", 0),
            stars=_log_scale(hf.get("github_stars"), STAR_CAP),
            on_hf="hf_daily" in sources,
            has_code=r["code_url"] is not None,
            lab=lab,
            n_sources=len(sources),
            is_release="github" in sources,
            times_shown=shown.get(r["key"], 0),
            vote=votes.get(r["key"]),
        ))
    return out


def score(f: Features) -> float:
    """
        Higher = shown earlier. Return 0. (or less) to keep a paper out of the digest.
    """
    comment_multiplier = 15 # magic number, higher values need more comments
    source_multiplier = 4 # same deal

    if f.age_days > 14:
        return 0.

    age = .5 ** (f.age_days / 5)
    comments = 1 / (1 + comment_multiplier * math.e ** (-f.comments))
    sources = 1 / (1 + source_multiplier * math.e ** (-f.n_sources))
    
    w_age =            .10 
    w_upvotes =        .15
    w_comments =       .15
    w_stars =          .15
    w_on_hf =          .10
    w_has_code =       .10
    w_sources =        .20
    w_is_release =     .05

    return sum([
        w_age * age,
        w_upvotes * f.upvotes,
        w_comments * comments,
        w_stars * f.stars,
        w_on_hf * f.on_hf,
        w_has_code * f.has_code,
        w_sources * sources,
        w_is_release * f.is_release
    ])


def repeat_factor(f: Features) -> float:
    """How much of its score a paper keeps, given that it was shown before.

    Multiplies score(f) in rank(): 1.0 = no change, 0.5 = half, 0 (or less) = out of the
    digest and of the explore pool. Papers voted "Not for me" never get here: rank() has
    already dropped them. So f.vote is None, "up" or "later".
    f.times_shown counts earlier days only (today's rebuilds don't count).
    """
    if f.times_shown > 3: 
        return .2 if f.vote == 'later' else .05
    mult = .8 if f.vote == 'later' else .4
    return mult ** f.times_shown



_warned: set[str] = set()  # repeat_factor() problems, reported once per run and kind


def _repeat(f: Features) -> float:
    """repeat_factor(), or 1.0 (no change) if it isn't written yet or fails."""
    try:
        return float(repeat_factor(f))
    except NotImplementedError:
        kind, msg = "todo", "  rank: repeat_factor() not written yet, repeats keep their full score"
    except Exception as exc:  # a bug in the rule must not take the whole digest down
        # Keyed by exception type, not message: a message naming the paper would print once per paper.
        kind = type(exc).__name__
        msg = (f"  rank: repeat_factor() failed ({kind}: {exc}, first of possibly many papers),"
               " those keep their full score")
    if kind not in _warned:
        _warned.add(kind)
        print(msg)
    return 1.0


def rank(conn: sqlite3.Connection, limit: int = 15,
         now: datetime | None = None) -> list[tuple[float, Features]]:
    """The top `limit` papers, best first. Pass the same `now` to every call in one run, so a
    run that crosses midnight doesn't rank its cards and its digest on different days."""
    scored = []
    for f in features(conn, now):
        if f.vote == "down":  # "Not for me": gone for good, until the vote is undone
            continue
        s = score(f)
        if s <= 0:  # out by score(); checked first so a negative factor can't flip it back in
            continue
        s *= max(0.0, _repeat(f))
        if s > 0:
            scored.append((s, f))
    scored.sort(key=lambda sf: sf[0], reverse=True)
    return scored[:limit]
