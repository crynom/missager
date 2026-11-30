"""Explore slots: a few papers from below the cut, shown so votes can reach them.

Votes only ever land on what is shown. If the digest only shows the top 15, a model trained
on those votes never learns anything about papers ranked 16th and below, and the ranking can
never discover that it is wrong about them. Each day, k papers from below the cut are picked
at random and shown after the main list, marked "Explore".

Each pick carries the probability it had of being picked. That number is what later lets an
evaluation weight explore votes by 1 / probability (inverse propensity weighting), which
corrects for the fact that the policy, not chance alone, chose what got shown.
"""

import random
import sqlite3
from dataclasses import dataclass
from datetime import datetime

from . import scoring


@dataclass
class PoolItem:
    features: scoring.Features  # see scoring.py: age_days, upvotes, lab, on_hf, has_code, ...
    score: float  # your score() for it (> 0: everything older than 14 days is already out)
    rank: int  # its position in the full ranking (16 = first paper below a 15-card digest)


def pool(conn: sqlite3.Connection, n: int, now: datetime | None = None) -> list[PoolItem]:
    """Every scored paper below the top n, in ranking order. Same rank() as the main list,
    so 👎 papers and repeat_factor() apply here too and the probabilities stay right."""
    ranked = scoring.rank(conn, 1_000_000, now)
    return [PoolItem(f, s, i + 1) for i, (s, f) in enumerate(ranked) if i >= n]


def pick_explore(items: list[PoolItem], k: int, rng: random.Random) -> list[tuple[PoolItem, float]]:
    """Choose k papers from `items` to show as explore slots.

    Return (item, probability) pairs, where probability is the chance this item had of
    being among the picks under your policy (e.g. k / len(items) for uniform sampling).
    Use only `rng` for randomness, so re-running the same day gives the same picks.
    """
    
    return [(item, k / len(items)) for item in rng.sample(items, k)]


def choose(conn: sqlite3.Connection, n: int, k: int, now: datetime) -> list[tuple[PoolItem, float]]:
    """Today's explore picks, or [] (with a notice) if the policy is missing or misbehaves."""
    if k <= 0:
        return []
    items = pool(conn, n, now)
    if not items:
        return []
    day = scoring.local_day(now)
    rng = random.Random(f"missager-explore-{day}")  # same day, same picks
    try:
        picks = pick_explore(items, min(k, len(items)), rng)
    except NotImplementedError:
        print("  explore: pick_explore() not written yet, no explore slots today")
        return []
    except Exception as exc:  # a bug in the policy must not take the whole digest down
        print(f"  explore: pick_explore() failed ({type(exc).__name__}: {exc}), no explore slots today")
        return []
    keys = [it.features.key for it, _ in picks]
    if len(set(keys)) != len(keys) or any(not (0 < p <= 1) for _, p in picks):
        print("  explore: pick_explore() returned duplicates or a probability outside (0, 1], skipped")
        return []
    return picks
