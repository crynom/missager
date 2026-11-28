"""Loads sources.toml from the repo root."""

import tomllib
from pathlib import Path

PATH = Path(__file__).resolve().parents[2] / "sources.toml"


def load() -> dict:
    with PATH.open("rb") as f:
        return tomllib.load(f)
