"""Shared data shapes passed from collectors to storage."""

from dataclasses import dataclass, field


@dataclass
class Item:
    """One sighting of a paper from one source, before deduplication."""

    source: str  # "hf_daily", "arxiv", "rss:<feed>", "github"
    source_id: str  # the id as the source gives it (may include a version, a URL...)
    title: str
    url: str
    authors: list[str] = field(default_factory=list)
    abstract: str = ""
    published: str = ""  # ISO 8601
    arxiv_id: str | None = None  # raw, as found; dedup normalizes it
    doi: str | None = None
    pdf_url: str | None = None
    code_url: str | None = None
    signals: dict = field(default_factory=dict)  # upvotes, comments, stars, categories...
