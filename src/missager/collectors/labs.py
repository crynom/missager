"""Lab blogs: RSS feeds where they exist, a light page read where they don't."""

import re
from html import unescape
from time import mktime, struct_time
from datetime import datetime, timezone

import feedparser
import httpx

from ..filters import is_research
from ..models import Item

ARXIV_LINK = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})")
DOI_LINK = re.compile(r"doi\.org/(10\.\d{4,9}/[^\s\"'<>]+)")

# Labs with no feed: name -> (listing page, path prefix of its posts)
SCRAPED = {"anthropic": ("https://www.anthropic.com/research", "/research/")}


def _iso(t: struct_time | None) -> str:
    if not t:
        return ""
    return datetime.fromtimestamp(mktime(t), timezone.utc).isoformat(timespec="seconds")


def _clean_tag(term: str) -> str:
    # Some feeds (old Meta) wrap tags as "<![CDATA['Computer Vision']]>"
    return re.sub(r"^<!\[CDATA\['?|'?\]\]>$", "", term).strip()


def _from_feed(client: httpx.Client, lab: str, url: str, tags_seen: dict) -> list[Item]:
    resp = client.get(url)
    resp.raise_for_status()
    items = []
    for e in feedparser.parse(resp.text).entries:
        body = e.get("summary", "") + " ".join(c.value for c in e.get("content", []))
        post = {
            "lab": lab,
            "title": unescape(e.title).strip(),
            "tags": [_clean_tag(t.term) for t in e.get("tags", [])],
            "summary": re.sub(r"<[^>]+>", " ", unescape(e.get("summary", ""))).strip(),
            "link": e.link,
            "has_paper_link": bool(ARXIV_LINK.search(body) or DOI_LINK.search(body)),
        }
        # Logged before the filter, so a new tag on a dropped post still gets noticed.
        tags_seen.setdefault(f"lab:{lab}", set()).update(post["tags"])
        if not is_research(post):
            continue
        arxiv = ARXIV_LINK.search(body)
        doi = DOI_LINK.search(body)
        items.append(Item(
            source=f"lab:{lab}",
            source_id=e.get("id") or e.link,
            title=post["title"],
            url=e.link,
            abstract=" ".join(post["summary"].split()),
            published=_iso(e.get("published_parsed")),
            # A post that links its paper merges with the arXiv/HF sighting in dedup.
            arxiv_id=arxiv.group(1) if arxiv else None,
            doi=doi.group(1) if doi else None,
            signals={"lab": lab, "tags": post["tags"]},
        ))
    return items


def _from_page(client: httpx.Client, lab: str, url: str, prefix: str) -> list[Item]:
    """Reads post links + headline text off a listing page. Fragile by nature: if the
    lab redesigns its site this returns [] rather than garbage, and the run logs 0."""
    resp = client.get(url)
    resp.raise_for_status()
    base = re.match(r"https?://[^/]+", url).group(0)
    titles: dict[str, str] = {}
    pattern = rf'<a[^>]+href="({re.escape(prefix)}[a-z0-9-]+)"[^>]*>(.*?)</a>'
    for m in re.finditer(pattern, resp.text, re.S):
        text = " ".join(unescape(re.sub(r"<[^>]+>", " ", m.group(2))).split())
        if text and m.group(1) not in titles:  # first anchor with visible text wins
            titles[m.group(1)] = text
    items = []
    for path, title in titles.items():
        post = {"lab": lab, "title": title, "tags": [], "summary": "",
                "link": base + path, "has_paper_link": False}
        if not is_research(post):
            continue
        items.append(Item(source=f"lab:{lab}", source_id=path, title=title,
                          url=base + path, signals={"lab": lab}))
    return items


def collect(client: httpx.Client, feeds: dict[str, str], tags_seen: dict | None = None) -> list[Item]:
    """tags_seen, if given, is filled with {source: every tag seen, kept or dropped}."""
    tags_seen = {} if tags_seen is None else tags_seen
    items: list[Item] = []
    for lab, url in feeds.items():
        try:
            items += _from_feed(client, lab, url, tags_seen)
        except httpx.HTTPError as exc:
            print(f"  lab:{lab}: failed ({exc})")
    for lab, (url, prefix) in SCRAPED.items():
        try:
            items += _from_page(client, lab, url, prefix)
        except httpx.HTTPError as exc:
            print(f"  lab:{lab}: failed ({exc})")
    return items
