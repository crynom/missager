"""arXiv API: newest submissions in the categories we follow."""

import feedparser
import httpx

from ..models import Item

API = "https://export.arxiv.org/api/query"
CATEGORIES = ["cs.CL", "cs.AI", "cs.IR"]


def collect(client: httpx.Client, max_results: int = 200) -> list[Item]:
    query = " OR ".join(f"cat:{c}" for c in CATEGORIES)
    resp = client.get(API, params={
        "search_query": query,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
        "max_results": max_results,
    })
    resp.raise_for_status()
    feed = feedparser.parse(resp.text)

    items = []
    for e in feed.entries:
        abs_url = e.id  # http://arxiv.org/abs/2611.31198v1
        pdf = next((l.href for l in e.links if l.get("title") == "pdf"), None)
        items.append(Item(
            source="arxiv",
            source_id=abs_url,
            title=" ".join(e.title.split()),  # arXiv titles carry hard line breaks
            url=abs_url.replace("http://", "https://"),
            authors=[a.name for a in e.get("authors", [])],
            abstract=" ".join(e.summary.split()),
            published=e.published,
            arxiv_id=abs_url,  # deliberately raw: dedup owns normalization
            doi=e.get("arxiv_doi"),
            pdf_url=pdf,
            signals={
                "categories": [t.term for t in e.get("tags", [])],
                "primary_category": e.get("arxiv_primary_category", {}).get("term"),
            },
        ))
    return items
