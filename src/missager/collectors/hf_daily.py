"""Hugging Face Daily Papers: curated list, upvotes as a buzz signal."""

from datetime import date

import httpx

from ..models import Item

API = "https://huggingface.co/api/daily_papers"


def collect(client: httpx.Client, day: date | None = None) -> list[Item]:
    params = {"limit": 100}
    if day:
        params["date"] = day.isoformat()
    resp = client.get(API, params=params)
    resp.raise_for_status()

    items = []
    for entry in resp.json():
        p = entry["paper"]
        arxiv_id = p["id"]
        items.append(Item(
            source="hf_daily",
            source_id=arxiv_id,
            title=p["title"].strip(),
            url=f"https://huggingface.co/papers/{arxiv_id}",
            authors=[a["name"] for a in p.get("authors", []) if not a.get("hidden")],
            abstract=p.get("summary", "").strip(),
            published=p.get("publishedAt", ""),
            arxiv_id=arxiv_id,
            pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
            code_url=p.get("githubRepo"),
            signals={
                "upvotes": p.get("upvotes", 0),
                "comments": entry.get("numComments", 0),
                "github_stars": p.get("githubStars"),
                "featured_on": p.get("submittedOnDailyAt", "")[:10],
            },
        ))
    return items
