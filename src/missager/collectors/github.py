"""GitHub releases from repos listed in sources.toml.

Code linked from papers already arrives via HF (Item.code_url). Trending has no
official API, so it's left out of v1.
"""

import os

import httpx

from ..models import Item

API = "https://api.github.com/repos/{repo}/releases"


def collect(client: httpx.Client, repos: list[str], per_repo: int = 3) -> list[Item]:
    headers = {"Accept": "application/vnd.github+json"}
    # Unauthenticated: 60 requests/hour, plenty for a short list. A token raises it.
    if token := os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {token}"

    items = []
    for repo in repos:
        resp = client.get(API.format(repo=repo), headers=headers, params={"per_page": per_repo})
        if resp.status_code == 404:
            print(f"  github:{repo}: not found, check sources.toml")
            continue
        resp.raise_for_status()
        for rel in resp.json():
            if rel.get("draft"):
                continue
            tag = rel["tag_name"]
            items.append(Item(
                source="github",
                source_id=f"{repo}@{tag}",
                title=f"{repo} {rel.get('name') or tag}",
                url=rel["html_url"],
                abstract=(rel.get("body") or "")[:2000],
                published=rel.get("published_at") or "",
                code_url=f"https://github.com/{repo}",
                signals={"kind": "release", "repo": repo, "tag": tag,
                         "prerelease": rel.get("prerelease", False)},
            ))
    return items
