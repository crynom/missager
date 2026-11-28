"""Fetch paper PDFs (cached on disk) and turn them into plain text."""

import re
import time
from pathlib import Path

import httpx

# arXiv asks automated clients for at most one request every 3 seconds.
ARXIV_DELAY_S = 3.0
MAX_BYTES = 40 * 1024 * 1024  # a paper over 40 MB is almost always an appendix of images
MAX_PAGES = 40  # contributions sit in the intro, limitations near the end; appendices add noise

_last_arxiv_request = 0.0


def _safe_name(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", key) + ".pdf"


def polite_wait(url: str) -> None:
    """Shared by every arXiv request (HTML and PDF) so the 3 s spacing holds across both."""
    global _last_arxiv_request
    if "arxiv.org" in url:
        wait = ARXIV_DELAY_S - (time.monotonic() - _last_arxiv_request)
        if wait > 0:
            time.sleep(wait)
        _last_arxiv_request = time.monotonic()


def fetch(client: httpx.Client, key: str, url: str, cache_dir: Path) -> Path | None:
    """Download a PDF once; later calls reuse the file. None if it can't be fetched."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / _safe_name(key)
    if path.exists() and path.stat().st_size > 0:
        return path
    polite_wait(url)

    try:
        with client.stream("GET", url, timeout=90) as resp:
            if resp.status_code != 200:
                print(f"  pdf {key}: HTTP {resp.status_code}")
                return None
            data = bytearray()
            for chunk in resp.iter_bytes():
                data += chunk
                if len(data) > MAX_BYTES:
                    print(f"  pdf {key}: over {MAX_BYTES // 2**20} MB, skipped")
                    return None
    except httpx.HTTPError as exc:
        print(f"  pdf {key}: failed ({exc})")
        return None

    if not data.startswith(b"%PDF"):
        print(f"  pdf {key}: not a PDF (got {bytes(data[:15])!r})")
        return None
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(path)  # never leave a half-written file that later looks cached
    return path


def text(path: Path) -> str:
    """Plain text of the first MAX_PAGES pages, with hyphenated line breaks rejoined."""
    import pymupdf  # imported here so collecting and ranking don't pay for it

    with pymupdf.open(path) as doc:
        pages = [doc[i].get_text("text") for i in range(min(len(doc), MAX_PAGES))]
    raw = "\n".join(pages)
    raw = re.sub(r"(\w)-\n(\w)", r"\1\2", raw)  # "lan-\nguage" -> "language"
    return raw
