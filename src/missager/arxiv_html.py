"""arXiv's HTML rendering of a paper (arxiv.org/html/<id>), read as sectioned plain text.

Preferred over the PDF: ~0.5 MB instead of up to tens of MB, and section headings are
real tags instead of guesses from line layout. Not every paper has one (LaTeX that
fails to convert), so callers fall back to the PDF.
"""

import re
from html.parser import HTMLParser

# Elements whose text never belongs in a card.
_SKIP = {"figure", "table", "nav", "footer", "header", "script", "style", "button", "cite", "sup"}
_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta",
         "source", "track", "wbr"}
_HEADING_TAGS = {"h2", "h3"}  # sections and subsections; h1 is the title, h6 the abstract


class _Reader(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.buf: list[str] = []
        self.skip_depth = 0
        self.in_math = False
        self.in_heading = False
        self.in_bib = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get("class") or ""
        if tag in _VOID:
            return  # <img>, <br>... never close, so they must not touch skip_depth
        if self.skip_depth or tag in _SKIP or "ltx_bibliography" in cls or "ltx_note" in cls:
            self.skip_depth += 1
            return
        if tag == "math":
            # Keep short inline math readable ("7B", "x_i"); long formulas become a marker.
            alt = (a.get("alttext") or "").strip()
            self.buf.append(alt if 0 < len(alt) <= 12 else "[math]")
            self.in_math = True
        elif tag in _HEADING_TAGS:
            self._flush()
            self.in_heading = True
        elif tag in ("p", "li"):
            self._flush()

    def handle_endtag(self, tag):
        if tag in _VOID:
            return
        if self.skip_depth:
            self.skip_depth -= 1
            return
        if tag == "math":
            self.in_math = False
        elif tag in _HEADING_TAGS:
            heading = " ".join("".join(self.buf).split())
            self.buf = []
            self.in_heading = False
            if heading:
                self.out.append(heading)  # alone on its line, which split_sections looks for
        elif tag in ("p", "li"):
            self._flush()

    def handle_data(self, data):
        if not self.skip_depth and not self.in_math:
            self.buf.append(data)

    def _flush(self):
        para = " ".join("".join(self.buf).split())
        self.buf = []
        if para:
            self.out.append(para)


def url(arxiv_key: str) -> str:
    return f"https://arxiv.org/html/{arxiv_key.removeprefix('arxiv:')}"


def fetch(client, arxiv_key: str, cache_dir) -> str | None:
    """Sectioned text of the HTML version, cached as .txt; None if arXiv has no HTML."""
    import httpx
    from .pdfs import polite_wait

    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / (arxiv_key.replace(":", "_") + ".txt")
    if cached.exists():
        return cached.read_text(encoding="utf-8") or None  # empty file = known "no HTML"
    polite_wait("arxiv.org")
    try:
        resp = client.get(url(arxiv_key), timeout=60)
    except httpx.HTTPError as exc:
        print(f"  html {arxiv_key}: failed ({exc})")
        return None  # network trouble: don't cache, retry next run
    body = text(resp.text) if resp.status_code == 200 else None
    cached.write_text(body or "", encoding="utf-8")
    return body


def text(html: str) -> str | None:
    """Sectioned text, or None if this isn't a usable paper page (e.g. a 'no HTML' notice)."""
    if "ltx_document" not in html:
        return None
    # Start at the abstract: everything before it is site chrome and the author block.
    start = html.find("ltx_abstract")
    # Stop at the appendix: its "limitations of dataset X" text isn't the paper's own.
    end = html.find('class="ltx_appendix')
    reader = _Reader()
    reader.feed(html[start if start > 0 else 0 : end if end > 0 else len(html)])
    reader.close()
    blocks = [b for b in reader.out if b]
    # Heading numbers like "1 Introduction" stay; split_sections already accepts them.
    joined = "\n\n".join(blocks)
    return re.sub(r"\n{3,}", "\n\n", joined) or None
