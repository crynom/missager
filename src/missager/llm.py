"""Local LLM (Ollama) for the judgment calls rules can't make well.

It only ever *chooses among* sentences the rules extracted, answering with their
numbers. It never writes card text, so cards stay verbatim whatever the model says.
Every caller has a rules-only fallback: if Ollama is down, the job still runs.
"""

import json

import httpx

DEFAULT_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen3:8b"

HEADLINE_PROMPT = """You help a busy researcher decide whether to read a paper.
Below are the paper's title, its abstract, and numbered candidate sentences copied from the paper.
Pick the 1 or 2 candidates that best state the paper's MAIN result: how the paper's own method,
benchmark or finding performs on its central evaluation, with numbers.

Prefer: the headline comparison against baselines or prior work, or the central number of a
benchmark/analysis paper. Avoid: ablations ("without X", "removing Y"), metric definitions,
side experiments, implementation details, and sentences that only make sense with surrounding
context (unclear "it", "this", "they"). If two candidates say the same thing, pick only one.

Title: {title}

Abstract: {abstract}

Candidates:
{candidates}

Answer with JSON only: {{"picks": [<candidate numbers, best first, at most 2>]}}"""


class Ollama:
    def __init__(self, url: str = DEFAULT_URL, model: str = DEFAULT_MODEL, timeout: float = 180):
        self.url, self.model = url.rstrip("/"), model
        self.client = httpx.Client(timeout=timeout)

    def available(self) -> bool:
        try:
            tags = self.client.get(f"{self.url}/api/tags", timeout=5).json()
        except (httpx.HTTPError, ValueError):
            return False
        return any(m.get("name") == self.model for m in tags.get("models", []))

    def json(self, prompt: str) -> dict | None:
        """One JSON answer at temperature 0, or None on any failure."""
        try:
            resp = self.client.post(f"{self.url}/api/chat", json={
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "format": "json",
                "stream": False,
                "think": False,  # picking from a short list doesn't need reasoning tokens
                "options": {"temperature": 0, "num_ctx": 8192},
            })
            resp.raise_for_status()
            return json.loads(resp.json()["message"]["content"])
        except (httpx.HTTPError, ValueError, KeyError):
            return None

    def pick_headline(self, title: str, abstract: str, candidates: list[str]) -> list[int] | None:
        """Indices into `candidates` (0-based, best first, at most 2), or None to fall back."""
        if not candidates:
            return []
        listing = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(candidates))
        answer = self.json(HEADLINE_PROMPT.format(
            title=title, abstract=abstract[:3000], candidates=listing))
        if not answer or not isinstance(answer.get("picks"), list):
            return None
        picks: list[int] = []
        for p in answer["picks"]:
            # Models sometimes answer "3" or 3.0; anything out of range is ignored, not trusted.
            try:
                i = int(p) - 1
            except (TypeError, ValueError):
                continue
            if 0 <= i < len(candidates) and i not in picks:
                picks.append(i)
        return picks[:2] or None
