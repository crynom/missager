"""Extractive cards: the paper's own sentences, picked out, never paraphrased.

A card has three slots, each up to MAX_SENTENCES verbatim sentences:
    contributions  what the authors say they did
    key_result     the headline number(s), usually from the abstract
    limitations    what the authors admit doesn't work or isn't covered
An empty slot means "the paper didn't say it in a way we could find", which is
itself a signal: a paper with no stated limitations deserves a raised eyebrow.
"""

import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

MAX_SENTENCES = 3
MAX_SENTENCE_CHARS = 400  # longer "sentences" are almost always a failed split (tables, refs)


@dataclass
class Card:
    contributions: list[str] = field(default_factory=list)
    key_result: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    from_pdf: bool = False  # False = built from the abstract only
    key_result_by: str = "rules"  # "llm" when a chooser picked among the rules' candidates
    limitations_by: str = "rules"

    def to_dict(self) -> dict:
        return asdict(self)


# --- splitting -----------------------------------------------------------------

# Abbreviations that end in a period but don't end a sentence.
# Each lookbehind includes the period, since it's checked at the position right after it.
_ABBREV = (r"(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bet al\.)(?<!\bvs\.)(?<!\bFig\.)(?<!\bEq\.)"
           r"(?<!\bSec\.)(?<!\bTab\.)(?<!\bcf\.)(?<!\bapprox\.)")
_SENT_END = re.compile(_ABBREV + r"(?<=[.!?])\s+(?=[A-Z(\[])")


def _unwrap(text: str) -> str:
    """PDF text has a newline at every line end; keep only paragraph breaks."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    return re.sub(r"(?<!\n)\n(?!\n)", " ", text)


MIN_WORDS = 7  # shorter "sentences" are bullet headers ("Dynamic loop allocation across noise levels.")


def sentences(text: str, max_chars: int = MAX_SENTENCE_CHARS) -> list[str]:
    out = []
    for para in _unwrap(text).split("\n\n"):
        for s in _SENT_END.split(para.strip()):
            s = s.strip()
            if (25 <= len(s) <= max_chars and len(s.split()) >= MIN_WORDS
                    and not _is_junk(s)):
                out.append(s)
    return out


def _is_junk(s: str) -> bool:
    # LaTeX left in metadata abstracts ("21% \rightarrow 56%") shouldn't make a sentence junk.
    plain = re.sub(r"\\[A-Za-z]+|[{}$^_]", " ", s)
    # Count digits too: result sentences are number-heavy ("beats Y by 4.2 points (Fig. 3)").
    word_chars = sum(c.isalnum() or c.isspace() for c in plain)
    return (
        word_chars < 0.8 * len(plain)  # tables, equations, symbol soup
        or s.count("[") > 3  # citation pile-ups
        or bool(re.match(r"^(arXiv|Preprint|Under review|Figure|Table|Algorithm)\b", s))
    )


# --- sections ------------------------------------------------------------------

# "1 Introduction", "1. INTRODUCTION", "Introduction", "6 Limitations and Future Work"
_HEADING = re.compile(
    r"^\s*(?:[0-9]{1,2}(?:\.[0-9])?\.?\s+|[IVX]{1,4}\.\s+)?"
    r"(Abstract|Introduction|Related Work|Background|Method|Methods|Approach|Experiments?|"
    r"Results|Discussion|Limitations?(?:\s+and\s+Future\s+Work)?|Conclusions?(?:\s+and\s+[A-Za-z ]+)?|"
    r"Broader Impact|Ethics Statement|Acknowledg(?:e)?ments?|References|Appendix)\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def split_sections(raw: str) -> dict[str, str]:
    """Map lowercased section name ('introduction', 'limitations', ...) to its text.
    A name that appears twice gets both texts joined. Reading stops at References or
    Appendix, which are not stored. Text before the first heading is stored as 'front'."""
    sections: dict[str, str] = {}
    matches = list(_HEADING.finditer(raw))
    sections["front"] = raw[: matches[0].start()] if matches else raw
    for i, m in enumerate(matches):
        name = m.group(1).lower().split()[0].rstrip("s")  # "Limitations and..." -> "limitation"
        if name in ("reference", "appendix"):
            break  # what follows is bibliography or appendix, not the paper's own claims
        end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
        sections[name] = sections.get(name, "") + "\n\n" + raw[m.end():end]
    return sections


# --- the three slots -----------------------------------------------------------

_CONTRIB_LEAD = re.compile(
    r"\b(our (main |key |primary )?contributions?|we (make|summari[sz]e) the following|"
    r"in summary,? (we|our)|to summari[sz]e,? (we|our))\b", re.I)
_CONTRIB_VERB = re.compile(
    r"^(We|This (paper|work)|In this (paper|work),? we|Here,? we)\b.{0,40}?\b"
    r"(propose|introduce|present|develop|design|show|demonstrate|release|construct|build|"
    r"formulate|identify|find|establish|provide)\b", re.I)
_RESULT = re.compile(
    r"(\boutperform|\bimprov|\bsurpass|\bbeat|\bexceed|\bgains?\b|\breach|\bachiev|\blower|\bboost|"
    r"state[- ]of[- ]the[- ]art|\bSOTA\b|\breduc|\bspeed ?up|\bfaster\b|\bfewer\b|\btriples?|\bdoubles?|"
    r"\bcuts?\b|\bsav(e|es|ing)\b|\bincreas|\brais|\brises?\b|\bdrops?\b|\bmatch(es)?\b|\brequires?\b)",
    re.I)
# A headline stated as a ranking, often with no number in the sentence itself:
# "StateWeaver ranks first overall on ViMax-Bench", "achieves the best ADE across all datasets".
_RANK_CLAIM = re.compile(
    r"\b(ranks? (first|1st|top|second)|(achiev|obtain|attain|deliver)\w* (the )?(best|highest|lowest|"
    r"strongest)|state[- ]of[- ]the[- ]art (results?|performance)|new state[- ]of[- ]the[- ]art|"
    r"outperform\w* (all|every|each)|best (performance|results?|overall))\b", re.I)
# A real figure, not just any digit ("five benchmarks", "Section 3", "GPT-6" don't count).
_FIGURE = re.compile(
    r"(\d+(\.\d+)?\s?(%|x\b|×|points?|pp\b|percentage)|\b\d+\.\d+\b|→|\\rightarrow|"
    r"\bvs\.?\s*\d|\bfrom \d[\d.]*\S* to \d)", re.I)
_LIMIT = re.compile(
    # Admissions only. Bare "does not"/"cannot"/"failure" are left out on purpose: papers
    # state *findings* that way ("performance on one platform does not imply generality").
    r"\b(limitations?|limited (to|by)|only (evaluat|test|consider|stud)\w*|restricted to|"
    r"future work|leave .{0,40}\b(for|to) future|remains? (an )?open (question|problem)|"
    r"beyond the scope|we (do|did) not (evaluate|consider|address|study|test|explore)|"
    r"(our|this) (method|approach|model|framework|system|work|study|analysis|benchmark|"
    r"evaluation|dataset)\b.{0,60}\b(does not|do not|cannot|can ?not|fails? to|is limited|"
    r"may not|might not|struggles?))\b", re.I)
_DELTA = re.compile(r"(?<![\w.])[+−]\d+(\.\d+)?|\bover (the |a |our )?\w*\s?baselines?\b|"
                    r"\b(better|higher|lower|more|fewer) than\b|\brelative to\b", re.I)
_ABLATION = re.compile(r"\b(without|w/o|ablat\w*|removing|remove|variant|control|frozen)\b", re.I)
# A run-in paragraph header: "Limitations. Our approach ..." or "Limitations and future work:"
_RUNIN_LIMITS = re.compile(
    r"(?:^|\n\n)\s*Limitations?(?: and [Ff]uture [Ww]ork| and [Ff]uture [Dd]irections)?\s*[.:]"
    r"\s*(?:\n\n)?(.+?)(?=\n\n|\Z)", re.S)


# "limitations of current agents" is a finding about others, not an admission.
_OTHERS_LIMITS = re.compile(
    r"\blimitations? (of|in) (current|existing|prior|previous|today'?s|state-of-the-art)\b", re.I)


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def _pick(cands: list[str], n: int = MAX_SENTENCES) -> list[str]:
    """First n candidates, skipping near-duplicates (abstract and intro often repeat
    the same claim with a different ending)."""
    def figures(s: str) -> set[str]:
        return set(re.findall(r"\d+(?:\.\d+)?", s)) - {"1", "2", "3"}  # ignore list numbering

    out: list[str] = []
    for s in cands:
        w = _words(s)
        opening = " ".join(s.lower().split()[:7])  # "In this paper, we propose DyLoMo-DiT ..."
        if all(len(w & _words(o)) / max(1, len(w | _words(o))) < 0.5
               and " ".join(o.lower().split()[:7]) != opening
               and len(figures(s) & figures(o)) < 2  # same "68.5% ... 77.3%" restated
               for o in out):
            out.append(s)
        if len(out) == n:
            break
    return out


def _is_result(s: str) -> bool:
    return bool(_FIGURE.search(s)) or bool(re.search(r"state[- ]of[- ]the[- ]art|\bSOTA\b", s, re.I))


def contributions(abstract: str, intro: str) -> list[str]:
    intro_s = sentences(intro)
    # 1. An explicit "our contributions are:" list in the introduction is the best source.
    for i, s in enumerate(intro_s):
        if _CONTRIB_LEAD.search(s):
            # "Our contributions are threefold: First, we identify X." holds item one itself.
            head, _, rest = s.partition(":")
            items = [rest.strip()] if len(rest.split()) >= MIN_WORDS else []
            items += [t for t in intro_s[i + 1 : i + 6] if not _CONTRIB_LEAD.search(t)]
            # "Together, these enable SOTA on five benchmarks" is a result, not a contribution.
            items = [t for t in items if not _is_result(t)]
            if items:
                return _pick(items)
    # 2. Otherwise "We propose / introduce / show ..." sentences, abstract first.
    pool = sentences(abstract) + intro_s
    return _pick([s for s in pool if _CONTRIB_VERB.search(s) and not _is_result(s)])


CANDIDATES = 15  # how many ranked result sentences a chooser (the LLM) gets to pick from
RESULT_MAX_CHARS = 700  # headline sentences that list 5 benchmarks run long ("+8.9 on DUDE, ...")

# Where a section's sentences rank by default. Unknown headings ("4 Evaluation") land in
# whichever known section precedes them, so every section is searched, not just "results".
_SECTION_BONUS = {"introduction": 0.25, "result": 0.25, "experiment": 0.25,
                  "conclusion": 0.1, "discussion": 0.1}
# Sections whose numbers are someone else's (prior work) or not results at all.
_NOT_OWN_RESULTS = {"related", "background", "acknowledgment", "acknowledgement"}


def key_result_candidates(abstract: str, sections: dict[str, str] | None = None,
                          n: int = CANDIDATES) -> list[str]:
    """Sentences that state a result, best-ranked first. A result is a real figure plus a
    result word (or two figures), or a ranking claim ("ranks first overall on X").
    Ranked by figures, deltas and result words; the abstract wins ties (it states the headline)."""
    def strength(s: str, bonus: float) -> float:
        figures = min(4, len(_FIGURE.findall(s)))  # capped: a table in prose isn't a headline
        deltas = min(3, len(_DELTA.findall(s)))  # "+8.9 on DUDE", "over the SFT baseline"
        ablation = 3 if _ABLATION.search(s) else 0  # "0.724 vs 0.704 without SF"
        rank = 2 if _RANK_CLAIM.search(s) else 0  # worth about two figures
        return figures + deltas + rank + len(_RESULT.findall(s)) * 0.5 + bonus - ablation

    texts = [(abstract, 0.5)] + [(body, _SECTION_BONUS.get(name, 0.0))
                                 for name, body in (sections or {}).items()
                                 if name not in _NOT_OWN_RESULTS]
    cands: list[tuple[float, str]] = []
    from_abstract: set[str] = set()
    for i, (text, bonus) in enumerate(texts):
        for s in sentences(text, RESULT_MAX_CHARS):
            figured = _FIGURE.search(s) and (_RESULT.search(s) or len(_FIGURE.findall(s)) >= 2)
            if figured or _RANK_CLAIM.search(s):
                cands.append((strength(s, bonus), s))
                if i == 0:
                    from_abstract.add(s)
    score: dict[str, float] = {}
    for sc, s in cands:
        score[s] = max(sc, score.get(s, sc))
    ranked = sorted(score, key=score.get, reverse=True)
    # Dedup with abstract sentences first, so when the body restates a claim, the abstract's
    # (usually cleaner, self-contained) wording is the one kept. Then restore score order.
    abstract_first = [s for s in ranked if s in from_abstract] + [s for s in ranked if s not in from_abstract]
    unique = sorted(_pick(abstract_first, len(abstract_first)), key=score.get, reverse=True)
    # The abstract is where authors put their headline; never let body sentences crowd it out.
    return unique[:n] + [s for s in unique[n:] if s in from_abstract]


# A chooser gets the ranked candidates and returns indices into them (best first),
# or None to fall back to the rules' own top 2. See llm.Ollama.pick_headline.
Chooser = Callable[[list[str]], "list[int] | None"]


def key_result(abstract: str, sections: dict[str, str] | None = None,
               chooser: Chooser | None = None) -> tuple[list[str], str]:
    """Up to 2 headline sentences, and who picked them: "llm" or "rules"."""
    cands = key_result_candidates(abstract, sections)
    if chooser and len(cands) > 1:
        picks = chooser(cands)
        if picks:
            return [cands[i] for i in picks[:2]], "llm"
    return cands[:2], "rules"


# Caveat cues for *candidates*. Much broader than _LIMIT on purpose: these also catch
# findings about other methods, so they are only safe when a chooser (the LLM) filters.
_CAVEAT = re.compile(
    r"\b(constrain\w*|due to (limited|computational|cost|resource|budget)|owing to|"
    r"caution\w*|caveat|should be (read|interpreted)|not (directly )?comparable|"
    r"may not (generali[sz]e|reflect|hold|transfer|capture)|approximat\w+|proxy\b|"
    r"only (\d+|a (few|small|single|subset)|one|two|three|small|limited)|small (sample|number|set)|"
    r"re-?implement\w*|our ([\w-]+ )?implementation|overlap\w*|leak\w*|contaminat\w*|"
    r"share (some|the same)|"
    r"\d+\s?(GPUs?|A100s?|H100s?|H200s?|A800s?)\b|GPU[- ]hours?|extra (GPUs?|memory|cost|compute)|"
    r"computational(ly)? (cost|expensive|overhead)|overhead|"
    r"cannot|can ?not|did not|does not|do not|fails? to|unable to|struggl\w*|misses|"
    r"falls? (from|to|short)|worse than|lags?\b|underperform\w*|degrad\w*|"
    r"(similar(ly)?|comparabl[ey]) to (some )?(the )?baselines?|on par with)\b", re.I)
LIMIT_CANDIDATES = 20  # caveats hide all over experiment sections; the LLM sorts them out
# Sentences whose subject is someone else's method ("They struggle...", "existing pipelines fail").
_OTHERS_SUBJECT = re.compile(
    r"^(They|These (methods|models|approaches|systems)|Existing|Current|Prior|Previous|"
    r"Most (existing|current|prior))\b|\b(existing|current|prior|previous|standard|conventional)"
    r" (methods?|approaches|models?|data pipelines?|pipelines?|systems?|SFT|agents?)\b", re.I)
# Ablation write-ups that _ABLATION's words miss: "restricting to X degrades ..., validating Y".
_ABLATION_FINDING = re.compile(r"\b(restricting|validat\w*|confirm\w*)\b", re.I)
# Admissions clear enough to keep even inside an ablation sentence.
_STRONG_CAVEAT = re.compile(
    r"\b(constrain\w*|GPU[- ]hours?|due to|owing to|caution\w*|only \d+|approximat\w+|proxy)\b", re.I)


def limitation_candidates(sections: dict[str, str], main_text: str,
                          n: int = LIMIT_CANDIDATES) -> list[tuple[str, str]]:
    """(section, sentence) pairs that might state a caveat of this paper, most likely first:
    the whole dedicated Limitations section, a run-in "Limitations." paragraph, then cue
    matches in discussion/conclusion, then cue matches anywhere else in the paper."""
    out: list[tuple[str, str]] = []
    if "limitation" in sections:
        out += [("Limitations", s) for s in sentences(sections["limitation"])]
    m = _RUNIN_LIMITS.search(main_text)
    if m:
        out += [("Limitations paragraph", s) for s in sentences(m.group(1))]
    later = ("discussion", "conclusion")
    for name in [k for k in later if k in sections] + [k for k in sections if k not in later]:
        # The introduction's "they struggle" sentences are motivation about *other* work.
        if name in ("limitation", "front", "abstract", "introduction") or name in _NOT_OWN_RESULTS:
            continue
        out += [(name.capitalize(), s) for s in sentences(sections[name], RESULT_MAX_CHARS)
                if (_LIMIT.search(s) or _CAVEAT.search(s)) and not _OTHERS_LIMITS.search(s)
                and not _OTHERS_SUBJECT.search(s)
                # "Without probe_media, playability suffers" is an ablation finding, not a caveat,
                # unless it admits a constraint ("Due to compute limits, we ablate on a subset")
                and (_STRONG_CAVEAT.search(s)
                     or not (_ABLATION.search(s) or _ABLATION_FINDING.search(s)))]
    kept = set(_pick([s for _, s in out], len(out)))  # near-duplicate removal, first wins
    seen: set[str] = set()
    result = []
    for label, s in out:
        if s in kept and s not in seen:
            seen.add(s)
            result.append((label, s))
    return result[:n]


# Gets (section, sentence) candidates; returns indices (best first), [] for "none of these
# is a real limitation", or None to fall back to the rules.
LimitChooser = Callable[[list[tuple[str, str]]], "list[int] | None"]


def limitations_picked(sections: dict[str, str], main_text: str,
                       chooser: LimitChooser | None = None) -> tuple[list[str], str]:
    """Up to MAX_SENTENCES limitations, and who picked them: "llm" or "rules"."""
    if chooser:
        cands = limitation_candidates(sections, main_text)
        if cands:
            picks = chooser(cands)
            if picks:
                return [cands[i][1] for i in picks[:MAX_SENTENCES]], "llm"
            # An LLM "none" is only trusted when the paper has no Limitations section of its
            # own: an 8B model saying a dedicated section holds nothing is the likelier error.
            if picks == [] and "limitation" not in sections and not _RUNIN_LIMITS.search(main_text):
                return [], "llm"
    return limitations(sections, main_text), "rules"


def limitations(sections: dict[str, str], main_text: str) -> list[str]:
    """Rules-only limitations (used when no chooser is available)."""
    def own(ss: list[str]) -> list[str]:
        return [s for s in ss if not _OTHERS_LIMITS.search(s)]
    # 1. A dedicated section: its opening sentences ARE the limitations.
    if "limitation" in sections:
        found = own(sentences(sections["limitation"]))
        if found:
            return _pick(found)
    # 2. A run-in "Limitations." paragraph inside another section (common in short papers).
    m = _RUNIN_LIMITS.search(main_text)
    if m:
        found = own(sentences(m.group(1)))
        if found:
            return _pick(found)
    # 3. Otherwise sentences that admit something, from discussion/conclusion.
    pool = sentences(sections.get("discussion", "")) + sentences(sections.get("conclusion", ""))
    return _pick([s for s in own(pool) if _LIMIT.search(s)])


def build(abstract: str, raw_pdf_text: str | None, chooser: Chooser | None = None,
          limit_chooser: LimitChooser | None = None) -> Card:
    """Card from the full text when we have it; abstract-only otherwise (lab posts, failed fetches).
    `chooser` / `limit_chooser`, if given, pick the key result / limitations among the rules'
    candidates (e.g. a local LLM)."""
    if not raw_pdf_text:
        result, by = key_result(abstract, chooser=chooser)
        return Card(contributions=contributions(abstract, ""), key_result=result, key_result_by=by)
    secs = split_sections(raw_pdf_text)
    # Everything before references/appendix: where a run-in "Limitations." paragraph can sit.
    cut = re.search(r"^\s*(?:[0-9A-Z]{1,2}\.?\s+)?(References|Appendix)\s*$", raw_pdf_text,
                    re.I | re.M)
    main_text = raw_pdf_text[: cut.start()] if cut else raw_pdf_text
    # Our stored abstract (from HF/arXiv metadata) is cleaner than the PDF's; prefer it.
    abstract = abstract or secs.get("abstract", "")
    result, by = key_result(abstract, secs, chooser)
    limits, limits_by = limitations_picked(secs, main_text, limit_chooser)
    return Card(
        contributions=contributions(abstract, secs.get("introduction", "")),
        key_result=result,
        key_result_by=by,
        limitations=limits,
        limitations_by=limits_by,
        from_pdf=True,
    )
