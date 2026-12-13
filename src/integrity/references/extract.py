# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reference entries and their identifiers, from LaTeX bibliographies or the
reference section of a PDF or text file. Runs offline."""
from __future__ import annotations

import bisect
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

from ..model import Block, Document, Location
from ..textutil import join_lines, letters, normalize

_DOI = re.compile(r"\b(10\.\d{4,9}/[^\s\"<>{}]+)", re.I)
_ARXIV = re.compile(
    r"(?:arxiv(?:\.org/(?:abs|pdf)/|\s*:\s*|\s+(?:preprint\s+)?(?:arxiv:)?\s*)|abs/)"
    r"(\d{4}\.\d{4,5}|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})(v\d+)?",
    re.I,
)
_PMID = re.compile(r"\bPMID:?\s*(\d{6,9})\b", re.I)
_URL = re.compile(r"https?://\S+", re.I)
_YEAR = re.compile(r"(?<!\d)(19[0-9]\d|20[0-4]\d)(?!\d)")
_NUMBERED_BRACKET = re.compile(r"^\s*\[(\d{1,3})\]\s*")
_NUMBERED_DOT = re.compile(r"^\s*(\d{1,3})\.\s+(?=\S)")
_UNVERIFIABLE = re.compile(
    r"\b(?:retrieved from|accessed(?: on)?|available (?:at|online)|github|gitlab|zenodo|software|"
    r"isbn|press|publishers?|thesis|dissertation|technical report|tech\. rep|white ?paper|report no|"
    r"working paper|blog|website|web site|manual|documentation|patent|standard|guidelines?|"
    r"personal communication|unpublished|in press|forthcoming|(?:eds?\.|editors?)\)?|"
    r"springer|wiley|prentice|elsevier science|academic press|gordon and breach|birkh[aä]user|"
    r"lecture notes|monographs?|textbook|handbook|edition|\d(?:st|nd|rd|th) ed|"
    r"datasets?|data catalog|vizier|catalogue|project report|festschrift|physical society|"
    r"nist special publication|text retrieval conference|in:? trec)\b",
    re.I,
)
_LABEL = re.compile(r"^\s*\[[A-Za-z][A-Za-z+\-]*\d{2,4}[a-z]?\]\s*")  # alphabetic labels: [Den13], [RY99]
_STOP = {
    "the", "a", "an", "of", "and", "in", "on", "for", "to", "with", "by", "from", "at", "as", "is",
    "are", "via", "its", "their", "into", "using", "towards", "toward", "between", "based",
}


@dataclass
class Reference:
    index: int
    raw: str
    location: Location
    doi: str | None = None
    arxiv: str | None = None
    pmid: str | None = None
    url: str | None = None
    years: list[int] = field(default_factory=list)
    title: str | None = None  # from structured source or a best guess from the text
    title_given: bool = False  # True when the source states the title (not guessed)

    @property
    def looks_unverifiable(self) -> bool:
        """Books, software, web pages, reports, theses and very old works are often not indexed."""
        if self.years and max(self.years) < 1950:
            return True
        if not self.years and not (self.doi or self.arxiv or self.pmid):
            return True  # no year: usually a fragment of an entry, a web page or a dataset
        words = len(re.findall(r"[A-Za-z]{2,}", self.raw))
        return words < 6 or bool(_UNVERIFIABLE.search(self.raw)) or (
            bool(self.url) and not self.doi and not self.arxiv and not self.pmid
        )

    def to_dict(self) -> dict:
        out = {"index": self.index, "text": self.raw[:500], **self.location.to_dict()}
        for key in ("doi", "arxiv", "pmid", "url", "title"):
            if getattr(self, key):
                out[key] = getattr(self, key)
        return out


# Tokens for matching ----------------------------------------------------------------

def ascii_fold(text: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))


def tokens(text: str, stop: bool = True) -> list[str]:
    words = re.findall(r"[a-z0-9]+", ascii_fold(normalize(text)).lower())
    return [w for w in words if not (stop and w in _STOP)]


# Field extraction -------------------------------------------------------------------

def clean_doi(doi: str) -> str:
    doi = doi.strip().rstrip(".,;:]}'\"")
    doi = re.sub(r"(?i)^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", doi)
    while doi.endswith(")") and doi.count("(") < doi.count(")"):
        doi = doi[:-1]
    return doi.rstrip(".,;:]}'\"")


_VANCOUVER_AUTHORS = re.compile(
    r"^(?:[A-Z][A-Za-z'’\-]+(?: [A-Z][A-Za-z'’\-]+)? [A-Z]{1,3}, )*[A-Z][A-Za-z'’\-]+(?: [A-Z][A-Za-z'’\-]+)? [A-Z]{1,3}"
    r"(?:, et al)?\.\s+(?![A-Z]\.)"  # not followed by another initial ("Surname J. R., …" is not Vancouver)
)


def _tidy_title(title: str) -> str:
    """Cut what follows a title inside the same segment: '? In Proceedings…', ', 2023'."""
    title = re.split(r"(?<=[?!])\s+(?=In[:\s])", title, maxsplit=1)[0]
    title = re.sub(r"[,.]?\s*\(?(?:19|20)\d{2}[a-z]?\)?\.?$", "", title)
    return title.strip().rstrip(".,:;").strip()


def guess_title(raw: str) -> str | None:
    title = _guess_title(raw)
    if title:
        title = _tidy_title(title)
    return title if title and len(re.findall(r"[A-Za-z]{2,}", title)) >= 2 else None


def _guess_title(raw: str) -> str | None:
    """Best guess at the title inside a formatted reference."""
    text = normalize(raw)
    quoted = re.search(r"[\"“]([^\"”]{15,300}?)[,.]?[\"”]", text)
    if quoted:
        return quoted.group(1).strip()
    text = _NUMBERED_BRACKET.sub("", text)
    text = _NUMBERED_DOT.sub("", text)
    text = _LABEL.sub("", text)
    after_year = re.match(r"^(.{3,160}?),\s*\(?(?:19|20)\d{2}[a-z]?\)?,\s+([^,]{12,200}?),\s", text)
    if after_year and _looks_like_name_list(after_year.group(1)):
        return after_year.group(2)  # "R. Surname, 2013, Title, Journal, Vol. 38"
    springer = re.match(r"^(.{3,400}?\b[A-Z]\.(?:[A-Z]\.)*):\s+(.+)$", text)  # "Surname, J., Surname, S.: Title. In: …"
    if springer and _looks_like_authors(springer.group(1) + ","):
        first = re.split(r"\.\s+(?=In:|In\s|[A-Z][a-z]+\.?\s+\d)", springer.group(2), maxsplit=1)[0]
        if len(re.findall(r"[A-Za-z]{2,}", first)) >= 3:
            return first
    vancouver = _VANCOUVER_AUTHORS.match(text)
    if vancouver:  # "Surname AB, Surname C. Title. Journal. 2020;…": the title follows the author list
        first = re.split(r"(?<=[a-z0-9)?])\.\s+(?=[A-Z0-9])", text[vancouver.end():], maxsplit=1)[0].strip().rstrip(".")
        if len(re.findall(r"[A-Za-z]{2,}", first)) >= 3 and not _looks_like_authors(first) and not _looks_like_venue(first):
            return first
    segments = re.split(r"(?<!\b[A-Z])(?<!\bal)(?<!\bvol)(?<!\bno)(?<!\bpp)(?<!\bEd)(?<!\bed)\.\s+", text)
    for seg in segments[1:] if len(segments) > 1 else segments:
        seg = re.sub(r"^\(?\d{4}[a-z]?\)?[.,]?\s*", "", seg).strip()
        if _looks_like_authors(seg) or _looks_like_venue(seg):
            continue
        if len(re.findall(r"[A-Za-z]{2,}", seg)) >= 3:
            return seg.rstrip(".,").strip()
    return None


def _looks_like_authors(seg: str) -> bool:
    if re.search(r"\bet al\b", seg):
        return True
    initials = len(re.findall(r"\b[A-Z]\.", seg))
    return seg.count(",") >= 2 and initials >= 1 or initials >= 3 or bool(re.search(r"\(\d{4}[a-z]?\)\s*$", seg))


def _looks_like_venue(seg: str) -> bool:
    return bool(
        re.match(r"(?i)^(?:in\s|proceedings|proc\.|journal|trans\.|transactions|arxiv|advances in|conference)", seg)
        or re.search(r"(?i)\b(?:vol\.?|volume|pages?|pp\.)\s*\d", seg)
        or len(re.findall(r"\d", seg)) > len(seg) * 0.25
    )


def _looks_like_name_list(seg: str) -> bool:
    """Short text made of personal names and initials ('R. Surname', 'Surname, J. and Surname, A.')."""
    words = re.findall(r"[A-Za-z][A-Za-z'’\-]*\.?", seg)
    if not words or len(words) > 30:
        return False
    capitalised = sum(1 for w in words if w[0].isupper() or w.lower() in ("and", "et", "al.", "al", "van", "de", "der", "von"))
    return capitalised / len(words) > 0.85


_SPLIT_DOI = re.compile(r"(10\.\d{4,9}/\S*[./\-_])\s+(?=[\w./\-()]*\d[\w./\-()]*(?:\s|$))")
_SPLIT_ARXIV = re.compile(r"(?i)(arxiv\S*\s*:?\s*\d{4}\.)\s+(\d{4,5}\b)")


def _rejoin_identifiers(text: str) -> str:
    """Undo line breaks inside DOIs and arXiv identifiers ('10.1000/CONF.  2022.00555')."""
    return _SPLIT_ARXIV.sub(r"\1\2", _SPLIT_DOI.sub(r"\1", text))


def _from_text(index: int, raw: str, location: Location, fields: dict | None = None) -> Reference:
    fields = fields or {}
    text = _rejoin_identifiers(normalize(raw))
    raw_doi = fields.get("doi") or (m.group(1) if (m := _DOI.search(text)) else None)
    doi = clean_doi(raw_doi) if raw_doi else None
    eprint_kind = (fields.get("eprinttype") or fields.get("archiveprefix") or "").lower()
    arxiv = fields.get("eprint") if eprint_kind == "arxiv" else None
    if not arxiv and (m := _ARXIV.search(text)):
        arxiv = m.group(1)
    if doi and not arxiv and doi.lower().startswith("10.48550/arxiv."):
        arxiv = doi[len("10.48550/arxiv."):].rstrip(".,;")
    url = fields.get("url") or (m.group(0).rstrip(".,;)") if (m := _URL.search(text)) else None)
    raw_pmid = (fields.get("pmid") or "").strip()
    pmid = raw_pmid if raw_pmid.isdigit() else (m.group(1) if (m := _PMID.search(text)) else None)
    title = fields.get("title") or None
    return Reference(
        index=index,
        raw=text,
        location=location,
        doi=doi,
        arxiv=arxiv,
        pmid=pmid,
        url=url,
        years=[int(y) for y in _YEAR.findall(text)],
        title=title or guess_title(text),
        title_given=bool(title),
    )


# Splitting a reference section into entries ------------------------------------------------

def _split_numbered(text: str, style: str) -> list[tuple[int, str]] | None:
    """Split on [1] [2] … or 1. 2. …, requiring consecutive numbers; returns (start_offset, entry)."""
    marker = (lambda n: re.compile(rf"(?:^|\s)\[{n}\]\s")) if style == "bracket" else (lambda n: re.compile(rf"(?:^|\s){n}\.\s+(?=[A-Z\"“])"))
    starts = []
    n, pos = 1, 0
    while True:
        m = marker(n).search(text, pos)
        if not m:
            break
        starts.append(m.start())
        pos, n = m.end(), n + 1
    if len(starts) < 3 or starts[0] > 5:  # a list must begin with entry 1
        return None
    starts.append(len(text))
    return [(a, text[a:b].strip()) for a, b in zip(starts, starts[1:])]


_AUTHOR_START = re.compile(r"(?<=[.)])\s+(?=[A-Z][A-Za-zÀ-ÿ'’\-]+,\s+(?:[A-Z]\.|[A-Z][a-z]+))")


_HEADING_LINE = re.compile(r"(?i)^\W*(?:\d+\.?\s*)?(?:references|bibliography|literature cited|works cited|reference list)\W*$")
_NOISE_LINE = re.compile(r"^\s*(?:\d{1,4}|page \d+.*)\s*$", re.I)


def _split_by_lines(blocks: list[Block]) -> list[tuple[str, Block]] | None:
    """Split a PDF reference list using line positions: with a hanging indent, an entry
    starts at each line that begins at the column margin."""
    lines = [(normalize(t), box, b) for b in blocks for t, box in b.lines]
    lines = [ln for ln in lines if ln[0] and not _HEADING_LINE.match(ln[0]) and not _NOISE_LINE.match(ln[0])]
    if len(lines) < 4:
        return None
    # Columns and margins from line starts that recur (a stray mid-column line must not set them).
    by_page: dict = {}
    for _text, box, b in lines:
        by_page.setdefault(b.page, Counter())[round(box[0])] += 1
    col_split: dict = {}
    for page, counts in by_page.items():
        frequent = sorted(x for x, n in counts.items() if n >= 2) or sorted(counts)
        left = frequent[0]
        right = next((x for x in frequent if x > left + 150), None)
        col_split[page] = (left + right) / 2 if right is not None else None

    def column(box, page):
        split = col_split[page]
        return int(split is not None and box[0] >= split)

    starts: dict = {}
    for _text, box, b in lines:
        starts.setdefault((b.page, column(box, b.page)), Counter())[round(box[0])] += 1
    margins = {
        key: min((x for x, n in counts.items() if n >= 2), default=min(counts)) for key, counts in starts.items()
    }
    indented = [box[0] > margins[(b.page, column(box, b.page))] + 3 for _, box, b in lines]
    share = sum(indented) / len(indented)
    if not (0.2 <= share <= 0.85):
        return None  # no hanging indent
    entries: list[tuple[list[str], Block]] = []
    for (text, _box, b), indent in zip(lines, indented):
        if not indent or not entries:
            entries.append(([text], b))
        else:
            entries[-1][0].append(text)
    return [(join_lines(parts), b) for parts, b in entries]


def split_entries(blocks: list[Block]) -> list[tuple[str, Block]]:
    if not blocks:
        return []
    texts = [normalize(b.text) for b in blocks]
    if texts and _HEADING_LINE.match(texts[0]):
        blocks, texts = blocks[1:], texts[1:]
    joined = " ".join(texts)
    numbered = _split_numbered(joined, "bracket") or _split_numbered(joined, "dot")
    if not numbered and any(b.lines for b in blocks):
        by_lines = _split_by_lines(blocks)
        if by_lines:
            return by_lines
    if numbered:
        offsets, pos = [], 0
        for t in texts:
            offsets.append(pos)
            pos += len(t) + 1
        return [(part, blocks[max(0, bisect.bisect_right(offsets, at) - 1)]) for at, part in numbered]
    out: list[tuple[str, Block]] = []
    for text, block in zip(texts, blocks):
        pieces = _AUTHOR_START.split(text) if len(text) > 400 else [text]
        out.extend((p, block) for p in pieces)
    return out


def extract_references(doc: Document) -> list[Reference]:
    refs: list[Reference] = []
    seen: set[str] = set()
    if doc.bib_entries:
        for entry in doc.bib_entries:
            key = normalize(entry.text).lower()
            if key in seen:
                continue
            seen.add(key)
            refs.append(_from_text(len(refs) + 1, entry.text, Location(source=entry.source, section="references"), entry.fields))
        return refs
    ref_blocks = [b for b in doc.blocks if b.section == "references"]
    entries: list[tuple[str, Block]] = []
    for text, block in split_entries(ref_blocks):
        text = _NUMBERED_BRACKET.sub("", text)
        # A fragment holding only an identifier ("arXiv preprint arXiv:2201.00001.") belongs to the entry before it.
        bare = re.sub(r"(?i)arxiv(?: preprint)?|abs/|doi:?|https?://\S+|10\.\d{4,9}/\S+|\d{4}\.\d{4,5}(?:v\d+)?|[^A-Za-z]", "", text)
        if entries and len(bare) < 12:
            entries[-1] = (entries[-1][0] + " " + text, entries[-1][1])
            continue
        entries.append((text, block))
    for text, block in entries:
        if letters(text) < 15:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        refs.append(_from_text(len(refs) + 1, text, Location(page=block.page, source=block.source, section="references")))
    return refs
