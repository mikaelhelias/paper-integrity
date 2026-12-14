# SPDX-License-Identifier: AGPL-3.0-or-later
"""Detect known misidentified or cross-contaminated cell lines (list taken from Cellosaurus).

Matches cell-line names in body text (never in the reference list) when biomedical
cell-culture context is present, and downgrades a line to INFO if the paper itself states
that this line is misidentified. Saying that cells were authenticated is not such a statement.
"""
from __future__ import annotations

import re

from ..model import Document, Finding, Location, Strength
from ..ruleset import Rules
from ..textutil import normalize, snippet

NAME = "celllines"

_CELL_CONTEXT = re.compile(
    r"\b(?:cell\s+lines?|cells|cultured|culture\s+medium|in\s+vitro|xenografts?|transfected|"
    r"ATCC|ECACC|DSMZ|CCTCC|DMEM|RPMI[\-\s]?1640|FBS|fetal\s+bovine\s+serum|passage|"
    r"carcinoma|adenocarcinoma|hepatoma|glioblastoma|melanoma|leukemia|leukaemia|sarcoma|"
    r"myeloma|lymphoma|epithelial|endothelial|monolayer|confluence|trypsin|MTT|CCK[\-\s]?8|"
    r"western\s+blot|apoptosis|proliferation|invasion|migration|transwell)\b",
    re.I,
)
_STRICT_ADJACENT = re.compile(
    r"\b(?:cell\s+lines?|cells|cultured|human|ATCC|ECACC|DSMZ|CCTCC|xenografts?|monolayer|"
    r"carcinoma|adenocarcinoma|hepatoma|glioblastoma|melanoma|epithelial|endothelial|"
    r"subline|strain)\b",
    re.I,
)
_JOINED_BEFORE = re.compile(r"[A-Za-z0-9\u0370-\u03ff][\-_]$")  # "CHO-K1", "NF-KB", "TAK1_FL": part of another name
_JOINED_AFTER = re.compile(r"^(?:_|-(?:\d|[A-Z]{2}))")  # "FL-1", "FL-WT"
_KINASE_BEFORE = re.compile(r"\bS6\s$")  # "S6 K1", the kinase
_IN_SEQUENCE = re.compile(r"(?:[ACGTU]{5,}[\s\-]*$)|(?:5\s*['\u2032\u2019][\s\-]*[ACGTU\s]*$)")  # end of a printed primer
_UNIT_BEFORE = re.compile(r"\b\d+(?:[.,]\d+)?\s*$")
_ADDRESS_AROUND = re.compile(r",\s*$")
_ADDRESS_AFTER = re.compile(r"^\s*(?:,\s*(?:USA|US|United\s+States|\d{5})\b|\d{5}\b)", re.I)


def _strict_match_valid(text: str, start: int, end: int) -> bool:
    """Short/ambiguous cell-line names (e.g. 'FL', 'KB', 'M14', 'WISH') must not be file sizes
    ('105267 KB'), US state abbreviations ('Miami, FL, USA'), or far from cell-line wording."""
    before = text[max(0, start - 20):start]
    after = text[end:min(len(text), end + 24)]
    if _UNIT_BEFORE.search(before) or _KINASE_BEFORE.search(before) or _IN_SEQUENCE.search(before):
        return False
    if _JOINED_AFTER.search(after):
        return False
    if _ADDRESS_AROUND.search(before) and _ADDRESS_AFTER.search(after):
        return False
    window = text[max(0, start - 45):min(len(text), end + 45)]
    return bool(_STRICT_ADJACENT.search(window))
# What a paper says when it knows a line is not what its name claims. Routine authentication ("authenticated
# by STR profiling", "no cross-contamination was found") says nothing of the kind and is not matched.
_PROBLEM = re.compile(
    r"\bICLAC\b|\bInternational\s+Cell\s+Line\s+Authentication\s+Committee\b|\bmis-?identified\b|\bmis-?identification\b|"
    r"\bproblematic\s+cell\s+lines?\b|\bfalse\s+cell\s+lines?\b|"
    r"\bcross[\-\s]?contaminated\b|\bcell[\-\s]lines?\s+(?:cross[\-\s]?)?contamination\b|"
    r"\bcontaminat(?:ed|ion)\s+(?:with|by|of|from)\s+(?:the\s+)?(?:HeLa|T[\-\s]?24|M14|HT[\-\s]?29|GLAG[\-\s]?66|MKN[\-\s]?74)\b|"
    r"\bHeLa[\-\s](?:cells?[\-\s])?(?:contaminat\w+|deriv\w+|hybrids?|origin)\b|"
    r"\b(?:derived|derivatives?|originated?|originates?)\s+(?:from|of)\s+(?:the\s+)?HeLa\b|"
    r"\b(?:actually|in\s+fact|known\s+to\s+be|shown\s+to\s+be|found\s+to\s+be|identified\s+as|identical\s+to)\s+(?:the\s+)?"
    r"(?:HeLa|T[\-\s]?24|M14|HT[\-\s]?29|OVCAR[\-\s]?8|GLAG[\-\s]?66|MKN[\-\s]?74)\b",
    re.I,
)
_DENIED_BEFORE = re.compile(
    r"\b(?:no|not|none|never|without|neither|nor|free\s+(?:of|from)|absence\s+of|avoid\w*|prevent\w*|exclud\w+|"
    r"rul(?:e|ed|ing)\s+out)\b[^.;]{0,80}$", re.I)
_DENIED_AFTER = re.compile(r"^[^.;]{0,40}\b(?:was|were|is|are)\s+(?:not|never|excluded|ruled\s+out)\b", re.I)
_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(])")
_OWN_LINES = re.compile(r"\b(?:our|we|this\s+study|present\s+study|this\s+work|these\s+(?:cell\s+)?lines)\b", re.I)


def _states_problem(sentence: str) -> bool:
    """True when the sentence says a cell line is misidentified, and not that none is."""
    return any(not _DENIED_BEFORE.search(sentence[:m.start()]) and not _DENIED_AFTER.search(sentence[m.end():])
               for m in _PROBLEM.finditer(sentence))


def _acknowledged(norm_blocks, lines: dict[str, list]) -> set[str]:
    """The lines (canonical names) whose identity problem the paper states. A statement counts for the
    lines its sentence names; when it names none, for those of the sentence before, and a general
    statement about the authors' own cell lines counts for all of them."""
    out: set[str] = set()
    for _, text in norm_blocks:
        if not _PROBLEM.search(text):
            continue
        sentences = _SENTENCE_END.split(text)
        for i, sentence in enumerate(sentences):
            if not _states_problem(sentence):
                continue
            named: set[str] = set()
            for part in (sentence, sentences[i - 1] if i else ""):
                named = {canon for canon, patterns in lines.items() if any(p.search(part) for p in patterns)}
                if named:
                    break
            if not named and _OWN_LINES.search(sentence):
                named = set(lines)
            out |= named
    return out


# Deduplicate aliases that refer to the same canonical line (e.g. L-02 / LO2 / L02, EC109 / Eca-109)
_CANON_ALIAS = {
    "int 407": "INT 407", "intestine 407": "INT 407", "int-407": "INT 407",
    "l-02": "L-02", "lo2": "L-02", "l02": "L-02",
    "ec109": "Eca-109", "eca-109": "Eca-109",
    "spc-a-1": "SPC-A-1", "spc-a1": "SPC-A-1",
    "ecv304": "ECV304", "ecv-304": "ECV304",
    "nci/adr-res": "NCI/ADR-RES", "nci-adr-res": "NCI/ADR-RES",
    "l132": "L132", "l-132": "L132",
    "sw-527": "SW-527", "sw527": "SW-527",
}


def _canonical_line(name: str) -> str:
    return _CANON_ALIAS.get(name.lower(), name)


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_HYPHEN_WORD_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_INDEX_CACHE: dict[tuple[tuple[str, int], ...], tuple[dict[str, list], list]] = {}


def _anchor_tokens(name: str) -> list[str]:
    """Exact set of possible leading alphanumeric tokens for a cell-line name whose hyphens
    are optional (`[\\-\\s]?`) and other punctuation/spaces are mandatory boundaries."""
    m = _HYPHEN_WORD_RE.search(name.lower())
    if not m:
        return []
    parts = m.group(0).split("-")
    out: list[str] = []
    acc = ""
    for part in parts:
        acc += part
        out.append(acc)
    return out


def _token_index(cell_lines) -> tuple[dict[str, list], list]:
    """Inverted index from leading lowercase alphanumeric token -> candidate CellLine entries."""
    sig = tuple((e.regex.pattern, e.regex.flags) for e in cell_lines)
    cached = _INDEX_CACHE.get(sig)
    if cached is not None:
        return cached
    by_token: dict[str, list] = {}
    fallback: list = []
    for entry in cell_lines:
        anchors = _anchor_tokens(entry.name)
        if not anchors:
            fallback.append(entry)
        else:
            for tok in anchors:
                by_token.setdefault(tok, []).append(entry)
    if len(_INDEX_CACHE) > 8:
        _INDEX_CACHE.clear()
    _INDEX_CACHE[sig] = (by_token, fallback)
    return by_token, fallback


def detect(doc: Document, rules: Rules) -> list[Finding]:
    if not rules.cell_lines:
        return []
    body_blocks = [b for b in doc.blocks if b.section != "references"]
    if not body_blocks:
        return []

    norm_blocks = [(b, normalize(b.text)) for b in body_blocks]
    paper_has_cell_ctx = any(_CELL_CONTEXT.search(text) for _, text in norm_blocks)
    if not paper_has_cell_ctx:
        return []
    whole = " ".join(text for _, text in norm_blocks).lower()
    cell_lines = [e for e in rules.cell_lines if not e.needs_word or e.needs_word in whole]
    by_token, fallback = _token_index(cell_lines)
    indexed_tokens = by_token.keys()

    # Track per canonical cell line: (CellLine, first_block, first_match_span, count, text, patterns)
    hits: dict[str, list] = {}
    for block, text in norm_blocks:
        toks = set(_TOKEN_RE.findall(text.lower()))
        matched_toks = toks & indexed_tokens
        if not matched_toks and not fallback:
            continue
        candidates = list(fallback)
        seen_ids: set[int] = {id(e) for e in candidates}
        for tok in matched_toks:
            for entry in by_token[tok]:
                eid = id(entry)
                if eid not in seen_ids:
                    seen_ids.add(eid)
                    candidates.append(entry)
        for entry in candidates:
            matches = [m for m in entry.regex.finditer(text) if not _JOINED_BEFORE.search(text[max(0, m.start() - 2):m.start()])]
            if not matches:
                continue
            if entry.strict_context:
                matches = [m for m in matches if _strict_match_valid(text, m.start(), m.end())]
                if not matches:
                    continue
            first = matches[0]
            canon = _canonical_line(entry.name)
            count = len(matches)
            if canon not in hits:
                hits[canon] = [entry, block, first.span(), count, text, [entry.regex]]
            else:
                hits[canon][3] += count
                if entry.regex not in hits[canon][5]:
                    hits[canon][5].append(entry.regex)

    if not hits:
        return []

    known = _acknowledged(norm_blocks, {canon: rec[5] for canon, rec in hits.items()})
    unacked = [canon for canon in hits if canon not in known]
    findings: list[Finding] = []
    for canon, (entry, block, span, count, text, _patterns) in hits.items():
        acknowledged = canon in known
        if acknowledged:
            strength = Strength.INFO
            title = f"Misidentified cell line '{entry.name}' (the paper states the identity problem)"
        else:
            strength = Strength.STRONG if len(unacked) >= 2 else Strength.MODERATE
            title = f"Misidentified cell line '{entry.name}' (actually {entry.authentic})"
        findings.append(
            Finding(
                detector="celllines",
                category="misidentified_cell_line",
                strength=strength,
                title=title,
                location=Location(page=block.page, bbox=block.bbox, source=block.source),
                evidence=snippet(text, span[0], span[1]),
                details={
                    "cell_line": entry.name,
                    "claimed_origin": entry.claimed,
                    "authentic_origin": entry.authentic,
                    "cellosaurus": entry.cellosaurus,
                    "occurrences": count,
                    "acknowledged": acknowledged,
                },
            )
        )
    return findings
