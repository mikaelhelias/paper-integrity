# SPDX-License-Identifier: AGPL-3.0-or-later
"""BibTeX databases (.bib): the entries a paper cites, for sources shipped without a .bbl."""
from __future__ import annotations

import re

from ..model import BibEntry
from ..textutil import letters, line_at, line_offsets
from .latex import detex

_ENTRY_START = re.compile(r"@\s*([A-Za-z]+)\s*[{(]")
_CITE = re.compile(r"\\[A-Za-z]*cite[A-Za-z]*\*?\s*(?:\[[^\]]*\]\s*){0,2}\{([^}]*)\}")
_BIB_FILES = re.compile(r"\\(?:bibliography|addbibresource)\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}")
_FIELD_KEY = re.compile(r"\s*,?\s*([A-Za-z][\w\-:.]*)\s*=\s*")
_BAREWORD = re.compile(r"[^\s,#}]+")
_AND_SPLIT = re.compile(r"\s+and\s+", re.I)
_WS = re.compile(r"\s+")
_DOI_PREFIX = re.compile(r"(?i)^(?:https?://(?:dx\.)?doi\.org/|doi:)")
_YEAR_RE = re.compile(r"\b(1[89]\d\d|20\d\d)\b")
_ARXIV_NUM = re.compile(r"\d{4}\.\d{4,5}(?:v\d+)?")
_BIB_EXT = re.compile(r"\.bib$", re.I)
_MONTHS = {m: m.capitalize() for m in ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")}
_KINDS = {
    "phdthesis": "PhD thesis", "mastersthesis": "Master's thesis", "thesis": "Thesis",
    "techreport": "Technical report", "manual": "Manual", "unpublished": "Unpublished",
}


def _group_end(text: str, i: int, close: str) -> tuple[int, bool]:
    """(index just after group opened at text[i], whether closing delimiter was found)."""
    if close == '"':
        depth, j = 0, i + 1
        while j < len(text):
            c = text[j]
            if c == "\\":
                j += 2
                continue
            if c == "{":
                depth += 1
            elif c == "}" and depth > 0:
                depth -= 1
            elif c == '"' and depth == 0:
                return j + 1, True
            j += 1
        return len(text), False
    opener = text[i]
    depth = 0
    brace_depth = 0
    j = i
    while j < len(text):
        c = text[j]
        if c == "\\":
            j += 2
            continue
        if opener == "(":
            if c == "{":
                brace_depth += 1
            elif c == "}" and brace_depth > 0:
                brace_depth -= 1
            elif brace_depth == 0:
                if c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                    if depth == 0:
                        return j + 1, True
        else:
            if c == opener:
                depth += 1
            elif c == close:
                depth -= 1
                if depth == 0:
                    return j + 1, True
        j += 1
    return len(text), False


def _value(body: str, pos: int, strings: dict[str, str]) -> tuple[str, int]:
    """A field value: {…}, "…", a number or a @string name, joined with #."""
    parts = []
    while pos < len(body):
        while pos < len(body) and body[pos].isspace():
            pos += 1
        if pos >= len(body):
            break
        c = body[pos]
        if c == "{":
            end, closed = _group_end(body, pos, "}")
            parts.append(body[pos + 1 : end - (1 if closed else 0)])
        elif c == '"':
            end, closed = _group_end(body, pos, '"')
            parts.append(body[pos + 1 : end - (1 if closed else 0)])
        else:
            m = _BAREWORD.match(body, pos)
            if not m:
                break
            word = m.group(0)
            end = m.end()
            parts.append(strings.get(word.lower(), _MONTHS.get(word.lower(), word)))
        pos = end
        while pos < len(body) and body[pos].isspace():
            pos += 1
        if pos < len(body) and body[pos] == "#":
            pos += 1
            continue
        break
    return "".join(parts), pos


def _fields(body: str, strings: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    pos = 0
    while True:
        m = _FIELD_KEY.match(body, pos)
        if not m:
            break
        value, pos = _value(body, m.end(), strings)
        out[m.group(1).lower()] = value
    return out


def parse_bib(text: str) -> list[tuple[str, str, dict[str, str], int]]:
    """Entries as (key, type, raw fields, line)."""
    strings: dict[str, str] = {}
    entries = []
    offsets = line_offsets(text)
    pos = 0
    while (m := _ENTRY_START.search(text, pos)) is not None:
        kind = m.group(1).lower()
        open_at = m.end() - 1
        end, closed = _group_end(text, open_at, "}" if text[open_at] == "{" else ")")
        body = text[m.end() : end - (1 if closed else 0)]
        pos = end
        if kind in ("comment", "preamble"):
            continue
        if kind == "string":
            strings.update({k: v for k, v in _fields(body, strings).items()})
            continue
        key, _, rest = body.partition(",")
        entries.append((key.strip(), kind, _fields(rest, strings), line_at(offsets, m.start())))
    return entries


def _surnames(authors: str) -> str:
    names = []
    for person in _AND_SPLIT.split(authors.strip()):
        person = detex(person).strip()
        if not person:
            continue
        if person.lower() == "others":
            names.append("et al.")
            continue
        surname = person.split(",")[0] if "," in person else person.split()[-1]
        names.append(surname.strip())
    return ", ".join(names)


def entry_from_fields(key: str, kind: str, raw: dict[str, str], source: str) -> BibEntry | None:
    f = {k: detex(v).strip() for k, v in raw.items() if k not in ("doi", "url", "eprint", "pmid")}
    for k in ("doi", "url", "eprint", "pmid"):
        if raw.get(k):
            f[k] = _WS.sub("", raw[k]).strip("{}")
    if f.get("doi"):
        f["doi"] = _DOI_PREFIX.sub("", f["doi"])
    fields: dict[str, str] = {"key": key, "type": kind}
    authors = _surnames(raw.get("author") or raw.get("editor") or "")
    if authors:
        fields["authors"] = authors
    for k in ("title", "year", "doi", "url", "pmid"):
        if f.get(k):
            fields[k] = f[k]
    if not fields.get("year") and (m := _YEAR_RE.search(raw.get("date", ""))):
        fields["year"] = m.group(1)
    prefix = (raw.get("archiveprefix") or raw.get("eprinttype") or "").lower()
    if f.get("eprint") and (prefix == "arxiv" or _ARXIV_NUM.fullmatch(f["eprint"])):
        fields["eprint"], fields["eprinttype"] = f["eprint"], "arxiv"
    venue = f.get("journal") or f.get("journaltitle") or f.get("booktitle") or ""
    where = ", ".join(filter(None, [
        venue,
        f.get("volume") and f"vol. {f['volume']}",
        f.get("pages") and f"pp. {f['pages']}",
        _KINDS.get(kind),
        f.get("school") or f.get("institution"),
        f.get("publisher"),
        "book" if (kind in ("book", "inbook") and not f.get("publisher")) else None,
        f.get("howpublished"),
        f.get("note"),
    ]))
    # "Venue, year": a period before the year would read as part of an identifier ending the venue.
    tail = ", ".join(filter(None, [where.rstrip(". "), fields.get("year")]))
    text = ". ".join(p.rstrip(". ") for p in (authors, fields.get("title"), tail) if p)
    if fields.get("eprinttype") == "arxiv":
        text += f". arXiv:{fields['eprint']}"
    if fields.get("doi"):
        text += f". doi:{fields['doi']}"
    if fields.get("url") and not fields.get("doi"):
        text += f". {fields['url']}"
    if text and not text.endswith("."):
        text += "."
    if letters(text) < 10:
        return None
    return BibEntry(text=text, source=source, fields=fields)


def cited_entries(bib_files: list[tuple[str, str]], code: str) -> list[BibEntry]:
    """The entries of the paper's .bib files that it cites, in order of first citation
    (every entry with \\nocite{*}). Only the files named by \\bibliography or
    \\addbibresource are read when any of them is present."""
    def stem(name: str) -> str:
        return _BIB_EXT.sub("", name.strip().replace("\\", "/").split("/")[-1]).lower()

    named = {stem(n) for m in _BIB_FILES.finditer(code) for n in m.group(1).split(",") if n.strip()}

    chosen = [(n, t) for n, t in bib_files if stem(n) in named] or bib_files
    by_key: dict[str, tuple[str, str, dict, str]] = {}
    for name, text in chosen:
        for key, kind, raw, line in parse_bib(text):
            by_key.setdefault(key.lower(), (key, kind, raw, f"{name}:{line}"))
    order: list[str] = []
    seen_keys: set[str] = set()
    every = False
    for m in _CITE.finditer(code):
        for key in m.group(1).split(","):
            k = key.strip()
            if k == "*":
                every = True
            elif k:
                kl = k.lower()
                if kl not in seen_keys:
                    seen_keys.add(kl)
                    order.append(kl)
    if every:
        for kl in by_key:
            if kl not in seen_keys:
                seen_keys.add(kl)
                order.append(kl)
    out = []
    for kl in order:
        if kl in by_key:
            entry = entry_from_fields(*by_key[kl])
            if entry is not None:
                out.append(entry)
    return out
