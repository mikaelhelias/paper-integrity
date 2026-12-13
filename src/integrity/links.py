# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where a paper can be read online: its DOI or arXiv identifier as printed on the first page,
or a PubMed Central or arXiv identifier in the file's path (as the harvester names folders)."""
from __future__ import annotations

import re
from typing import Any

DOI = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)")
ARXIV = re.compile(r"\barXiv:\s*(\d{4}\.\d{4,5}(?:v\d+)?)", re.I)
PATH_ARXIV = re.compile(r"(?<![\d.])(\d{4}\.\d{4,5}(?:v\d+)?)(?![\d.])")
PATH_PMC = re.compile(r"\b(PMC\d{5,})")


# A DOI as printed, also when a line break or a space splits it after a slash, full stop or hyphen.
_PRINTED_DOI = re.compile(r"\b10\.\d{4,9}/\s?[-._;()/:A-Za-z0-9]+")
_LABELLED_DOI = re.compile(r"\bdoi:\s*(10\.\d{4,9}/[A-Za-z][-._;()/:A-Za-z]*)\s*$", re.I | re.M)
_REST = re.compile(r"\s+([A-Za-z0-9][-._;()/:A-Za-z0-9]*)")
_REPEATED_PREFIX = re.compile(r"^(10\.\d{4,9}/)(?=10\.\d{4,9}/)")
# pages of the journal that belong to an article: reporting checklist, data sharing statement, disclosure form, peer review file
_SIDE_PAGE = re.compile(r"/(?:rc|dss|coif|prf|-/DCSupplemental)$", re.I)
_OF_ANOTHER = re.compile(r"(?:commentary|correct(?:ion|ed)|corrigendum|erratum|retract(?:ion|ed)|suppl(?:ement\w*)?|PMC\d+|PMID:?\s*\d+)[^\n]{0,30}$", re.I)


def _clean(doi: str) -> str:
    doi = _REPEATED_PREFIX.sub("", re.sub(r"\s", "", doi)).rstrip(".,;:")
    if doi.count("(") < doi.count(")"):
        doi = doi.rstrip(").,;:")
    return _SIDE_PAGE.sub("", doi)


def printed_dois(text: str) -> list[str]:
    """The DOIs a first page gives for the paper itself, in order. Those of notices, commentaries and
    cited articles are left out, as are broken ones ("10.1000/jex." before a line break)."""
    out: list[str] = []
    for m in _PRINTED_DOI.finditer(text):
        if _OF_ANOTHER.search(text[max(0, m.start() - 60):m.start()]) or re.match(r"[.,;\s]*PMC?ID\b", text[m.end():m.end() + 12]):
            continue
        doi = m.group(0)
        if not re.search(r"\d", doi.split("/", 1)[1]) or doi[-1] in ".-":
            rest = _REST.match(text, m.end())
            if rest and re.search(r"\d", rest.group(1)):
                doi += rest.group(1)
        doi = _clean(doi)
        if re.search(r"\d", doi.split("/", 1)[-1]) and doi not in out:
            out.append(doi)
    return out


def _own_doi(doc, text: str) -> str | None:
    """The DOI field of the file where the format has one (JATS XML). For a PDF the DOI in its
    metadata, unless the first page gives only another one, else the first one printed there."""
    meta = doc.metadata
    if meta.get("doi"):
        return str(meta["doi"])
    stated = [str(meta["xmp_doi"])] if meta.get("xmp_doi") else []
    stated += printed_dois("\n".join(str(meta.get(k) or "") for k in ("subject", "title", "keywords")))
    stated = [d for d in map(_clean, stated) if DOI.fullmatch(d)]
    printed = printed_dois(text)
    plain = re.sub(r"\s", "", text).lower()
    if confirmed := next((d for d in stated if d.lower() in plain), None):
        return confirmed
    if printed or stated:
        return (printed + stated)[0]
    whole = _LABELLED_DOI.search(text)  # a DOI without any digit after its prefix: rare, so only when labelled
    return _clean(whole.group(1)) if whole else None


def identifiers(doc) -> dict[str, str]:
    """The paper's own DOI and arXiv identifier, from the file's own fields or the text of its first
    page (references left out), where most papers print them."""
    first = [b.text for b in doc.blocks if b.section != "references" and (b.page in (None, 1))][:40]
    text = "\n".join(first)
    out: dict[str, str] = {}
    if doi := _own_doi(doc, text):
        out["doi"] = doi
    if m := ARXIV.search(text):
        out["arxiv"] = m.group(1)
    return out


def paper_link(report: dict[str, Any], path: str | None = None) -> str | None:
    """A web address for the paper: the harvested landing page, else the DOI, else an arXiv or
    PMC page worked out from the identifiers or the file's path; None when there is nothing."""
    work = report.get("work") or {}
    if str(work.get("landing") or "").startswith("https://"):
        return work["landing"]
    paper = report.get("paper") or {}
    if paper.get("doi"):
        return "https://doi.org/" + paper["doi"]
    if paper.get("arxiv"):
        return "https://arxiv.org/abs/" + paper["arxiv"]
    where = str(path or (report.get("file") or {}).get("path") or "")
    if m := PATH_PMC.search(where):
        return f"https://pmc.ncbi.nlm.nih.gov/articles/{m.group(1)}/"
    if m := PATH_ARXIV.search(where.replace("\\", "/")):
        return "https://arxiv.org/abs/" + m.group(1)
    return None
