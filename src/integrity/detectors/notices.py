# SPDX-License-Identifier: AGPL-3.0-or-later
"""Retraction, expression-of-concern and correction notices that the paper's own file records.

Publishers' XML (JATS, as in PubMed Central) links a paper to the notices published about it, and the
title of a retracted paper often starts with "RETRACTED ARTICLE:". The file says what was known when it
was saved: a notice published later is not in it.
"""
from __future__ import annotations

import re

from ..model import Document, Finding, Location, Strength
from ..textutil import normalize

NAME = "notices"

_TITLE = re.compile(r"^\s*(?:(retracted|withdrawn)(?:\s+(?:article|paper|manuscript))?\s*[:.\u2013\u2014-]"
                    r"|(expression\s+of\s+concern)\s*[:.\u2013\u2014-])", re.I)
_ADDRESS = {"pmc": "https://pmc.ncbi.nlm.nih.gov/articles/{}/", "pubmed": "https://pubmed.ncbi.nlm.nih.gov/{}/",
            "doi": "https://doi.org/{}"}
_KINDS = (  # what the relation's name contains, in order of weight
    ("retraction", ("retraction", "withdrawal"), Strength.STRONG, "This paper has been retracted",
     "The file links to a retraction notice, or its title says so. Read the notice for the reasons."),
    ("concern", ("concern",), Strength.MODERATE, "This paper carries an expression of concern",
     "The file links to an expression of concern. Read the notice for what is in doubt."),
    ("correction", ("correction", "corrigendum", "erratum"), Strength.INFO, "A correction to this paper has been published",
     "Read the notice to see which figures or statements were replaced. A correction is a normal part of the "
     "record, so it does not raise the paper's priority."),
)
_NOTICE_TYPES = ("retraction", "correction", "expression-of-concern", "addendum")


def detect(doc: Document, rules=None) -> list[Finding]:
    meta = doc.metadata or {}
    if str(meta.get("article_type") or "").lower() in _NOTICE_TYPES:
        return []  # the file is itself a notice about another paper
    notices: dict[str, list[dict[str, str]]] = {}
    for rel in meta.get("related_articles") or []:
        relation = str(rel.get("type") or "").lower()
        if not relation.endswith("-forward"):  # "retracted-article" and the like point the other way
            continue
        kind = next((k for k, words, *_ in _KINDS if any(w in relation for w in words)), None)
        if kind:
            address = _ADDRESS.get(str(rel.get("kind") or "").lower())
            item = {"relation": relation, "id": str(rel.get("id") or "")}
            if address and item["id"]:
                item["url"] = address.format(item["id"])
            if item not in notices.setdefault(kind, []):
                notices[kind].append(item)
    title = normalize(doc.title or "")
    if m := _TITLE.match(title):
        notices.setdefault("retraction" if m.group(1) else "concern", [])

    findings = []
    for kind, _words, strength, text, explanation in _KINDS:
        if kind not in notices:
            continue
        items = notices[kind]
        evidence = "; ".join(i.get("url") or i["id"] or i["relation"] for i in items) or f"Title: {title[:160]}"
        findings.append(Finding(
            detector=NAME, category="publication_notice", strength=strength, title=text, evidence=evidence,
            location=Location(section="metadata"), explanation=explanation,
            details={"notice": kind, "notices": items},
        ))
    return findings
