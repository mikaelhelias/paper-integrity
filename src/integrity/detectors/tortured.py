# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tortured phrases: paraphrasing-tool substitutions for established terms
("counterfeit consciousness" for "artificial intelligence")."""
from __future__ import annotations

from typing import Any

from ..model import Document, Finding, Location, Strength
from ..ruleset import Phrase, Rules, token_breaks, tokenize
from ..textutil import normalize, snippet

NAME = "tortured_phrases"


def _same(word: str, expected: str, last: bool) -> bool:
    if word == expected:
        return True
    if not last:
        return False
    if word in (expected + "s", expected + "es"):
        return True
    return len(expected) > 2 and expected.endswith("y") and expected[-2] not in "aeiou" and word == expected[:-1] + "ies"


def find_phrases(text: str, rules: Rules) -> list[tuple[Phrase, int, int]]:
    """Listed phrases in `text`. The words of a phrase must follow each other within one clause:
    hyphens and spaces may separate them, sentence or clause punctuation only where the listed
    phrase has it too ("results. Likewise" is not "results likewise")."""
    toks = tokenize(text)
    breaks = token_breaks(text, toks)
    hits = []
    i = 0
    while i < len(toks):
        best = None
        for entry in rules.tortured.index.get(toks[i][0], ()):
            n = len(entry.tokens)
            if i + n <= len(toks) and all(
                _same(toks[i + j][0], entry.tokens[j], j == n - 1) for j in range(n)
            ) and all(not b or p for b, p in zip(breaks[i:i + n - 1], entry.breaks)):
                if best is None or n > len(best.tokens):
                    best = entry
        if best:
            n = len(best.tokens)
            hits.append((best, toks[i][1], toks[i + n - 1][2]))
            i += n
        else:
            i += 1
    return hits


def _strength(distinct: int) -> Strength:
    if distinct >= 4:
        return Strength.STRONG
    if distinct >= 2:
        return Strength.MODERATE
    return Strength.WEAK


def detect(doc: Document, rules: Rules) -> list[Finding]:
    occurrences: list[dict[str, Any]] = []
    for block in doc.blocks:
        text = normalize(block.text)
        for phrase, start, end in find_phrases(text, rules):
            occurrences.append(
                {
                    "phrase": text[start:end],
                    "listed": phrase.phrase,
                    "expected": phrase.expected,
                    "page": block.page,
                    "source": block.source,
                    "section": block.section,
                    "context": snippet(text, start, end),
                }
            )
    if not occurrences:
        return []

    main = [o for o in occurrences if o["section"] != "references"]
    refs = [o for o in occurrences if o["section"] == "references"]
    # one listed phrase counts once, however it is spelt ("supply chain" and "supply-chain")
    first_seen: dict[str, dict[str, Any]] = {}
    for o in main:
        first_seen.setdefault(o["listed"], o)
    distinct = sorted(first_seen)
    findings = []
    if main:
        first = main[0]
        examples = "; ".join(f"\"{first_seen[p]['phrase']}\" (for \"{first_seen[p]['expected']}\")" for p in distinct[:5])
        findings.append(
            Finding(
                detector=NAME,
                category="tortured_phrases",
                strength=_strength(len(distinct)),
                title=f"{len(distinct)} distinct tortured phrase{'s' if len(distinct) != 1 else ''} "
                f"({len(main)} occurrence{'s' if len(main) != 1 else ''})",
                evidence=examples,
                location=Location(page=first["page"], source=first["source"], section=first["section"]),
                explanation="Unusual synonyms for established terms, typical of text run through a paraphrasing tool "
                "to disguise copying. One phrase can be a coincidence; several are a strong signal.",
                details={"occurrences": main},
            )
        )
    if refs:
        findings.append(
            Finding(
                detector=NAME,
                category="tortured_phrases_in_references",
                strength=Strength.INFO,
                title=f"Tortured phrases in the reference list ({len(refs)})",
                evidence="; ".join(f"\"{o['phrase']}\"" for o in refs[:5]),
                location=Location(page=refs[0]["page"], source=refs[0]["source"], section="references"),
                explanation="Cited works whose titles contain tortured phrases; the cited papers may be worth checking.",
                details={"occurrences": refs},
            )
        )
    return findings
