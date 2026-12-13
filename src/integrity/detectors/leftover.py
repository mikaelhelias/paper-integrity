# SPDX-License-Identifier: AGPL-3.0-or-later
"""Leftover chatbot text and residual prompts ("As an AI language model",
"Certainly! Here is", "Regenerate response", "Rewrite the following…")."""
from __future__ import annotations

from ..model import Document, Finding, Location, Strength
from ..ruleset import Rules
from ..textutil import inside_quotes, normalize, snippet

NAME = "leftover_text"
MAX_FINDINGS = 50


def detect(doc: Document, rules: Rules) -> list[Finding]:
    findings: list[Finding] = []
    seen: set[tuple[str, str]] = set()

    def add(pattern, strength: Strength, notes: list[str], text: str, start: int, end: int, location: Location,
            bucket: str):
        evidence = snippet(text, start, end)
        key = (pattern.id, text[start:end].lower() + "|" + bucket)
        if key in seen:
            return
        seen.add(key)
        explanation = "Wording typical of a chatbot reply or of a prompt given to one, left in the text."
        if notes:
            explanation += " Weighted down: " + "; ".join(notes) + "."
        findings.append(
            Finding(
                detector=NAME,
                category="leftover_chatbot_text" if not pattern.id.startswith("prompt-") else "residual_prompt",
                strength=strength,
                title=pattern.label,
                evidence=evidence,
                location=location,
                explanation=explanation,
                details={"pattern": pattern.id, "match": text[start:end]},
            )
        )

    for idx, block in enumerate(doc.blocks):
        text = normalize(block.text)
        bucket = block.source or (str(block.page) if block.page is not None else f"block:{idx}")
        for pattern, m in _matches(rules, text):
            strength = pattern.strength
            notes: list[str] = []
            if block.section == "references":
                strength, notes = strength.weaker(), notes + ["in the reference list"]
            elif block.section == "appendix" and pattern.id in ("markdown-bold", "markdown-heading"):
                strength, notes = strength.weaker(), notes + ["in an appendix (often prompt templates)"]
            if doc.llm_topic:  # such papers show model outputs as examples
                strength, notes = strength.at_most(Strength.WEAK), notes + ["the paper is about language models"]
            if inside_quotes(text, m.start()):
                strength, notes = strength.weaker(), notes + ["inside quotation marks"]
            add(pattern, strength, notes, text, m.start(), m.end(),
                Location(page=block.page, bbox=block.bbox, section=block.section, source=block.source), bucket)

    for comment in doc.comments:
        text = normalize(comment.text)
        for pattern, m in _matches(rules, text):
            strength = pattern.strength.at_most(Strength.MODERATE)
            notes = ["in a LaTeX comment, not visible in the paper"]
            if doc.llm_topic:
                strength, notes = strength.weaker(), notes + ["the paper is about language models"]
            add(pattern, strength, notes, text, m.start(), m.end(), Location(source=comment.source), comment.source)
    if len(findings) > MAX_FINDINGS:
        findings.sort(key=lambda f: -f.strength.rank)
        findings = findings[:MAX_FINDINGS]
    return findings


def _matches(rules: Rules, text: str):
    """Pattern matches in `text`, strongest first, dropping matches that overlap a stronger one."""
    candidates = [(p, m) for p in rules.leftover for m in p.regex.finditer(text)]
    candidates.sort(key=lambda pm: (-pm[0].strength.rank, pm[1].start()))
    kept: list = []
    for p, m in candidates:
        if all(m.end() <= k.start() or m.start() >= k.end() for _, k in kept):
            kept.append((p, m))
    kept.sort(key=lambda pm: pm[1].start())
    return kept
