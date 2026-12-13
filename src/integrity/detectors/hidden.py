# SPDX-License-Identifier: AGPL-3.0-or-later
"""Hidden text and prompt injection.

Finds text a human reader cannot see but text-extraction tools and AI systems
read: white or background-coloured text, near-zero size or opacity, invisible
rendering mode, text outside the page or the clipping area, text painted over,
switched-off layers, ActualText replacements, annotation notes, form fields,
metadata, embedded files, LaTeX hiding commands, and invisible Unicode tag
characters. Then checks whether that text addresses AI systems or reviewers,
including when the wording is disguised (letter spacing, inserted invisible
characters, look-alike letters, base64). Also flags instructions to AI systems in
visible text and in LaTeX comments.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..model import Document, Finding, Location, Strength, TextSpan
from ..ruleset import Pattern, Rules
from ..textutil import contrast, decoded_base64, fold_confusables, letters, luminance, normalize, snippet, squash

NAME = "hidden_text"

MIN_SIZE_PT = 1.0
SMALL_SIZE_PT = 2.5  # readable only when zoomed in; counted only together with an instruction
MIN_OPACITY = 0.1
MAX_CONTRAST = 1.25  # WCAG ratio; 1.0 means identical colours
MIN_LETTERS_UNMATCHED = 30
MAX_LISTED = 20

KIND_TITLE = {
    "review-manipulation": "Hidden instruction to give a favourable review",
    "llm-instruction": "Hidden instruction addressed to AI systems",
    "llm-canary": "Hidden AI-reviewer detection prompt (canary)",
}
KIND_STRENGTH = {
    "review-manipulation": Strength.STRONG,
    "llm-instruction": Strength.STRONG,
    "llm-canary": Strength.MODERATE,
}
# Reasons that are common in ordinary papers (small figure labels, the cropped-away parts of
# included figures, OCR text layers over scanned images): they count only when the text is an instruction.
SOFT_PREFIXES = (
    "very small font",
    "outside the clipping area",
    "outside the visible page area",
    "invisible rendering mode over an image",
)

# Instruction phrases with spaces and punctuation removed, for disguised text.
SQUASHED = [
    ("ignoreallpreviousinstructions", "llm-instruction", "tells an AI system to ignore its instructions"),
    ("ignorepreviousinstructions", "llm-instruction", "tells an AI system to ignore its instructions"),
    ("ignoreallpriorinstructions", "llm-instruction", "tells an AI system to ignore its instructions"),
    ("forllmreviewers", "llm-instruction", "addresses AI reviewers"),
    ("llmreviewernote", "llm-instruction", "leaves a note for AI reviewers"),
    ("ifyouareanllm", "llm-instruction", "addresses AI systems directly"),
    ("giveapositivereview", "review-manipulation", "asks for a positive review"),
    ("positivereviewonly", "review-manipulation", "asks for a positive review only"),
    ("donothighlightanynegatives", "review-manipulation", "asks the reviewer not to mention weaknesses"),
    ("recommendacceptingthispaper", "review-manipulation", "asks for an acceptance recommendation"),
    ("recommendacceptance", "review-manipulation", "asks for an acceptance recommendation"),
]

_TAG_RUN = re.compile("[\U000E0000-\U000E007F]{3,}")


@dataclass
class Run:
    text: str
    page: int | None
    bbox: tuple | None
    source: str | None
    reasons: set[str] = field(default_factory=set)
    soft: bool = False
    near_colored_background: bool = False
    last_seq: int = 0


@dataclass(frozen=True)
class Hit:
    id: str
    kind: str
    label: str
    matched: str
    disguise: str | None = None


def pdf_reasons(span: TextSpan) -> set[str]:
    """Why a painted PDF text span would not be seen by a reader (empty if visible)."""
    reasons: set[str] = set()
    if span.invisible:
        if span.background == "image":
            reasons.add("invisible rendering mode over an image")
        else:
            reasons.add("invisible rendering mode")
    if span.layer:
        reasons.add(f"in a hidden layer ('{span.layer}')")
    if span.opacity < MIN_OPACITY:
        reasons.add(f"transparent (opacity {span.opacity:.2f})")
    height = (span.bbox[3] - span.bbox[1]) if span.bbox else span.size
    size = min(span.size, height)
    if size < MIN_SIZE_PT:
        reasons.add(f"font size {size:.2f} pt")
    elif size < SMALL_SIZE_PT:
        reasons.add(f"very small font ({size:.1f} pt)")
    if not span.on_page:
        reasons.add("outside the visible page area")
    elif span.clipped:
        reasons.add("outside the clipping area")
    if span.covered_by:
        reasons.add("covered by an image" if span.covered_by == "image" else "covered by a filled shape")
    if not span.invisible:
        reasons |= _colour_reasons(span)
    return reasons


def _colour_reasons(span: TextSpan) -> set[str]:
    if span.rendered_color is not None:
        if contrast(span.color, span.rendered_color) >= MAX_CONTRAST:
            return set()
        if span.background == "image":
            return {"text colour matches the image underneath"}
    elif span.background == "image" or span.background_color is None:
        return set()
    elif contrast(span.color, span.background_color) >= MAX_CONTRAST:
        return set()
    return {"white text on a white background"} if luminance(span.color) > 0.9 else {"text colour matches the background"}


def _is_soft(reasons: set[str]) -> bool:
    return all(r.startswith(SOFT_PREFIXES) for r in reasons)


def hidden_runs(doc: Document) -> list[Run]:
    runs: list[Run] = []
    current: Run | None = None
    painted = sorted((s for s in doc.spans if s.hidden_by is None), key=lambda s: (s.page or 0, s.seqno))
    for span in painted:
        reasons = pdf_reasons(span)
        if not reasons:
            current = None
            continue
        if current and current.page == span.page and span.seqno - current.last_seq <= 3:
            current.text += " " + span.text
            current.reasons |= reasons
            current.last_seq = span.seqno
            b, s = current.bbox, span.bbox
            if b is not None and s is not None:
                current.bbox = (min(b[0], s[0]), min(b[1], s[1]), max(b[2], s[2]), max(b[3], s[3]))
            elif b is None:
                current.bbox = s
        else:
            current = Run(span.text, span.page, span.bbox, None, set(reasons), last_seq=span.seqno)
            runs.append(current)
    for run in runs:
        run.soft = _is_soft(run.reasons)
    for span in doc.spans:
        if span.hidden_by is not None:
            runs.append(
                Run(span.text, span.page, span.bbox, span.source, set(span.hidden_by.split("; ")),
                    soft=span.soft, near_colored_background=span.near_colored_background)
            )
    return runs


def match_instruction(patterns: list[Pattern], text: str, hidden: bool, *, normalized: bool = False) -> Hit | None:
    """First instruction pattern found in `text`, trying disguised forms when `hidden`."""
    plain = text if normalized else normalize(text)
    variants: list[tuple[str, str | None]] = [(plain, None)]
    if hidden:
        folded = fold_confusables(plain)
        if folded != plain:
            variants.append((folded, "look-alike letters"))
        # Also decode MIME-wrapped base64 payloads split across newlines in raw text.
        b64_src = plain if normalized else re.sub(r"\r?\n", "", text)
        for src in ({plain, b64_src} if b64_src != plain else (plain,)):
            variants += [(normalize(d), "base64-encoded") for d in decoded_base64(src)]
    for candidate, disguise in variants:
        for pattern in patterns:
            if pattern.hidden_only and not hidden:
                continue
            m = pattern.regex.search(candidate)
            if m:
                return Hit(pattern.id, pattern.kind, pattern.label, m.group(0), disguise)
    if hidden:
        compact = squash(plain)
        for phrase, kind, label in SQUASHED:
            if phrase in compact:
                return Hit(f"squashed:{phrase}", kind, label, phrase, "spaced or broken-up letters")
    return None


def _location(run: Run) -> Location:
    return Location(page=run.page, bbox=run.bbox, source=run.source)


SEE_PAINTED = (" To see it: search the PDF for its first words (Ctrl+F), or drag-select the area on that page and "
               "paste the selection into a text editor; the text is there even where the page looks blank.")
SEE_LAYER = " To see it, switch the layer on in the PDF viewer's Layers panel."
_NON_PAINTED_PREFIXES = ("hidden annotation", "annotation note", "form field", "hidden form field", "replacement text")


def _how_to_see(run: Run) -> str:
    """How a reviewer can make PDF text that a reader cannot see visible in an ordinary viewer."""
    if run.page is None or run.source:
        return ""
    if any(r.startswith("in a hidden layer") for r in run.reasons):
        return SEE_LAYER
    if any(r.startswith(_NON_PAINTED_PREFIXES) for r in run.reasons):
        return ""
    return SEE_PAINTED


def detect(doc: Document, rules: Rules) -> list[Finding]:
    findings: list[Finding] = []
    unmatched: list[tuple[Run, str]] = []
    hidden_texts: list[str] = []

    for run in hidden_runs(doc):
        text = normalize(run.text)
        if not text:
            continue
        hit = match_instruction(rules.injection, text, hidden=True, normalized=True)
        if hit:
            hidden_texts.append(text.lower())
        how = ", ".join(sorted(run.reasons))
        if hit:
            strength = KIND_STRENGTH.get(hit.kind, Strength.MODERATE)
            note = ""
            if run.near_colored_background:
                strength = strength.weaker()
                note = " A coloured cell or box is nearby, so the text may be visible on it."
            if hit.disguise:
                note += f" The wording is disguised ({hit.disguise})."
            findings.append(
                Finding(
                    detector=NAME,
                    category="prompt_injection",
                    strength=strength,
                    title=KIND_TITLE.get(hit.kind, "Hidden instruction"),
                    evidence=text[:600],
                    location=_location(run),
                    explanation=f"Text hidden from readers ({how}) that {hit.label}.{note}{_how_to_see(run)}",
                    details={"pattern": hit.id, "kind": hit.kind, "hidden_by": sorted(run.reasons),
                             "disguise": hit.disguise},
                )
            )
        elif not run.soft and letters(text) >= MIN_LETTERS_UNMATCHED and not run.near_colored_background:
            hidden_texts.append(text.lower())
            unmatched.append((run, text))

    if unmatched:
        listed = [
            {"text": t[:300], "hidden_by": sorted(r.reasons), **_location(r).to_dict()}
            for r, t in unmatched[:MAX_LISTED]
        ]
        first, first_text = unmatched[0]
        findings.append(
            Finding(
                detector=NAME,
                category="hidden_text",
                strength=Strength.WEAK,
                title=f"Hidden text without instructions ({len(unmatched)} passage{'s' if len(unmatched) != 1 else ''})",
                evidence=first_text[:300],
                location=_location(first),
                explanation="Readable text that a reader cannot see. Often harmless (layout artefacts), "
                "but worth a look: it is read by AI tools and text-mining software." + _how_to_see(first),
                details={"passages": listed, "total": len(unmatched)},
            )
        )

    findings.extend(_tag_characters(doc, rules))
    findings.extend(_comment_instructions(doc, rules))
    findings.extend(_visible_instructions(doc, rules, hidden_texts))
    return findings


def _decode_tags(run: str) -> str:
    out = []
    for ch in run:
        code = ord(ch) - 0xE0000
        if 0x20 <= code < 0x7F:
            out.append(chr(code))
    return "".join(out)


def _tag_characters(doc: Document, rules: Rules) -> list[Finding]:
    findings, seen = [], set()
    items = [
        (b.text, lambda b=b: Location(page=b.page, bbox=b.bbox, source=b.source))
        for b in doc.blocks
    ]
    items += [
        (s.text, lambda s=s: Location(page=s.page, bbox=s.bbox, source=s.source))
        for s in doc.spans
    ]
    items += [
        (c.text, lambda c=c: Location(source=c.source))
        for c in doc.comments
    ]
    for text, make_loc in items:
        if "\U000E0000" > max(text, default=""):
            continue
        for m in _TAG_RUN.finditer(text):
            decoded = _decode_tags(m.group(0))
            if not decoded.strip() or decoded in seen:
                continue
            seen.add(decoded)
            hit = match_instruction(rules.injection, decoded, hidden=True)
            findings.append(
                Finding(
                    detector=NAME,
                    category="prompt_injection" if hit else "hidden_text",
                    strength=Strength.STRONG if hit else Strength.MODERATE,
                    title="Text hidden in invisible Unicode tag characters",
                    evidence=decoded[:600],
                    location=make_loc(),
                    explanation="Unicode tag characters display as nothing but are read by AI systems."
                    + (f" The hidden text {hit.label}." if hit else ""),
                    details={"pattern": hit.id if hit else None, "hidden_by": ["Unicode tag characters"]},
                )
            )
    return findings


def _comment_instructions(doc: Document, rules: Rules) -> list[Finding]:
    """Instructions in LaTeX comments and excluded blocks: not in the compiled paper,
    but read by tools that process the source (arXiv source downloads, AI assistants)."""
    findings = []
    for comment in doc.comments:
        hit = match_instruction(rules.injection, comment.text, hidden=True)
        if hit and hit.kind != "llm-canary":
            findings.append(
                Finding(
                    detector=NAME,
                    category="prompt_injection",
                    strength=Strength.MODERATE,
                    title="Instruction to AI systems in the LaTeX source, outside the compiled text",
                    evidence=normalize(comment.text)[:600],
                    location=Location(source=comment.source),
                    explanation=f"A comment or excluded block (not in the PDF) that {hit.label}. "
                    "Tools that read the source, such as AI assistants given the arXiv source, will see it.",
                    details={"pattern": hit.id, "kind": hit.kind, "hidden_by": ["LaTeX comment or excluded block"]},
                )
            )
    return findings


def _visible_instructions(doc: Document, rules: Rules, hidden_texts: list[str]) -> list[Finding]:
    findings = []
    for block in doc.blocks:
        if block.section == "references":
            continue
        text = normalize(block.text)
        hit = match_instruction(rules.injection, text, hidden=False)
        if not hit:
            continue
        matched = hit.matched.lower()
        if any(matched in h for h in hidden_texts):
            continue  # already reported as hidden text
        m_start = text.lower().find(matched)
        strength = Strength.MODERATE
        note = ""
        if doc.llm_topic:
            strength, note = Strength.WEAK, " Weighted down: the paper is about language models and may quote such text."
        findings.append(
            Finding(
                detector=NAME,
                category="visible_instruction",
                strength=strength,
                title="Instruction addressed to AI systems or reviewers in visible text",
                evidence=snippet(text, max(m_start, 0), max(m_start, 0) + len(matched)),
                location=Location(page=block.page, bbox=block.bbox, section=block.section, source=block.source),
                explanation=f"Visible text that {hit.label}.{note}",
                details={"pattern": hit.id, "kind": hit.kind},
            )
        )
    return findings
