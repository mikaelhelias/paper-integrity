# SPDX-License-Identifier: AGPL-3.0-or-later
"""AI-use disclosure: does the paper state whether and how AI tools were used?

Always returns one INFO finding. Its `details["status"]` is one of
`writing` (AI used for writing or editing), `figures` (AI used to make or edit
figures), `research` (AI used as a research tool only), `none_declared` (authors
state no AI was used) or `absent`. `details["figures"]` says what the paper states
about its figures whatever the status: `used`, `none_declared` or None.
"""
from __future__ import annotations

import re

from ..model import Document, Finding, Location, Strength
from ..ruleset import Rules
from ..textutil import normalize

NAME = "ai_disclosure"

_TOOLS = re.compile(
    r"\b(?:chat\s?gpt|gpt-?(?:3|3\.5|4|4o|4\.1|5)\w*|openai|claude(?: \d| ai| sonnet| opus| haiku)|"
    r"gemini(?: \d| pro| ultra| flash| ai)|google (?:bard|gemini)|midjourney|dall[-· ]?e(?: ?[23])?|"
    r"stable diffusion|adobe firefly|nano banana|gpt[- ]image(?:[- ]\d)?|copilot|deepseek|llama ?\d|grammarly|quillbot|"
    r"deepl(?: write)?|large language models?|llms?|generative "
    r"(?:ai|artificial intelligence)(?: tools?)?|ai[- ]assisted|ai(?:-based)? (?:tools?|technolog(?:y|ies)|"
    r"writing assistants?|language tools?)|artificial intelligence (?:tools?|technolog(?:y|ies)))\b",
    re.I,
)
_USE = re.compile(
    r"\b(?:used|use|using|utili[sz]ed|employed|assist(?:ed|ance)?|help(?:ed)?|support(?:ed)?|"
    r"with the aid of)\b",
    re.I,
)
_WRITING = re.compile(
    r"\b(?:writ(?:e|ing|ten)|wrote|edit(?:ed|ing)?|polish(?:ed|ing)?|proofread(?:ing)?|language|"
    r"grammar|readability|clarity|draft(?:ed|ing)?|manuscript|translat(?:e|ed|ion)|paraphras(?:e|ed|ing)|"
    r"rephras(?:e|ed|ing)|spelling)\b",
    re.I,
)
_NONE = re.compile(
    r"\b(?:no|not|neither|never|did not|didn't|without|were not|was not)\b[^.]{0,60}\b(?:generative|ai|llms?|chat\s?gpt|"
    r"large language|artificial intelligence)\b|\b(?:generative ai|ai|artificial intelligence)[^.]{0,40}\b"
    r"(?:was|were) not used\b",
    re.I,
)
_HEADING = re.compile(
    r"\b(?:declaration|statement|disclosure)s? (?:of|on|regarding|about) (?:the )?(?:use of )?(?:generative )?"
    r"(?:ai|artificial intelligence)|\buse of (?:generative )?(?:ai|artificial intelligence)\b",
    re.I,
)
# an AI tool and a figure joined by a verb of making or editing, in any order; analysing images with
# AI is research, not figure making
_FIGURE = (r"(?:graphical abstracts?|(?:(?:scientific|schematic|experimental|data|all|both|this|these|the) )?"
           r"(?:figures?|images?|illustrations?|schematics?|diagrams?|drawings?|artwork|visuals?)"
           r"(?! (?:analys|segment|classif|recogni|acqui|process|quantif|data|dataset|legend|caption|description)))")
_MAKE = (r"(?:generat|creat|produc|draw|drew|design|prepar|enhanc|refin|modif|edit|alter|manipulat|improv|"
         r"polish|render|redraw|beautif|layout|colou?r)\w*")
_FIGURE_USE = re.compile(
    rf"\b{_FIGURE}\b[^.;]{{0,60}}\b{_MAKE}\b|\b{_MAKE}\b[^.;]{{0,110}}\b{_FIGURE}\b", re.I)
_FIGURE_CITED = re.compile(r"\([^()]*\bfig(?:ure|s|\.)?[^()]*\)", re.I)
_ALT_TEXT = re.compile(r"\balt(?:ernative)? text\b", re.I)
_NEGATION = re.compile(r"\b(?:no|not|neither|nor|never|without|none)\b(?! only)", re.I)
_PROSE = re.compile(r"\b(?:writing|language|grammar|readability|manuscript|translat\w+|proofread\w*|paraphras\w+|text)\b", re.I)
_ANY_AI = re.compile(r"\b(?:ai|artificial intelligence)\b", re.I)
_AUTHOR = re.compile(r"\b(?:we|the authors?|our)\b", re.I)
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
# the answer "none" to a declaration heading: "Use of AI tools: None declared.", "... Nothing to disclose."
_NOTHING = re.compile(
    r"(?:^|[:.\s])\s*(?:none(?: declared| to (?:declare|disclose|report))?|nothing to (?:declare|disclose|report)|"
    r"not applicable)\.?\s*$",
    re.I,
)
_LABEL = re.compile(r"^\s*(?:(?:declaration|statement|disclosure)s?\b|(?:the )?use of\b)", re.I)


def _label(text: str) -> bool:
    """A declaration heading about AI tools ("Declaration of generative AI in the writing process")."""
    return bool(_LABEL.match(text)) and bool(_TOOLS.search(text)) and len(text) < 220


def figure_statement(sentence: str) -> str | None:
    """What a sentence says about AI and the paper's figures: `used`, `none_declared` or None."""
    if _ALT_TEXT.search(sentence):
        return None
    text = _FIGURE_CITED.sub(" ", sentence)
    made = _FIGURE_USE.search(text)
    if not made:
        return None
    if _NEGATION.search(text[: made.end()]):
        return "none_declared" if _TOOLS.search(text) or _ANY_AI.search(text) else None
    return "used" if _TOOLS.search(text) and _USE.search(text) else None


def detect(doc: Document, rules: Rules) -> list[Finding]:
    statements: list[tuple[str, str, Location]] = []
    counts = {"writing": 0, "none_declared": 0, "research": 0}
    figures: dict[str, list[tuple[str, Location]]] = {"used": [], "none_declared": []}
    pending = False  # a declaration heading was read; its answer follows
    for block in doc.blocks:
        if block.section == "references":
            continue
        text = normalize(block.text)
        heading = bool(_HEADING.search(text[:120]))
        # JATS keeps section headings apart from their paragraphs, in the block's source
        # the paragraph under a declaration heading is the declaration, whether or not it names a known tool
        under = pending or _label((block.source or "").split(" › ")[-1])
        pending = False
        for sentence in _SENTENCE.split(text):
            loc = Location(page=block.page, bbox=block.bbox, section=block.section, source=block.source)
            about = figure_statement(sentence)
            if about and len(figures[about]) < 10:
                figures[about].append((sentence, loc))
            if _NOTHING.search(sentence) and (under or _label(sentence)):
                if counts["none_declared"] < 10:
                    statements.append(("none_declared", sentence, loc))
                    counts["none_declared"] += 1
                continue
            stripped = sentence.rstrip()
            if _label(sentence) and ":" not in stripped[:-1] and not stripped.endswith(("!", "?")):
                if stripped.endswith(":") or (len(stripped) < 120 and not stripped.endswith(".")):
                    pending = True  # a heading on its own is not a statement of use
                    continue
            if not _TOOLS.search(sentence):
                if under and _NONE.search(sentence):
                    if counts["none_declared"] < 10:
                        statements.append(("none_declared", sentence, loc))
                        counts["none_declared"] += 1
                elif under and _USE.search(sentence):
                    kind = "writing" if _WRITING.search(sentence) else "research"
                    if counts[kind] < 10:
                        statements.append((kind, sentence, loc))
                        counts[kind] += 1
                continue
            if _NONE.search(sentence) and (heading or under or _WRITING.search(sentence) or _AUTHOR.search(sentence)):
                if counts["none_declared"] < 10:
                    statements.append(("none_declared", sentence, loc))
                    counts["none_declared"] += 1
            elif _USE.search(sentence) and _WRITING.search(sentence) and (
                heading or under or not doc.llm_topic or _AUTHOR.search(sentence)
            ):
                if counts["writing"] < 10:
                    statements.append(("writing", sentence, loc))
                    counts["writing"] += 1
            elif heading and _USE.search(sentence):
                if counts["research"] < 10:
                    statements.append(("research", sentence, loc))
                    counts["research"] += 1
            elif _USE.search(sentence) and _AUTHOR.search(sentence):
                if counts["research"] < 10:
                    statements.append(("research", sentence, loc))
                    counts["research"] += 1

    statements += [("figures", sentence, loc) for sentence, loc in figures["used"]]
    stated = "used" if figures["used"] else "none_declared" if figures["none_declared"] else None
    statements += [("none_declared", sentence, loc) for sentence, loc in figures["none_declared"]
                   if not any(s == sentence for _, s, _ in statements)]
    # a sentence that is only about the figures does not say that the text was written with AI
    made = {s for s, _ in figures["used"]}
    statements = [(k, s, loc) for k, s, loc in statements if k != "writing" or s not in made or _PROSE.search(s)]
    order = ["writing", "figures", "none_declared", "research"]
    status = next((s for s in order if any(k == s for k, _, _ in statements)), "absent")
    chosen = [(k, s, loc) for k, s, loc in statements if k == status][:3]
    if status == "writing" and stated:  # what is said about the figures is shown next to the writing
        chosen += [(stated, s, loc) for s, loc in figures[stated] if s not in {c[1] for c in chosen}][:2]
    titles = {
        "writing": "AI-use disclosure: AI tools used for writing or editing",
        "figures": "AI-use disclosure: AI tools used for figures",
        "research": "AI tools mentioned as part of the research (no writing disclosure found)",
        "none_declared": "Authors declare no use of AI tools",
        "absent": "No AI-use disclosure found",
    }
    title = titles[status]
    if status == "writing" and stated:
        title += ", and for figures" if stated == "used" else "; none used for figures, as the authors state"
    return [
        Finding(
            detector=NAME,
            category="ai_disclosure",
            strength=Strength.INFO,
            title=title,
            evidence=" | ".join(s[:400] for _, s, _ in chosen),
            location=chosen[0][2] if chosen else Location(),
            explanation="Whether the paper states its use of AI tools. Used to weigh other findings; "
            "absence is common in papers written before 2023.",
            details={"status": status, "figures": stated, "statements": [s[:600] for _, s, _ in chosen]},
        )
    ]
