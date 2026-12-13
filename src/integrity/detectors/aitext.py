# SPDX-License-Identifier: AGPL-3.0-or-later
"""AI-written text, from vocabulary: style words that became much more frequent in research
writing after LLM chatbots appeared ("delves", "underscores", "showcasing", "intricate").

The word list and its frequencies come from an optional local analysis of PubMed abstracts
(see integrity.vocabulary). The text is scored in passages about as long as an abstract, the
unit the frequencies were measured on: each word of the list that a passage contains adds the
log of how much more often LLM-processed abstracts contain it than abstracts from before
chatbots; each word it lacks subtracts a little. A passage that scores high reads like
LLM-edited text. This is a weak signal: authors may use AI for language editing and say so,
and some writers favour these words; it is never shown as more than a reason to look."""
from __future__ import annotations

import math
import re

from ..model import Document, Finding, Location, Strength
from ..ruleset import Rules
from ..textutil import normalize

NAME = "ai_text"
WORD = re.compile(r"\b[a-z][a-z]+\b")  # as the counts were made: lower-case words of two letters or more
PASSAGE_WORDS = 250  # about the length of an abstract
MIN_PASSAGE_WORDS = 120
# Calibrated on 169 papers from before chatbots (PMC 2020-21, arXiv 2019-20): none flagged; and
# on 155 papers from 2026 (PMC, arXiv): 36 flagged.
PASSAGE_SCORE = 12.0  # a passage this far above the pre-chatbot expectation counts as high
MIN_HIGH_PASSAGES = 2  # high passages needed for a finding ...
MIN_HIGH_SHARE = 0.1  # ... and their share of the paper's passages, unless the abstract is high
ABSTRACT_SCORE = 15.0
# One passage this high is enough on its own: above every passage measured in papers from before
# chatbots (highest 26.1 in 217 papers), and reached by a paper with a leftover chatbot reply.
SINGLE_PASSAGE_SCORE = 35.0
MAX_LISTED = 8

# CS/engineering technical vocabulary that has a higher pre-LLM baseline than PubMed biomedical abstracts.
_CS_ENG_DOMAIN = re.compile(
    r"\b(?:machine\s+learning|deep\s+learning|neural\s+networks?|transformers?|reinforcement\s+learning|"
    r"natural\s+language\s+processing|computer\s+vision|benchmarks?|datasets?|algorithms?|"
    r"software\s+engineering|distributed\s+systems?|compilers?|microarchitectures?|cybersecurity|"
    r"cryptograph\w+|source\s+code|latency|throughput|open[\-\s]?source)\b",
    re.I,
)
_CS_COMMON_TERMS = frozenset({
    "framework", "frameworks", "comprehensive", "robust", "robustness", "leverage", "leveraging",
    "leveraged", "streamline", "streamlining", "enhance", "enhancing", "enhanced", "facilitate",
    "facilitating", "utilize", "utilizing", "utilized", "scalable", "scalability", "seamlessly",
    "tailored", "versatile", "effectively", "efficiently", "paradigm", "paradigms", "harness",
    "harnessing", "workflow", "workflows", "pipeline", "pipelines",
})
_CS_DAMPING = 0.5


def _is_cs_engineering(doc: Document) -> bool:
    if doc.llm_topic:
        return True
    probe = " ".join(filter(None, [doc.title, doc.abstract]))
    if not doc.abstract:
        probe += " " + " ".join(b.text for b in doc.blocks[:4] if b.section != "references")
    return len(_CS_ENG_DOMAIN.findall(normalize(probe))) >= 2


_WEIGHT_CACHE: dict[int, tuple[dict[str, float], float]] = {}


def _weights(vocab: dict[str, tuple[float, float]]) -> tuple[dict[str, float], float]:
    """Per word: what its presence adds (log q/p minus the log-ratio of its absence), and the
    score of a passage with none of the words."""
    key = id(vocab)
    cached = _WEIGHT_CACHE.get(key)
    if cached is not None and len(cached[0]) == len(vocab):
        return cached
    gain, base = {}, 0.0
    for word, (p, q) in vocab.items():
        absent = math.log((1 - q) / (1 - p))
        base += absent
        gain[word] = math.log(q / p) - absent
    result = (gain, base)
    if len(_WEIGHT_CACHE) > 8:
        _WEIGHT_CACHE.clear()
    _WEIGHT_CACHE[key] = result
    return result


def score_words(words: list[str], gain: dict[str, float], base: float) -> tuple[float, list[str]]:
    found = sorted({w for w in words if w in gain}, key=lambda w: -gain[w])
    return base + sum(gain[w] for w in found), found


def passages(doc: Document) -> list[tuple[list[str], Location, str]]:
    """The body text in passages of about PASSAGE_WORDS words, each with where it starts and
    its text; the reference list is left out."""
    out = []
    words: list[str] = []
    text: list[str] = []
    start: Location | None = None
    for block in doc.blocks:
        if block.section == "references":
            continue
        norm = normalize(block.text)
        bwords = WORD.findall(norm.lower())
        if not bwords:
            continue
        loc = Location(page=block.page, bbox=block.bbox, section=block.section, source=block.source)
        # Split oversized blocks (e.g. unsplit plaintext) so they don't inflate passage length.
        if len(bwords) >= PASSAGE_WORDS * 2:
            if words and start is not None and len(words) >= MIN_PASSAGE_WORDS:
                out.append((words, start, " ".join(text)))
                words, text, start = [], [], None
            raw_tokens = norm.split()
            for i in range(0, len(bwords), PASSAGE_WORDS):
                chunk = bwords[i : i + PASSAGE_WORDS]
                if len(chunk) >= MIN_PASSAGE_WORDS:
                    out.append((chunk, loc, " ".join(raw_tokens[i : i + PASSAGE_WORDS])))
            continue
        if start is None:
            start = loc
        words.extend(bwords)
        text.append(norm)
        if len(words) >= PASSAGE_WORDS:
            out.append((words, start, " ".join(text)))
            words, text, start = [], [], None
    if len(words) >= MIN_PASSAGE_WORDS and start is not None:
        out.append((words, start, " ".join(text)))
    return out


def detect(doc: Document, rules: Rules) -> list[Finding]:
    if not rules.ai_vocabulary:
        return []
    gain, base = _weights(rules.ai_vocabulary)
    cs_adjusted = _is_cs_engineering(doc)
    if cs_adjusted:
        gain = {w: (v * _CS_DAMPING if w in _CS_COMMON_TERMS else v) for w, v in gain.items()}
    scored = []
    for words, loc, text in passages(doc):
        score, found = score_words(words, gain, base)
        scored.append((score, found, loc, text))
    abstract = None
    if doc.abstract:
        abs_words = WORD.findall(normalize(doc.abstract).lower())
        if len(abs_words) >= 60:
            abstract = score_words(abs_words, gain, base)
    high = [s for s in scored if s[0] >= PASSAGE_SCORE]
    abstract_high = abstract is not None and abstract[0] >= ABSTRACT_SCORE
    passages_high = (len(high) >= MIN_HIGH_PASSAGES and len(high) >= MIN_HIGH_SHARE * len(scored)) \
        or any(s[0] >= SINGLE_PASSAGE_SCORE for s in high)
    if not passages_high and not abstract_high:
        return []
    if not passages_high:
        high = []
    high.sort(key=lambda s: -s[0])
    words_seen: dict[str, int] = {}
    for _, found, _, _ in high:
        for w in found:
            words_seen[w] = words_seen.get(w, 0) + 1
    if abstract_high and abstract is not None:
        for w in abstract[1]:
            words_seen[w] = words_seen.get(w, 0) + 1
    top_words = sorted(words_seen, key=lambda w: (-gain[w], w))[:12]
    share = len(high) / max(1, len(scored))
    details = {
        "passages": [{"score": round(s, 1), "words": found[:10], "text": text[:2500], **loc.to_dict()}
                     for s, found, loc, text in high[:MAX_LISTED]],
        "total": len(high),
        "passages_scored": len(scored),
        "share_high": round(share, 3),
        "abstract_score": round(abstract[0], 1) if abstract else None,
        "abstract_words": abstract[1][:10] if abstract else [],
        "threshold": PASSAGE_SCORE,
        "single_passage_threshold": SINGLE_PASSAGE_SCORE,
        "discipline_adjusted": cs_adjusted,
    }
    where = high[0][2] if high else Location(section="abstract")
    parts = []
    if abstract_high and abstract is not None:
        parts.append(f"the abstract (score {abstract[0]:.0f}: {', '.join(abstract[1][:6])})")
    if high:
        parts.append(f"{len(high)} of {len(scored)} passages")
    return [Finding(
        detector=NAME, category="ai_text", strength=Strength.WEAK,
        title=f"Wording typical of LLM-edited text in {' and '.join(parts)}",
        evidence="Words: " + ", ".join(top_words),
        location=where,
        explanation=("These style words became far more frequent in research papers after LLM chatbots appeared "
                     "(\"delves\", \"underscores\", \"showcasing\", \"intricate\"); passages that use many of them "
                     "read like LLM-edited text. Using AI for language editing is often allowed when it is declared; "
                     "check the paper's AI-use statement. Some authors favour these words without any AI, so this "
                     "is a reason to look, not evidence on its own."),
        details=details,
    )]
