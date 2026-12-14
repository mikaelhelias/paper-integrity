# SPDX-License-Identifier: AGPL-3.0-or-later
"""Load rule data (phrase lists and patterns) shipped in `integrity/rules/`."""
from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from pathlib import Path

from .model import Strength

_TOKEN = re.compile(r"[a-z0-9]+")
_BREAK = re.compile(r"[.,;:!?()\[\]{}]")
_QUOTES = "\"“”"
_QUERY = re.compile("\\b(?:AND|NOT|OR)\\b|~\\d|[" + _QUOTES + "]")  # a search query, not one phrase


_BRITISH = [
    (re.compile(r"is(e|ed|es|ing|ation|ations)$"), r"iz\1"),
    (re.compile(r"our(s?)$"), r"or\1"),
    (re.compile(r"(?<=[^aeiou])re$"), "er"),
]
_KEEP = {"our", "ours", "four", "your", "yours", "hour", "hours", "pour", "tour", "tours", "sour", "flour",
         "rise", "wise", "precise", "concise", "otherwise", "likewise", "noise", "poise", "raise", "praise",
         "arise", "advise", "devise", "revise", "revised", "revising", "comprise", "comprises", "comprised",
         "comprising", "surprise", "surprises", "surprised", "surprising", "exercise", "exercises", "exercised",
         "exercising", "promise", "promises", "promised", "promising", "premise", "premises",
         "expertise", "compromise", "compromises", "compromised", "compromising", "enterprise", "franchise",
         "merchandise", "televise", "supervise", "supervised", "supervising",
         "are", "were", "here", "there", "where", "more", "core", "pre", "genre", "acre", "ogre", "timbre"}


@lru_cache(maxsize=8192)
def canonical(token: str) -> str:
    """British to American spelling for matching ('neighbour' -> 'neighbor', 'organisation' -> 'organization')."""
    if token in _KEEP or len(token) < 5:
        return token
    for pattern, repl in _BRITISH:
        new = pattern.sub(repl, token)
        if new != token:
            return new
    return token


def tokenize(text: str) -> list[tuple[str, int, int]]:
    """Lower-case word tokens (American spelling) with their positions in `text`."""
    return [(canonical(m.group(0)), m.start(), m.end()) for m in _TOKEN.finditer(text.lower())]


def token_breaks(text: str, toks: list[tuple[str, int, int]]) -> list[bool]:
    """For each pair of neighbouring words: is there sentence or clause punctuation between them?"""
    return [bool(_BREAK.search(text, toks[k][2], toks[k + 1][1])) for k in range(len(toks) - 1)]


@dataclass(frozen=True)
class Phrase:
    tokens: tuple[str, ...]
    phrase: str
    expected: str
    breaks: tuple[bool, ...] = ()


@dataclass
class PhraseList:
    phrases: list[Phrase] = field(default_factory=list)
    index: dict[str, list[Phrase]] = field(default_factory=dict)

    def add(self, phrase: str, expected: str) -> None:
        lower = phrase.lower()
        toks_pos = [(canonical(m.group(0)), m.start(), m.end()) for m in _TOKEN.finditer(lower)]
        toks = tuple(t for t, _, _ in toks_pos)
        if not toks or any(p.tokens == toks for p in self.index.get(toks[0], [])):
            return
        entry = Phrase(toks, phrase, expected, tuple(token_breaks(lower, toks_pos)))
        self.phrases.append(entry)
        self.index.setdefault(toks[0], []).append(entry)

    def remove(self, phrase: str) -> bool:
        """Remove a phrase (matched by canonical tokens) from the phrase list."""
        toks = tuple(t for t, _, _ in tokenize(phrase.strip().lower()))
        if not toks:
            return False
        bucket = self.index.get(toks[0])
        if not bucket:
            return False
        kept = [p for p in bucket if p.tokens != toks]
        if len(kept) == len(bucket):
            return False
        if kept:
            self.index[toks[0]] = kept
        else:
            self.index.pop(toks[0], None)
        self.phrases = [p for p in self.phrases if p.tokens != toks]
        return True

    def load_tsv(self, text: str) -> None:
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            self.add(parts[0], parts[1] if len(parts) > 1 else "")

    def load_csv(self, text: str) -> int:
        """A CSV list with a header row, as the Problematic Paper Screener and its datasets publish
        them: the phrase from the column named like FINGERPRINT_NO_ABBR, FINGERPRINT or PHRASE, the
        established term from the one named like EXPECTED. Search queries that need more than one
        phrase (AND, NOT, OR, proximity) cannot be matched as a phrase and are left out; returns
        how many were left out."""
        rows = list(csv.reader(io.StringIO(text)))
        if not rows:
            return 0
        header = [h.strip().lower() for h in rows[0]]

        def column(*names: str) -> int | None:
            for name in names:
                for i, h in enumerate(header):
                    if h == name:
                        return i
                for i, h in enumerate(header):
                    if name in h and not (name == "phrase" and "paraphrase" in h):
                        return i
            return None

        phrase_col, expected_col = column("no_abbr", "fingerprint", "phrase"), column("expected")
        if phrase_col is None:
            raise ValueError("phrase list CSV needs a FINGERPRINT or PHRASE column")
        left_out = 0
        for row in rows[1:]:
            if len(row) <= phrase_col:
                continue
            phrase = row[phrase_col].strip().strip(_QUOTES).strip()
            if not phrase:
                continue
            if _QUERY.search(phrase):
                left_out += 1
                continue
            self.add(phrase, row[expected_col].strip() if expected_col is not None and len(row) > expected_col else "")
        return left_out

    def __len__(self) -> int:
        return len(self.phrases)


@dataclass(frozen=True)
class Pattern:
    id: str
    label: str
    regex: re.Pattern
    strength: Strength = Strength.MODERATE
    kind: str = ""
    hidden_only: bool = False


@dataclass(frozen=True)
class CellLine:
    name: str
    claimed: str
    authentic: str
    regex: re.Pattern
    strict_context: bool = False
    needs_word: str = ""  # a word the paper must contain (lower case) for the name to count
    cellosaurus: str = ""  # Cellosaurus accession of the record the entry is taken from


@dataclass
class Rules:
    tortured: PhraseList
    leftover: list[Pattern]
    injection: list[Pattern]
    image_generators: list[Pattern] = field(default_factory=list)
    # word -> (share of abstracts with it before chatbots, share among LLM-processed abstracts)
    ai_vocabulary: dict[str, tuple[float, float]] = field(default_factory=dict)
    cell_lines: list[CellLine] = field(default_factory=list)
    skip_categories: frozenset[str] = field(default_factory=frozenset)


def _read(name: str) -> str:
    return resources.files("integrity").joinpath("rules").joinpath(name).read_text(encoding="utf-8")


def _patterns(name: str) -> list[Pattern]:
    out = []
    for item in json.loads(_read(name)):
        flags = 0 if item.get("case_sensitive") else re.I
        out.append(
            Pattern(
                id=item["id"],
                label=item["label"],
                regex=re.compile(item["pattern"], flags),
                strength=Strength(item.get("strength", "moderate")),
                kind=item.get("kind", ""),
                hidden_only=bool(item.get("hidden_only", False)),
            )
        )
    return out


def load_rules(extra_phrase_files: Sequence[str | Path] | None = None,
               allowlist_files: Sequence[str | Path] | None = None) -> Rules:
    tortured = PhraseList()
    tortured.load_tsv(_read("tortured_phrases.tsv"))
    for path in extra_phrase_files or []:
        text = Path(path).read_text(encoding="utf-8-sig")
        if Path(path).suffix.lower() == ".csv":
            tortured.load_csv(text)
        else:
            tortured.load_tsv(text)
    leftover = _patterns("leftover_patterns.json")
    cell_lines = _cell_lines("misidentified_cell_lines.tsv")
    skip_cats: set[str] = set()
    for path in allowlist_files or []:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            continue
        for phrase in data.get("tortured_phrases") or []:
            if isinstance(phrase, str):
                tortured.remove(phrase)
        drop_patterns = {str(p) for p in (data.get("leftover_patterns") or [])}
        if drop_patterns:
            leftover = [p for p in leftover if p.id not in drop_patterns]
        drop_lines = {str(c).strip().lower() for c in (data.get("cell_lines") or [])}
        if drop_lines:
            cell_lines = [c for c in cell_lines if c.name.lower() not in drop_lines]
        for cat in data.get("skip_categories") or []:
            if isinstance(cat, str) and cat.strip():
                skip_cats.add(cat.strip())
    return Rules(
        tortured=tortured,
        leftover=leftover,
        injection=_patterns("injection_patterns.json"),
        image_generators=_patterns("image_generators.json"),
        ai_vocabulary=_vocabulary(),
        cell_lines=cell_lines,
        skip_categories=frozenset(skip_cats),
    )


def _cell_lines(name: str) -> list[CellLine]:
    out: list[CellLine] = []
    for line in _read(name).splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        cname, claimed, authentic = parts[0].strip(), parts[1].strip(), parts[2].strip()
        case_sensitive = len(parts) > 3 and parts[3].strip() == "1"
        strict_ctx = len(parts) > 4 and parts[4].strip() == "1"
        needs_word = parts[5].strip().lower() if len(parts) > 5 else ""
        accession = parts[6].strip() if len(parts) > 6 else ""
        # Allow optional hyphen/space variation (e.g. BEL-7402 / BEL7402 / BEL 7402) for multi-part names
        escaped = re.escape(cname).replace(r"\-", r"[\-\s]?").replace(r"\ ", r"[\-\s]+")
        pat = rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])"
        flags = 0 if case_sensitive else re.I
        out.append(CellLine(cname, claimed, authentic, re.compile(pat, flags), strict_ctx, needs_word, accession))
    return out


def _vocabulary() -> dict[str, tuple[float, float]]:
    from .vocabulary import vocabulary_path

    out = {}
    path = vocabulary_path()
    if not path.is_file():
        return {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            word, before, llm = line.split("\t")
            p, q = float(before), float(llm)
            if 0.0 < p < 1.0 and 0.0 < q < 1.0:
                out[word] = (p, q)
    return out
