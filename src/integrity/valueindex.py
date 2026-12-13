# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measured values that two papers on different subjects both report.

Separate experiments do not give the same read count, library yield or genome size to the last
digit. `extract` reads, from one paper's text, the exact numbers given as results (with a unit or
next to words such as reads, yield, coverage, concentration); `ValueIndex` keeps them for a review
collection; `finding` words what one paper shares with the others.

Shared values have ordinary causes too: the same sample or sequencing run reported twice, a
corrected or extended version of a paper, or a reference value (the genome size of a well-known
strain) quoted by both. A value given by many papers is taken to be such a reference and ignored.
"""
from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from typing import Any, Iterable

from .model import Document, Finding, Location, Strength
from .textutil import normalize

NAME = "cross_paper_values"
MAX_VALUES = 400  # values kept per paper
MAX_WORKS = 4  # a value given by more works than this is a reference value, not a result
MIN_SHARED = 2  # values two works must share, unless one is long (LONG_DIGITS)
LONG_DIGITS = 6  # significant digits from which one shared value is enough
STRONG_SHARED = 4  # shared values from which the finding is graded moderate
MAX_PEERS = 20  # papers listed per finding

# a number with at least four significant digits: 1,613,495 / 1 613 495 / 5051018 / 12.77 / 2.76E+08
_NUMBER = re.compile(
    r"(?<![\w.,/-])(?:\d{1,3}(?:[,   ]\d{3})+(?:\.\d+)?|\d+\.\d{2,}(?:\s?[eE][-+]?\d{1,2})?|\d{5,})(?![\w,]|\.\d)")
# words of a sentence reporting a measured result
_RESULT = re.compile(
    r"\breads?\b|passed[\s-]filter|\bcontigs?\b|\bscaffolds?\b|sequences?\s+generated|\blibrar(?:y|ies)\b|\byields?\b|"
    r"index\s+representation|\bcoverage\b|\bclusters?\b|\bbeads\b|\bconcentrations?\b|\bmeasured\b|\bquantified\b|"
    r"\bwas\s+(?:determined|calculated|estimated)\b|\bwere\s+(?:obtained|determined|detected|counted)\b|"
    r"\bgenome\s+(?:size|length|is|was|of|consists)|\bgenes?\b|\bORFs?\b|\bG\s?\+\s?C\b|\bcopies\b|\bmolecules\b", re.I)
# a unit straight after the number
_UNIT = re.compile(
    r"^\s?(?:%|bp\b|[kKMG]b\b|[kKMG]bp\b|[pnµμm]g\b|[pnµμm]?[lL]\b|[pnµμm]?mol|[pnµμm]M\b|nmol|copies|molecules|reads|"
    r"cells|colonies|CFU|beads|wells|clusters|×|-fold|\s?fold\b)")
# what makes a number something other than a result
_NOT_RESULT = re.compile(r"\b(?:accession|GenBank|EMBL|DDBJ|RefSeq|BioProject|ATCC|DSM|CCUG|NCTC|NBRC|JCM|KCTC|CIP|LMG|NRRL|"
                         r"CECT|CGMCC|IFO|NCBI|WAL|strains?|primers?|probes?|oligonucleotides?|patent|grant|telephone|tel\b|"
                         r"fax|doi|ISBN|ISSN|catalog(?:ue)?|cat\.?\s*no|lot|guide|part|kit|version)\b", re.I)
_PRIMER = re.compile(r"\b(?:primers?|probes?|oligonucleotides?)\b", re.I)  # primer names containing decimal numbers
_WORD = re.compile(r"[^\W\d_]{3,}")
_ANY_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
# a sequence identity, which papers quote from databases
_IDENTITY_AFTER = re.compile(r"^\s?%?[^.;]{0,40}\b(?:identity|identical|similarity)\b", re.I)
# the whole sequencing run, shared by every strain sequenced in it
_WHOLE_RUN = re.compile(r"cluster\s+density|total\s+information|\bper\s+run\b|run\s+(?:yielded|generated|produced)", re.I)
_SENTENCE = re.compile(r"(?<=[a-z0-9)\]%])[.;]\s+(?=[A-Z(])")
_BINOMIAL = re.compile(r"\b([A-Z][a-z]{2,})\s+([a-z]{4,})\b")
_NOT_EPITHET = frozenset("strain strains genome genomes sequence sequences description species gen nov sp isolated from human "
                         "gut stool sample samples bacterium bacteria new draft complete high quality".split())


@dataclass(frozen=True)
class ValueRecord:
    """One value as one paper gives it."""

    key: str  # the digits, for comparing papers
    raw: str
    sentence: str
    page: int | None = None
    source: str | None = None


@dataclass(frozen=True)
class PaperValues:
    records: tuple[ValueRecord, ...]
    title: str


def subjects(title: str) -> set[str]:
    """The species epithets a title names ("subtilis" in "… Bacillus subtilis sp. nov."): a value
    given in a sentence naming the other paper's species is a quotation of its result."""
    return {m.group(2).lower() for m in _BINOMIAL.finditer(normalize(title or "")) if m.group(2).lower() not in _NOT_EPITHET}


def quotes(sentence: str, epithets: set[str]) -> bool:
    words = set(re.findall(r"[a-z]{4,}", sentence.lower()))
    return bool(words & epithets)


def value_key(raw: str) -> str | None:
    """One spelling for "1,613,495", "1 613 495" and "1613495", or None when the number is not
    distinctive: fewer than four significant digits, a year, or a round number."""
    text = raw.replace(",", "").replace(" ", "").replace(" ", "").replace(" ", "")
    exponent = ""
    if m := re.search(r"[eE]([-+]?\d+)$", text):
        text, exponent = text[:m.start()], f"e{int(m.group(1))}"
    whole, _, frac = text.partition(".")
    if frac and not frac.strip("0"):  # 100.00 is the round number 100
        frac = ""
    if not exponent and not frac and re.fullmatch(r"(?:19|20)\d\d", whole):
        return None
    digits = (whole + frac).lstrip("0")
    significant = digits.rstrip("0") if not frac else digits
    if len(significant) < 4:
        return None
    return (whole.lstrip("0") or "0") + (f".{frac}" if frac else "") + exponent


def significant_digits(key: str) -> int:
    mantissa = key.split("e")[0]
    digits = mantissa.replace(".", "").lstrip("0")
    return len(digits if "." in mantissa else digits.rstrip("0"))


def _sentences(text: str) -> Iterable[str]:
    start = 0
    for m in _SENTENCE.finditer(text):
        yield text[start:m.start() + 1]
        start = m.end()
    yield text[start:]


def extract(doc: Document) -> PaperValues | None:
    """The distinctive values a paper reports as results, or None when it reports none."""
    found: dict[str, ValueRecord] = {}
    for block in doc.blocks:
        if block.section == "references" or len(found) >= MAX_VALUES:
            continue
        for sentence in _sentences(normalize(block.text)):
            if len(sentence) > 1500 or not _RESULT.search(sentence) or _WHOLE_RUN.search(sentence):
                continue
            words, figures = len(_WORD.findall(sentence)), len(_ANY_NUMBER.findall(sentence))
            if words < 6 or figures >= max(3, words):  # a table row, not a sentence
                continue
            numbers = list(_NUMBER.finditer(sentence))
            for m in numbers:
                key = value_key(m.group(0))
                if key is None or key in found:
                    continue
                near = sentence[max(0, m.start() - 30):m.start()]
                if (_NOT_RESULT.search(near) or _IDENTITY_AFTER.match(sentence[m.end():])
                        or _PRIMER.search(sentence[max(0, m.start() - 90):m.start()])):
                    continue
                lo = max(0, m.start() - 160)
                quoted = ("…" if lo else "") + sentence[lo:m.end() + 120].strip()
                found[key] = ValueRecord(key, m.group(0), quoted, block.page, block.source)
    if not found:
        return None
    return PaperValues(tuple(found.values())[:MAX_VALUES], normalize(doc.title or ""))


SCHEMA = """
CREATE TABLE IF NOT EXISTS value_papers (
    sha256 TEXT PRIMARY KEY,
    work TEXT NOT NULL,
    title TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS value_numbers (
    sha256 TEXT NOT NULL,
    work TEXT NOT NULL,
    key TEXT NOT NULL,
    raw TEXT NOT NULL,
    sentence TEXT NOT NULL,
    page INTEGER,
    source TEXT
);
CREATE INDEX IF NOT EXISTS value_numbers_key ON value_numbers(key);
CREATE INDEX IF NOT EXISTS value_numbers_sha ON value_numbers(sha256);
"""


class ValueIndex:
    """The values reported by the papers of a review collection."""

    def __init__(self, db: sqlite3.Connection):
        self._db = db
        self._db.executescript(SCHEMA)

    def known(self, sha256: str) -> bool:
        return self._db.execute("SELECT 1 FROM value_papers WHERE sha256 = ?", (sha256,)).fetchone() is not None

    def matches_of(self, sha256: str) -> list[dict[str, Any]]:
        """Other works sharing enough values with this paper, most values first: for each, the
        values with both sentences."""
        mine = self._db.execute("SELECT work, title FROM value_papers WHERE sha256 = ?", (sha256,)).fetchone()
        if mine is None:
            return []
        my_subjects = subjects(mine["title"])
        their_subjects: dict[str, set[str]] = {}
        rows = self._db.execute(
            "SELECT m.key, m.raw, m.sentence, m.page, m.source, o.sha256 AS other, o.work AS other_work, "
            "o.raw AS other_raw, o.sentence AS other_sentence, o.page AS other_page, o.source AS other_source "
            "FROM value_numbers m JOIN value_numbers o ON o.key = m.key AND o.work != m.work "
            "WHERE m.sha256 = ? AND m.key IN (SELECT key FROM value_numbers WHERE key IN "
            "(SELECT key FROM value_numbers WHERE sha256 = ?) GROUP BY key HAVING count(DISTINCT work) <= ?) "
            "ORDER BY o.work, o.sha256, m.rowid", (sha256, sha256, MAX_WORKS)).fetchall()
        by_work: dict[str, dict[str, Any]] = {}
        for r in rows:
            entry = by_work.setdefault(r["other_work"], {"other": r["other"], "values": {}})
            if r["other"] != entry["other"] or r["key"] in entry["values"]:
                continue  # one file per work (its PDF and its XML are one work)
            if r["other"] not in their_subjects:
                row = self._db.execute("SELECT title FROM value_papers WHERE sha256 = ?", (r["other"],)).fetchone()
                their_subjects[r["other"]] = subjects(row["title"] if row else "")
            theirs = their_subjects[r["other"]]
            if quotes(r["sentence"], theirs - my_subjects) or quotes(r["other_sentence"], my_subjects - theirs):
                continue  # one paper quotes the other's result for its species
            entry["values"][r["key"]] = {
                "value": r["raw"], "other_value": r["other_raw"],
                "here": {"page": r["page"], "source": r["source"], "sentence": r["sentence"]},
                "there": {"page": r["other_page"], "source": r["other_source"], "sentence": r["other_sentence"]}}
        out = []
        for entry in by_work.values():
            values = list(entry["values"].values())
            keys = list(entry["values"])
            if len(values) >= MIN_SHARED or any(significant_digits(k) >= LONG_DIGITS for k in keys):
                out.append({"other": entry["other"], "values": values})
        out.sort(key=lambda m: -len(m["values"]))
        return out[:MAX_PEERS]

    def linked(self, sha256: str) -> set[str]:
        return {m["other"] for m in self.matches_of(sha256)}

    def replace(self, sha256: str, work: str, paper: PaperValues | None) -> set[str]:
        """Store a paper's values; return the other papers whose findings may change."""
        before = self.linked(sha256)
        self._db.execute("DELETE FROM value_numbers WHERE sha256 = ?", (sha256,))
        self._db.execute("DELETE FROM value_papers WHERE sha256 = ?", (sha256,))
        self._db.execute("INSERT INTO value_papers (sha256, work, title) VALUES (?,?,?)",
                         (sha256, work, paper.title if paper else ""))
        if paper is not None:
            self._db.executemany(
                "INSERT INTO value_numbers (sha256, work, key, raw, sentence, page, source) VALUES (?,?,?,?,?,?,?)",
                [(sha256, work, r.key, r.raw, r.sentence, r.page, r.source) for r in paper.records])
        return before | self.linked(sha256)


_EXPLANATION = ("Separate experiments do not give the same read counts, yields or sizes to the last digit. Compare the two "
                "passages: the values may belong to one sample or sequencing run reported in both papers (then both should "
                "say so), to an earlier version of the same study, or to a reference value both quote; otherwise one paper "
                "may carry results that are not its own.")


def finding(matches: list[dict[str, Any]], papers: dict[str, dict[str, Any]]) -> Finding | None:
    """One finding listing the papers this one shares measured values with."""
    if not matches:
        return None
    listed = []
    for m in matches:
        info = papers.get(m["other"]) or {}
        listed.append({**m, "other_id": info.get("id"), "other_title": info.get("title") or m["other"][:12],
                       "shared": len(m["values"])})
    first = listed[0]
    most = first["shared"]
    strength = Strength.MODERATE if most >= STRONG_SHARED else Strength.WEAK
    here = first["values"][0]["here"]
    numbers = ", ".join(v["value"] for v in first["values"][:8])
    evidence = (f"{numbers} — also in \"{first['other_title'][:90]}\". Here: {here['sentence']} "
                f"There: {first['values'][0]['there']['sentence']}")
    papers_n = len(listed)
    return Finding(
        detector=NAME, category="values_reused_across_papers", strength=strength,
        title=(f"{most} measured value{'s' if most != 1 else ''} also reported by another paper"
               + (f" ({papers_n} papers share values)" if papers_n > 1 else "")),
        evidence=evidence,
        location=Location(page=here.get("page"), source=here.get("source")),
        explanation=_EXPLANATION,
        details={"matches": listed, "papers": papers_n, "most_shared": most},
    )
