# SPDX-License-Identifier: AGPL-3.0-or-later
"""Match each reference to a bibliographic record, classify it, and build findings.

Statuses
    found         a record matches the reference (title, plus first author or year)
    mismatch      the reference's identifier (DOI, arXiv ID, PMID) belongs to an unrelated
                  work, and the cited work cannot be found under its own metadata either
    not_found     no record matches; for a reference with an identifier, the identifier
                  does not exist
    unverifiable  not found, but of a kind that indexes often miss (books, software, web
                  pages, reports, theses, very old works)
    error         a service could not be reached; nothing is concluded
"""
from __future__ import annotations

import difflib
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from ..model import Finding, Location, Strength
from .extract import Reference, tokens
from .sources import (
    Candidate,
    LookupFailed,
    arxiv_ids,
    arxiv_search,
    arxiv_title_batch,
    arxiv_words_batch,
    crossref_doi,
    crossref_dois,
    crossref_search,
    doi_exists,
    openalex_doi,
    openalex_retracted,
    openalex_search,
    pubmed_ids,
)

NAME = "references"
MAX_LISTED = 40


@dataclass
class Score:
    contain: float  # share of the record's title words found in the reference
    similarity: float  # similarity of the reference's title to the record's title
    author: bool
    year: bool
    title_words: int
    numbers: bool = False  # the record's volume and first page both appear in the reference

    @property
    def match(self) -> bool:
        return (
            self.similarity >= 0.85
            or (self.contain >= 0.9 and self.title_words >= 4 and (self.author or self.year))
            or (self.contain >= 0.99 and self.title_words >= 2 and self.author and self.year)
            # references without a title (astronomy, physics): "Surname J., 2019, ApJ, 870, 1"
            or (self.author and self.year and self.numbers)
        )

    titled: bool = False  # the reference gives a title of its own to compare with

    @property
    def unrelated(self) -> bool:
        # Same first author: the same work under a later title (preprints are often renamed).
        # Matching volume and page only vouch for a reference without a title; a titled reference
        # whose title and first author both differ cites another work, whatever its numbers.
        return self.contain < 0.5 and self.similarity < 0.5 and not self.author and (self.titled or not self.numbers)


@dataclass
class ReferenceResult:
    ref: Reference
    status: str
    candidate: Candidate | None = None
    note: str = ""
    retracted: bool = False
    expression_of_concern: bool = False
    identifier_problem: str | None = None  # the work exists but its printed identifier is wrong
    score: Score | None = None

    def to_dict(self) -> dict:
        out = {"status": self.status, **self.ref.to_dict()}
        if self.candidate:
            out["record"] = self.candidate.to_dict()
        if self.note:
            out["note"] = self.note
        if self.retracted:
            out["retracted"] = True
        if self.identifier_problem:
            out["identifier_problem"] = self.identifier_problem
        if self.score:
            out["scores"] = {"title_words_found": round(self.score.contain, 2),
                             "title_similarity": round(self.score.similarity, 2),
                             "first_author": self.score.author, "year": self.score.year}
        return out


_COMMON_SHORT_WORDS = {"in", "an", "on", "to", "of", "at", "by", "as", "is", "be", "or", "no", "so", "do", "if",
                       "it", "we", "he", "me", "my", "up", "us", "de", "la", "le", "el", "al", "da", "di"}


def _prep_ref(ref: Reference) -> tuple[set[str], str, bool, set[str]]:
    rt = set(tokens(ref.raw, stop=False))
    title_toks = tokens(ref.title) if ref.title else []
    title_str = " ".join(title_toks)
    titled = len(title_toks) >= 3
    nums = set(re.findall(r"[A-Za-z]?\d+", _IDENTIFIERS.sub(" ", ref.raw)))
    return rt, title_str, titled, nums


def _score_prepped(ref: Reference, cand: Candidate, prepped: tuple[set[str], str, bool, set[str]]) -> Score:
    rt, title_str, titled, numbers_in_ref = prepped
    ct = tokens(cand.title)
    contain = sum(t in rt for t in ct) / len(ct) if ct else 0.0
    similarity = 0.0
    if title_str and ct:
        similarity = difflib.SequenceMatcher(None, title_str, " ".join(ct)).ratio()
    author_toks = [t for t in tokens(cand.first_author, stop=False) if len(t) >= 3 or (len(t) == 2 and t not in _COMMON_SHORT_WORDS)] if cand.first_author else []
    author = bool(author_toks) and any(t in rt for t in author_toks)
    year = cand.year is not None and any(abs(cand.year - y) <= 1 for y in ref.years)
    numbers = bool(cand.volume and cand.first_page) and str(cand.volume) in numbers_in_ref and cand.first_page in numbers_in_ref
    return Score(contain, similarity, author, year, len(ct), numbers, titled)


def score(ref: Reference, cand: Candidate) -> Score:
    return _score_prepped(ref, cand, _prep_ref(ref))


# DOIs and web addresses: their digits are not the printed volume and pages.
_IDENTIFIERS = re.compile(r"(?:doi:\s*|https?://\S*)?\b10\.\d{4,9}/\S+|https?://\S+", re.I)
_PREPRINT = re.compile(r"arxiv|preprint|\bcorr\b|biorxiv|medrxiv|\bssrn\b|research square|proceedings|\bproc\b|"
                       r"conference|\bconf\b|workshop|symposium|neurips|\bnips\b|\bicml\b|\biclr\b|\bcvpr\b|\biccv\b|"
                       r"\beccv\b|\baaai\b|\bijcai\b|\bemnlp\b|\bnaacl\b|\bacl\b|\bkdd\b|openreview", re.I)
_VOLUME_PAGE = re.compile(r"\b\d{1,4}\s*(?:\(\s*[\w-]+\s*\))?\s*[,.:;]\s*[A-Za-z]?\d{1,6}\b")
_YEAR = re.compile(r"\b(?:1[89]|20)\d\d[a-z]?\b")


def published_elsewhere(ref: Reference) -> bool:
    """A reference to a journal article (a journal DOI, or volume and page numbers) that does not
    look like a preprint or a conference paper: arXiv is not where it would be found."""
    if _PREPRINT.search(ref.raw):
        return False
    if ref.doi and not ref.doi.lower().startswith("10.48550/"):
        return True
    return bool(_VOLUME_PAGE.search(_YEAR.sub(" ", _IDENTIFIERS.sub(" ", ref.raw))))


# Records for a whole venue or series, not a citable work: their title is the journal name.
_CONTAINER_KINDS = {"journal", "journal-issue", "journal-volume", "proceedings", "proceedings-series",
                    "book-series", "book-set", "report-series", "component", "editorship"}


def best_match(ref: Reference, candidates: list[Candidate]) -> tuple[Candidate, Score] | None:
    if not candidates:
        return None
    prepped = _prep_ref(ref)
    scored = [(c, _score_prepped(ref, c, prepped)) for c in candidates if (c.kind or "").lower() not in _CONTAINER_KINDS]
    good = [(c, s) for c, s in scored if s.match]
    if not good:
        return None
    return max(good, key=lambda cs: (cs[1].similarity, cs[1].contain, cs[1].author, cs[1].year))


@dataclass
class _Run:
    """Lookups shared by the references of one paper: batched results fetched up front."""
    client: Any
    index: Any
    arxiv: dict = field(default_factory=dict)  # arXiv ID -> record or None
    pubmed: dict = field(default_factory=dict)  # PMID -> record or None
    dois: dict = field(default_factory=dict)  # lower-case DOI -> Crossref record or None
    titles: dict = field(default_factory=dict)  # reference index -> arXiv records from exact-title search
    words: dict = field(default_factory=dict)  # reference index -> arXiv records from the batched word search
    defer_words: bool = False  # first pass: set aside references that need the arXiv word search
    failed: set = field(default_factory=set)


class _NeedsWordSearch(Exception):
    """Raised in the first pass for a reference that only the arXiv word search can still settle."""


def _blocked_hosts(client) -> set[str]:
    if client is None:
        return set()
    fn = getattr(client, "blocked_hosts", None)
    if callable(fn):
        return set(fn())
    return set(getattr(client, "blocked", {}) or {})


def _search(run: _Run, ref: Reference) -> tuple[Candidate, Score] | None:
    """Look for the work by its metadata: the local index, the batched arXiv title results, then
    Crossref, OpenAlex and arXiv searches online.

    Returns None only when every source that should have been asked answered. A temporary
    failure raises LookupFailed (the result is 'error', not 'not found'); a service that refused
    for the whole run (client.blocked) is skipped and noted on the result instead.
    """
    client, index = run.client, run.index
    if index is not None:
        hit = best_match(ref, index.search_title(ref.title) if ref.title else [])
        if not hit and (not ref.title or ref.years):
            hit = best_match(ref, index.search_numbers(ref.raw))
        if hit or client is None:
            return hit
    if client is None:
        raise LookupFailed("no reference index and no online lookups")
    if run.titles.get(ref.index):
        hit = best_match(ref, run.titles[ref.index])
        if hit:
            return hit
    blocked = _blocked_hosts(client)
    failed: list[str] = []
    asked = 0
    searches = [("api.crossref.org", lambda: crossref_search(client, ref.raw))]
    if ref.title and len(tokens(ref.title)) >= 3:
        openalex = ("api.openalex.org", lambda: openalex_search(client, ref.title))
        # With an API key OpenAlex allows many requests per second, Crossref one at a time:
        # ask OpenAlex first then.
        if getattr(client, "openalex_key", None):
            searches.insert(0, openalex)
        else:
            searches.append(openalex)
        # The local index already holds arXiv up to its snapshot; ask arXiv only for newer work,
        # and only for what may be a preprint: a journal article is Crossref's and OpenAlex's to find.
        if (index is None or (ref.years and max(ref.years) >= index.snapshot_year)) and not published_elsewhere(ref):
            searches.append(("export.arxiv.org", lambda: _word_search(run, ref)))
    for host, search in searches:
        try:
            hit = best_match(ref, search())
            asked += 1
            if hit:
                return hit
        except LookupFailed as exc:
            if host not in blocked and host not in _blocked_hosts(client):
                failed.append(str(exc))
    if failed or not asked:
        raise LookupFailed("; ".join(failed) or "no bibliographic service could be reached")
    return None


def _word_search(run: _Run, ref: Reference) -> list[Candidate]:
    if ref.index in run.words:
        return run.words[ref.index]
    if run.defer_words:
        raise _NeedsWordSearch()
    return arxiv_search(run.client, ref.title or "")


def _by_record(run: _Run, ref: Reference, cand: Candidate | None, ident: str) -> ReferenceResult:
    """Classify a reference whose identifier resolved (cand) or did not (None)."""
    client, index = run.client, run.index
    if cand is not None:
        s = score(ref, cand)
        if s.match or not s.unrelated:
            return ReferenceResult(ref, "found", cand, score=s,
                                   note="" if s.match else "partial match; check the details")
        hit = _search(run, ref)
        if hit:
            return ReferenceResult(ref, "found", hit[0], score=hit[1],
                                   identifier_problem=f"the printed {ident} belongs to a different work: \"{cand.title}\"")
        if not ref.title:
            return ReferenceResult(ref, "unverifiable", cand, score=s,
                                   note=f"the reference gives a {ident} but no title or authors to compare with its record")
        return ReferenceResult(ref, "mismatch", cand, score=s,
                               note=f"the printed {ident} belongs to a different work, and the cited work was not found")
    hit = _search(run, ref)
    if client is None:
        # Offline: the identifier is only known to be missing from the index, not to be wrong.
        if hit:
            return ReferenceResult(ref, "found", hit[0], score=hit[1])
        return ReferenceResult(ref, "not_found", note=f"neither the printed {ident} nor the work is in the {index.label}")
    if hit:
        return ReferenceResult(ref, "found", hit[0], score=hit[1], identifier_problem=f"the printed {ident} does not exist")
    return ReferenceResult(ref, "not_found", note=f"the printed {ident} does not exist and the work was not found")


def _ids_lookup(local, online, client, ids: list[str]) -> dict[str, Candidate | None]:
    """Records for identifiers: from the index where it has them, the rest online in batches."""
    out: dict[str, Candidate | None] = {}
    missing = []
    for i in ids:
        cand = local(i) if local else None
        if cand is not None:
            out[i] = cand
        else:
            missing.append(i)
    if missing and client is not None:
        out.update(online(client, missing))
    elif missing:
        out.update({i: None for i in missing})
    return out


WORKERS = 4  # references looked up at the same time; the client keeps each service within its limits


def _prefetch(run: _Run, refs: list[Reference]) -> None:
    """Batched lookups before the references are classified one by one: arXiv IDs, PMIDs and
    DOIs several per request, and exact-title arXiv searches for references without identifiers
    (eight per request, far cheaper per reference than one Crossref search each). The batches go
    to different services, so they run at the same time."""
    client, index = run.client, run.index

    def arxiv():
        try:
            run.arxiv = _ids_lookup(index.by_arxiv if index else None, arxiv_ids, client,
                                    sorted({_arxiv_key(r.arxiv) for r in refs if r.arxiv and not r.doi}))
        except LookupFailed:
            run.failed.add("arxiv")

    def pubmed():
        try:
            run.pubmed = _ids_lookup(index.by_pmid if index else None, pubmed_ids, client,
                                     sorted({r.pmid for r in refs if r.pmid and not r.doi}))
        except LookupFailed:
            run.failed.add("pubmed")

    def dois():
        wanted = [r.doi for r in refs if r.doi and (index is None or index.by_doi(r.doi) is None)]
        if wanted and client is not None:
            try:
                run.dois = crossref_dois(client, wanted)
            except LookupFailed:
                run.dois = {}  # looked up one by one instead

    def titles():
        if client is None:
            return
        wanted = {}
        for r in refs:
            if r.doi or r.arxiv or r.pmid or not r.title or len(tokens(r.title)) < 3 or r.looks_unverifiable:
                continue
            if published_elsewhere(r):
                continue  # a journal article: Crossref and OpenAlex settle it
            if index is not None and (not r.years or max(r.years) < index.snapshot_year):
                continue  # the local index answers these; online search only if it does not
            wanted[r.index] = r.title
        try:
            run.titles = arxiv_title_batch(client, wanted)
        except LookupFailed:
            run.titles = {}  # each reference searches on its own instead

    jobs = [arxiv, pubmed, dois, titles]
    if client is None:
        for job in jobs:
            job()
        return
    with ThreadPoolExecutor(len(jobs)) as pool:
        list(pool.map(lambda job: job(), jobs))


def screen_references(refs: list[Reference], client, progress: Callable[[int, int], None] | None = None,
                      index=None) -> list[ReferenceResult]:
    """Classify every reference. `index` is a local ReferenceIndex (looked up first), `client`
    an HTTP client for online lookups (None = offline, index only)."""
    if client is None and index is None:
        raise ValueError("reference screening needs a local index or online lookups")
    run = _Run(client, index, defer_words=client is not None)
    _prefetch(run, refs)

    done = 0
    lock = threading.Lock()

    def one(ref: Reference) -> ReferenceResult | None:
        nonlocal done
        try:
            result = _screen_one(run, ref)
        except _NeedsWordSearch:
            return None  # classified in the second pass
        except LookupFailed as exc:
            result = ReferenceResult(ref, "error", note=str(exc))
        if progress:
            with lock:
                done += 1
                progress(done, len(refs))
        return result

    raw_results: list[ReferenceResult | None]
    if client is None:
        raw_results = [one(r) for r in refs]
    else:
        with ThreadPoolExecutor(WORKERS) as pool:
            raw_results = list(pool.map(one, refs))
        # Second pass: one batched arXiv word search for every reference still open, then those
        # references are classified again (their other lookups come from the cache).
        pending = [r for r, res in zip(refs, raw_results) if res is None]
        if pending:
            try:
                run.words = arxiv_words_batch(client, {r.index: r.title for r in pending if r.title})
            except LookupFailed:
                run.words = {}
            run.defer_words = False
            with ThreadPoolExecutor(WORKERS) as pool:
                second = dict(zip((r.index for r in pending), pool.map(one, pending)))
            raw_results = [res if res is not None else second[r.index] for r, res in zip(refs, raw_results)]

    results: list[ReferenceResult] = [r for r in raw_results if r is not None]
    retracted: dict[str, bool] = {}
    unknown = []
    for r in results:
        if r.status != "found" or r.candidate is None or not r.candidate.doi:
            continue
        doi = r.candidate.doi.lower()
        if r.candidate.retracted is not None:
            retracted[doi] = bool(r.candidate.retracted)
        elif index is not None and (local := index.by_doi(doi)) is not None:
            retracted[doi] = bool(local.retracted)
        else:
            unknown.append(doi)
    if unknown and client is not None:
        try:
            retracted.update(openalex_retracted(client, sorted(set(unknown))))
        except LookupFailed:
            pass
    for r in results:
        if r.status != "found" or not r.candidate:
            continue
        if r.candidate.doi and retracted.get(r.candidate.doi.lower()):
            r.retracted = True
        elif r.candidate.retracted:
            r.retracted = True
        elif r.candidate.expression_of_concern or (r.candidate.title or "").strip().lower().startswith("expression of concern"):
            r.expression_of_concern = True
    blocked = sorted(_blocked_hosts(client))
    if blocked:
        for r in results:
            if r.status == "not_found":
                r.note += f" (not consulted: {', '.join(blocked)}, rate-limited)"
    return results


def _arxiv_key(arxiv_id: str) -> str:
    return re.sub(r"v\d+$", "", arxiv_id.strip().lower())


def _screen_one(run: _Run, ref: Reference) -> ReferenceResult:
    client, index = run.client, run.index
    if ref.doi:
        cand = index.by_doi(ref.doi) if index is not None else None
        if cand is None and client is not None:
            key = ref.doi.lower()
            cr_failed = False
            if key in run.dois:
                cand = run.dois[key]
            else:
                try:
                    cand = crossref_doi(client, ref.doi)
                except LookupFailed:
                    cr_failed = True
                    cand = None
            if cand is None:
                try:
                    cand = openalex_doi(client, ref.doi)
                except LookupFailed:
                    cand = None  # doi.org below still settles whether the DOI exists
            if cand is None:
                exists = doi_exists(client, ref.doi)
                if exists is None:
                    raise LookupFailed("doi.org unreachable" if not cr_failed else "Crossref and doi.org unreachable")
                if exists:
                    return ReferenceResult(ref, "found", note="DOI is registered; no metadata available to compare")
        return _by_record(run, ref, cand, "DOI")
    if ref.arxiv:
        if "arxiv" in run.failed:
            raise LookupFailed("arXiv API unreachable")
        return _by_record(run, ref, run.arxiv.get(_arxiv_key(ref.arxiv)), "arXiv identifier")
    if ref.pmid:
        if "pubmed" in run.failed:
            raise LookupFailed("PubMed unreachable")
        return _by_record(run, ref, run.pubmed.get(ref.pmid), "PMID")
    hit = _search(run, ref)
    if hit:
        return ReferenceResult(ref, "found", hit[0], score=hit[1])
    if ref.looks_unverifiable:
        return ReferenceResult(ref, "unverifiable", note="kind of work that indexes often miss")
    if not ref.title:
        return ReferenceResult(ref, "unverifiable", note="no title to search for, and no record matched author, year, volume and page")
    where = index.label if client is None else "Crossref, OpenAlex or arXiv" + (f" or the {index.label}" if index else "")
    return ReferenceResult(ref, "not_found", note=f"no matching record in {where}")


# Findings ----------------------------------------------------------------------------

def _first_location(results: list[ReferenceResult]) -> Location:
    return results[0].ref.location if results else Location(section="references")


def _not_found_strength(n: int, verifiable: int) -> Strength:
    share = n / verifiable if verifiable else 0.0
    if n >= 4 and share >= 0.2:
        return Strength.STRONG
    if n >= 2 and share >= 0.1:
        return Strength.MODERATE
    return Strength.WEAK


def reference_findings(results: list[ReferenceResult]) -> tuple[list[Finding], dict, list[str]]:
    """Findings, a summary for the report, and warnings."""
    counts = Counter(r.status for r in results)
    verifiable = counts["found"] + counts["mismatch"] + counts["not_found"]
    findings: list[Finding] = []
    warnings: list[str] = []

    not_found = [r for r in results if r.status == "not_found"]
    if not_found:
        findings.append(Finding(
            detector=NAME,
            category="reference_not_found",
            strength=_not_found_strength(len(not_found), verifiable),
            title=f"{len(not_found)} of {verifiable} checkable references not found; they need a further check",
            evidence=" | ".join(r.ref.raw[:160] for r in not_found[:3]),
            location=_first_location(not_found),
            explanation="No matching record in Crossref, OpenAlex, arXiv or PubMed. Not found does not mean invented: "
            "books, reports, theses and regional journals are often missing from these indexes. Each one needs "
            "a further check.",
            details={"references": [r.to_dict() for r in not_found[:MAX_LISTED]], "total": len(not_found)},
        ))

    mismatched = [r for r in results if r.status == "mismatch"]
    if mismatched:
        findings.append(Finding(
            detector=NAME,
            category="reference_mismatch",
            strength=Strength.STRONG if len(mismatched) >= 2 else Strength.MODERATE,
            title=f"{len(mismatched)} reference{'s' if len(mismatched) != 1 else ''} with an identifier that belongs to a different work",
            evidence=" | ".join(f"{r.ref.raw[:120]} -> {r.candidate.title[:80] if r.candidate else ''}" for r in mismatched[:3]),
            location=_first_location(mismatched),
            explanation="The DOI, arXiv ID or PMID printed in the reference leads to an unrelated work, and the cited "
            "work cannot be found under its own title. Invented references often borrow a real identifier.",
            details={"references": [r.to_dict() for r in mismatched[:MAX_LISTED]], "total": len(mismatched)},
        ))

    wrong_ids = [r for r in results if r.identifier_problem]
    if wrong_ids:
        findings.append(Finding(
            detector=NAME,
            category="reference_identifier_error",
            strength=Strength.WEAK,
            title=f"{len(wrong_ids)} reference{'s' if len(wrong_ids) != 1 else ''} with a wrong or non-existent identifier (the work itself exists)",
            evidence=" | ".join(f"{r.ref.raw[:120]} ({r.identifier_problem})" for r in wrong_ids[:3]),
            location=_first_location(wrong_ids),
            explanation="Usually a typing or copying error; many of them in one paper suggest references copied "
            "without being checked.",
            details={"references": [r.to_dict() for r in wrong_ids[:MAX_LISTED]], "total": len(wrong_ids)},
        ))

    retracted = [r for r in results if r.retracted]
    if retracted:
        findings.append(Finding(
            detector=NAME,
            category="reference_retracted",
            strength=Strength.WEAK,
            title=f"Cites {len(retracted)} retracted work{'s' if len(retracted) != 1 else ''}",
            evidence=" | ".join(r.candidate.title[:120] for r in retracted[:3] if r.candidate),
            location=_first_location(retracted),
            explanation="Citing a retracted work is not misconduct in itself (it may be discussed as retracted), "
            "but results that rely on it need checking.",
            details={"references": [r.to_dict() for r in retracted[:MAX_LISTED]], "total": len(retracted)},
        ))

    eoc = [r for r in results if r.expression_of_concern and not r.retracted]
    if eoc:
        findings.append(Finding(
            detector=NAME,
            category="reference_expression_of_concern",
            strength=Strength.WEAK,
            title=f"Cites {len(eoc)} work{'s' if len(eoc) != 1 else ''} with an Expression of Concern",
            evidence=" | ".join(r.candidate.title[:120] for r in eoc[:3] if r.candidate),
            location=_first_location(eoc),
            explanation="An Expression of Concern alerts readers to serious doubts about a cited work's reliability.",
            details={"references": [r.to_dict() for r in eoc[:MAX_LISTED]], "total": len(eoc)},
        ))

    # Citation concentration anomaly (extreme share of resolved references to one first author)
    found_refs = [r for r in results if r.status == "found" and r.candidate and r.candidate.first_author]
    if len(found_refs) >= 12:
        author_counts: Counter[str] = Counter()
        display_name: dict[str, str] = {}
        for r in found_refs:
            raw_a = ((r.candidate.first_author if r.candidate else "") or "").strip()
            surname = re.sub(r"[^a-z]", "", raw_a.split()[-1].lower()) if raw_a else ""
            if len(surname) >= 3:
                author_counts[surname] += 1
                display_name.setdefault(surname, raw_a)
        if author_counts:
            top_key, top_n = author_counts.most_common(1)[0]
            share = top_n / len(found_refs)
            if top_n >= 6 and share >= 0.40:
                matched_top = [
                    r for r in found_refs
                    if r.candidate and re.sub(r"[^a-z]", "", (r.candidate.first_author or "").split()[-1].lower()) == top_key
                ]
                findings.append(Finding(
                    detector=NAME,
                    category="reference_citation_concentration",
                    strength=Strength.WEAK,
                    title=f"High citation concentration: {top_n} of {len(found_refs)} resolved references ({share * 100:.0f}%) share first author '{display_name[top_key]}'",
                    evidence=" | ".join(r.candidate.title[:100] for r in matched_top[:3] if r.candidate),
                    location=_first_location(matched_top),
                    explanation="An unusually large share of cited works share the same first author. This can occur "
                    "in narrow follow-up studies or review articles, or indicate coercive citation / citation stacking.",
                    details={"author": display_name[top_key], "count": top_n,
                             "resolved_total": len(found_refs), "share": round(share, 3)},
                ))

    errors = counts["error"]
    if errors:
        warnings.append(f"reference lookups failed for {errors} of {len(results)} references; re-run to retry them")
    summary = {
        "checked": True,
        "total": len(results),
        **{status: counts[status] for status in ("found", "not_found", "mismatch", "unverifiable", "error")},
        "identifier_errors": len(wrong_ids),
        "retracted": len(retracted),
        "expression_of_concern": len(eoc),
    }
    return findings, summary, warnings
