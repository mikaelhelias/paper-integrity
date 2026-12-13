# SPDX-License-Identifier: AGPL-3.0-or-later
"""Opt-in lookups of ethics approval and trial registration numbers.

Europe PMC's full-text search counts the papers that give an approval number and share the town
of the paper's institution (or, failing that, a word of its name); ClinicalTrials.gov says what a
registration is for. Only the number and that word are sent. A request without an answer raises
`LookupUnavailable`, so that it is never taken for "not used elsewhere".
"""
from __future__ import annotations

import re
import unicodedata
import urllib.parse
from typing import Any

from ..approvals import ApprovalRecord, PaperApprovals, scope
from ..textutil import normalize

EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
CLINICAL_TRIALS = "https://clinicaltrials.gov/api/v2/studies/"
PAGE = 100  # papers whose titles and abstracts are read
_CONTEXT = '(ethics OR ethical OR "review board" OR IRB)'
_NOTICE = re.compile(r"retraction|expression of concern|erratum|correction|comment|editorial", re.I)
_RESOURCE = re.compile(r"UK\s?Biobank|\bNHANES\b|National Health and Nutrition Examination", re.I)
_TAG = re.compile(r"<[^>]+>")
_SUBJECT_WORD = re.compile(r"[a-z][a-z0-9]{3,}")
_NO_SUBJECT = frozenset("""
study studies trial trials patient patients clinical effect effects evaluation evaluate efficacy safety treatment treated treatments therapy
therapies randomized randomised controlled placebo double blind open label phase single multi center centre multicenter multicentre group
groups compared comparison versus using used with without from after before during between among outcome outcomes disease diseases disorder
disorders syndrome health healthy human adult adults women children subjects participants volunteers prospective retrospective observational
cohort pilot acute chronic early late advanced severe moderate risk factors factor associated association analysis assessment assess role
response level levels high long term short quality life care standard intervention interventions combination combined dose doses drug drugs
based new novel improve improvement determine investigate investigation results methods background objective conclusion conclusions data
number total years months weeks days this that these those were was have been will which their than into both other more most also
significantly significant increased decreased higher lower reduced type cells cell model expression protein gene genes
""".split())


class LookupUnavailable(RuntimeError):
    """The service gave no usable answer."""


def _ask(client: Any, url: str, params: dict[str, Any] | None = None, missing_ok: bool = False) -> dict[str, Any] | None:
    response = client.get(url, params)
    if response.status == 404 and missing_ok:
        return None
    data = response.json() if response.status == 200 else None
    if not isinstance(data, dict):
        raise LookupUnavailable(f"{urllib.parse.urlsplit(url).hostname} answered {response.status or 'nothing'}")
    return data


def _search(client: Any, query: str) -> tuple[int, list[dict[str, Any]]]:
    data = _ask(client, EUROPE_PMC, {"query": query, "format": "json", "resultType": "core", "pageSize": PAGE})
    if data is None or "hitCount" not in data:
        raise LookupUnavailable("Europe PMC gave an answer without a count")
    return int(data["hitCount"]), list((data.get("resultList") or {}).get("result") or [])


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFKD", normalize(_TAG.sub(" ", text)))
    return "".join(c for c in text if not unicodedata.combining(c))


def _is_notice(paper: dict[str, Any]) -> bool:
    types = " ".join((paper.get("pubTypeList") or {}).get("pubType") or [])
    return bool(_NOTICE.search(types)) or bool(re.match(r"\s*(?:retraction|correction|expression of concern|editorial note)", paper.get("title") or "", re.I))


def look_up_approval(client: Any, record: ApprovalRecord, paper: PaperApprovals) -> dict[str, Any]:
    """How many papers in Europe PMC give this approval number and share an institution with the
    paper, and what they are about."""
    out: dict[str, Any] = {"papers": 0, "place": "", "scope": {}, "examples": []}
    if not paper.places:
        return out
    number = normalize(record.raw).replace('"', "")
    for place in paper.places[:2]:  # no paper at all, not even this one: the word was not the place's name
        query = f'"{number}" AND AFF:"{place}" AND {_CONTEXT}'
        count, papers = _search(client, query)
        if count:
            break
    kept = [p for p in papers if not _is_notice(p)]
    count = max(0, count - (len(papers) - len(kept)))
    texts = [(_plain(p.get("title") or ""), _plain(p.get("abstractText") or "")) for p in kept]
    out.update(
        papers=count, read=len(texts), place=place, scope=scope(texts),
        resource=sum(bool(_RESOURCE.search(f"{t} {a}")) for t, a in texts) > 0.5 * len(texts) if texts else False,
        url="https://europepmc.org/search?" + urllib.parse.urlencode({"query": query}),
        examples=[{"title": t[:200], "year": p.get("pubYear"), "doi": p.get("doi"), "pmcid": p.get("pmcid")}
                  for p, (t, _a) in list(zip(kept, texts))[:12]],
    )
    return out


def _subject(text: str) -> set[str]:
    """Stems of the words that say what a text is about."""
    return {w[:5] for w in _SUBJECT_WORD.findall(_plain(text).lower().replace("-", "")) if w not in _NO_SUBJECT}


def look_up_trial(client: Any, record: ApprovalRecord, paper: PaperApprovals) -> dict[str, Any]:
    """What ClinicalTrials.gov has under a registration number. `registry` is "missing", "same",
    "different" (no subject word of the record in the paper's title and abstract) or "unclear"."""
    data = _ask(client, CLINICAL_TRIALS + urllib.parse.quote(record.key), missing_ok=True)
    if data is None:
        return {"registry": "missing"}
    protocol = data.get("protocolSection") or {}
    ident = protocol.get("identificationModule") or {}
    conditions = protocol.get("conditionsModule") or {}
    arms = protocol.get("armsInterventionsModule") or {}
    summary = (protocol.get("descriptionModule") or {}).get("briefSummary") or ""
    title = ident.get("officialTitle") or ident.get("briefTitle") or ""
    words = [title, ident.get("briefTitle") or "", ident.get("acronym") or "", summary, *(conditions.get("conditions") or []),
             *(conditions.get("keywords") or []), *(str(i.get("name") or "") for i in arms.get("interventions") or [])]
    theirs, ours = _subject(" ".join(words)), _subject(f"{paper.title} {paper.abstract}")
    if theirs & ours:
        registry = "same"
    else:
        registry = "different" if len(theirs) >= 4 and len(ours) >= 10 else "unclear"
    return {"registry": registry, "title": title, "conditions": conditions.get("conditions") or [],
            "enrolment": ((protocol.get("designModule") or {}).get("enrollmentInfo") or {}).get("count")}


def look_up(client: Any, record: ApprovalRecord, paper: PaperApprovals) -> dict[str, Any]:
    return (look_up_trial if record.kind == "trial" else look_up_approval)(client, record, paper)
