# SPDX-License-Identifier: AGPL-3.0-or-later
"""Author-corpus follow-up harvester ("snowball" branch) from confirmed flagged papers.

Given a source review or curated SQLite store, this module:
1. Extracts confirmed seed papers and their DOIs.
2. Resolves disambiguated OpenAlex Author IDs (`A...`) and ORCIDs for selected author roles
   (default: `corresponding`, `first`, `last`).
3. Reads each author's OpenAlex profile and keeps the papers that can be linked to the seed paper.
   A profile of a common name often holds the papers of several people, so a paper counts as the
   seed author's only when it shares two co-authors, or one co-author and the institution, with the
   seed paper or with a paper already linked to it.
4. Queues the linked open-access papers, preferring PMC S3 (PDF + JATS XML + optional
   supplements) when a PMCID exists and falling back to validated open-access PDF URLs.
5. Seeds an isolated follow-up Store with the original confirmed papers first so cross-paper
   image/text/provenance detectors automatically link reuse between the confirmed seed paper
   and the author's other papers without contaminating the baseline prevalence database.
"""
from __future__ import annotations

import copy
import json
import os
import re
import urllib.parse
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable, Iterator

from ..check import check_file
from ..dossier import _extract_jats_metadata, _paper_doi
from ..references.metrics import normalize_doi
from ..store import Store, finding_key
from .journal import _VALID_OA, OPENALEX_WORKS, _pdf_url
from .model import Work
from .net import Fetcher, FetchFailed
from .pmc import article as pmc_article

DEFAULT_ROLES: tuple[str, ...] = ("corresponding", "first", "last")
VALID_ROLES = frozenset({"corresponding", "first", "last", "middle"})
BATCH_SIZE = 50
_VALID_AUTHOR = re.compile(r"^A\d+$")
# OpenAlex writes PMC IDs with and without the "PMC" prefix.
_PMCID_RE = re.compile(r"(?:^|/)(?:PMC)?(\d+)/?$", re.I)
PROFILE_PAGE = 100
MAX_PROFILE_PAGES = 20  # 2,000 papers per author profile
# Long author lists (consortia, guidelines) hold many common names, so two matches there mean little.
LONG_AUTHOR_LIST = 40


@dataclass(frozen=True)
class Signature:
    """What one paper says about the person behind an author profile."""
    label: str  # DOI, or OpenAlex work ID
    coauthors: dict[str, str]  # OpenAlex author ID -> name, without the author
    institutions: dict[str, str]  # OpenAlex institution ID -> name, of the author on this paper
    orcid: str | None = None  # ORCID printed on the paper for this author


@dataclass
class SeedAuthor:
    author_id: str  # OpenAlex short ID, e.g. "A5012345678"
    name: str
    orcid: str | None = None
    roles: list[str] = field(default_factory=list)
    seed_dois: list[str] = field(default_factory=list)
    seed_titles: list[str] = field(default_factory=list)
    signatures: list[Signature] = field(default_factory=list)  # one per seed paper
    profile_papers: int = 0  # papers read from the OpenAlex profile
    linked_papers: int = 0  # of these, papers linked to a seed paper
    unlinked_open_access: int = 0  # open-access papers left out because nothing links them
    incomplete: bool = False  # the profile could not be read to the end

    def to_dict(self) -> dict[str, Any]:
        return {
            "author_id": self.author_id,
            "name": self.name,
            "orcid": self.orcid,
            "roles": list(self.roles),
            "seed_dois": list(self.seed_dois),
            "seed_titles": list(self.seed_titles),
            "profile_papers": self.profile_papers,
            "linked_papers": self.linked_papers,
            "unlinked_open_access": self.unlinked_open_access,
            "incomplete": self.incomplete,
        }


def parse_roles(raw: str | None) -> tuple[str, ...]:
    """Parse `--roles` string (`corresponding,first,last` or `all`)."""
    if not raw or not raw.strip():
        return DEFAULT_ROLES
    tokens = [t.strip().lower() for t in raw.split(",") if t.strip()]
    if "all" in tokens:
        return ("corresponding", "first", "last", "middle")
    bad = [t for t in tokens if t not in VALID_ROLES]
    if bad:
        raise ValueError(f"unknown author role(s): {', '.join(bad)} (choose from corresponding, first, last, middle, all)")
    return tuple(dict.fromkeys(tokens))


def extract_seed_papers(
    source_db: str | Path,
    *,
    include: tuple[str, ...] = ("confirmed",),
    paper_ids: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Load confirmed (or specified) seed papers and their DOIs from a source Store."""
    wanted = set(paper_ids) if paper_ids else None
    seeds: list[dict[str, Any]] = []
    with Store(source_db) as store:
        for row in store.papers():
            if wanted is not None and row["id"] not in wanted:
                continue
            paper = store.paper(row["id"])
            if paper is None:
                continue
            findings = paper["report"].get("findings") or []
            has_verdict = any(((f.get("verdict") or {}).get("verdict") or "") in include for f in findings)
            if wanted is None and not has_verdict:
                continue
            rep = paper["report"]
            doi = normalize_doi(_paper_doi(rep))
            if not doi:
                orig_p = Path(paper["path"])
                jats_cand = orig_p if orig_p.suffix.lower() == ".xml" else orig_p.parent / "article.xml"
                if jats_cand.is_file():
                    jm = _extract_jats_metadata(jats_cand)
                    doi = normalize_doi(jm.get("doi"))
            title = (rep.get("paper") or {}).get("title") or (rep.get("work") or {}).get("title") or Path(paper["path"]).name
            seeds.append({
                "paper_id": paper["id"],
                "path": paper["path"],
                "doi": doi or None,
                "title": str(title),
                "report": rep,
            })
    return seeds


def _short_author_id(raw: str | None) -> str:
    if not raw:
        return ""
    s = str(raw).strip().rsplit("/", 1)[-1].upper()
    return s if _VALID_AUTHOR.match(s) else ""


def _authorship_roles(authorship: dict[str, Any]) -> list[str]:
    out: list[str] = []
    if authorship.get("is_corresponding"):
        out.append("corresponding")
    pos = str(authorship.get("author_position") or "").strip().lower()
    if pos in ("first", "last", "middle") and pos not in out:
        out.append(pos)
    return out


def _fetch_json(
    url: str,
    *,
    fetcher: Fetcher | None = None,
    opener: Callable[[str], Any] | None = None,
) -> dict[str, Any] | None:
    if opener is not None:
        data = opener(url)
        return data if isinstance(data, dict) else None
    assert fetcher is not None
    try:
        raw = fetcher.text(url)
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except (FetchFailed, ValueError):
        return None


def resolve_seed_authors(
    seed_papers: list[dict[str, Any]],
    *,
    roles: tuple[str, ...] = DEFAULT_ROLES,
    fetcher: Fetcher | None = None,
    opener: Callable[[str], Any] | None = None,
    openalex_key: str | None = None,
) -> list[SeedAuthor]:
    """Resolve disambiguated OpenAlex authors for the given seed papers and author roles."""
    wanted_roles = set(roles)
    doi_to_title: dict[str, str] = {}
    clean_dois: list[str] = []
    for sp in seed_papers:
        d = normalize_doi(sp.get("doi"))
        if d and d not in doi_to_title:
            doi_to_title[d] = str(sp.get("title") or d)
            clean_dois.append(d)
    if not clean_dois:
        return []

    api_key = openalex_key or os.environ.get("INTEGRITY_OPENALEX_KEY") or None
    authors_by_id: dict[str, SeedAuthor] = {}

    for offset in range(0, len(clean_dois), BATCH_SIZE):
        chunk = clean_dois[offset : offset + BATCH_SIZE]
        filt = "|".join(f"https://doi.org/{d}" for d in chunk)
        params: dict[str, str] = {
            "filter": f"doi:{filt}",
            "per-page": str(len(chunk)),
            "select": "id,doi,title,authorships",
        }
        if api_key:
            params["api_key"] = api_key
        url = f"{OPENALEX_WORKS}?{urllib.parse.urlencode(params)}"
        payload = _fetch_json(url, fetcher=fetcher, opener=opener)
        if not payload:
            continue
        for work in payload.get("results") or []:
            if not isinstance(work, dict):
                continue
            w_doi = normalize_doi(work.get("doi"))
            w_title = doi_to_title.get(w_doi) or str(work.get("title") or w_doi)
            for auth in work.get("authorships") or []:
                if not isinstance(auth, dict):
                    continue
                a_roles = _authorship_roles(auth)
                matched_roles = [r for r in a_roles if r in wanted_roles]
                if not matched_roles:
                    continue
                a_obj = auth.get("author") or {}
                if not isinstance(a_obj, dict):
                    continue
                aid = _short_author_id(a_obj.get("id"))
                if not aid:
                    continue
                name = str(a_obj.get("display_name") or "").strip() or aid
                orcid = str(a_obj.get("orcid") or "").strip() or None
                entry = authors_by_id.get(aid)
                if entry is None:
                    entry = SeedAuthor(author_id=aid, name=name, orcid=orcid)
                    authors_by_id[aid] = entry
                elif not entry.orcid and orcid:
                    entry.orcid = orcid
                for r in matched_roles:
                    if r not in entry.roles:
                        entry.roles.append(r)
                signature = _signature(work, aid)
                if signature is not None:
                    entry.signatures.append(signature)
                if w_doi and w_doi not in entry.seed_dois:
                    entry.seed_dois.append(w_doi)
                if w_title and w_title not in entry.seed_titles:
                    entry.seed_titles.append(w_title)

    return list(authors_by_id.values())


def _extract_pmcid(item: dict[str, Any]) -> str | None:
    ids = item.get("ids") or {}
    if isinstance(ids, dict):
        raw = str(ids.get("pmcid") or "")
        m = _PMCID_RE.search(raw.strip())
        if m:
            return f"PMC{m.group(1)}"
    return None


def _open_access(item: dict[str, Any]) -> bool:
    flag = (item.get("open_access") or {}).get("is_oa")
    return bool(flag) if flag is not None else bool(_extract_pmcid(item) or _pdf_url(item))


def _short_id(raw: Any) -> str:
    return str(raw or "").strip().rsplit("/", 1)[-1].upper()


def _signature(work: dict[str, Any], author_id: str) -> Signature | None:
    """The co-authors, institutions and printed ORCID of `author_id` on one OpenAlex work."""
    coauthors: dict[str, str] = {}
    institutions: dict[str, str] = {}
    orcid = None
    found = False
    for auth in work.get("authorships") or []:
        if not isinstance(auth, dict):
            continue
        raw_person = auth.get("author")
        person: dict[str, Any] = raw_person if isinstance(raw_person, dict) else {}
        aid = _short_author_id(person.get("id"))
        if aid != author_id:
            if aid:
                coauthors[aid] = str(person.get("display_name") or aid)
            continue
        found = True
        orcid = orcid or _short_id(auth.get("raw_orcid")) or None
        for inst in auth.get("institutions") or []:
            if isinstance(inst, dict) and _short_id(inst.get("id")):
                institutions[_short_id(inst["id"])] = str(inst.get("display_name") or "")
    if not found:
        return None
    return Signature(normalize_doi(work.get("doi")) or _short_id(work.get("id")), coauthors, institutions, orcid)


def _same_person(paper: Signature, known: Signature) -> str | None:
    """Why two papers of one profile are by the same person, or None when they do not show it."""
    if paper.orcid and known.orcid:
        return f"same ORCID as in {known.label}" if paper.orcid == known.orcid else None
    shared = sorted(known.coauthors[a] for a in paper.coauthors.keys() & known.coauthors.keys())
    places = sorted(known.institutions[i] for i in paper.institutions.keys() & known.institutions.keys())
    long_list = max(len(paper.coauthors), len(known.coauthors)) > LONG_AUTHOR_LIST
    if not shared or (not places and (len(shared) < 2 or long_list)):
        return None
    names = ", ".join(shared[:3]) + (f" and {len(shared) - 3} more" if len(shared) > 3 else "")
    basis = f"shared co-author{'s' if len(shared) > 1 else ''} {names}"
    if places:
        basis += f" and institution {places[0]}"
    return f"{basis}, with {known.label}"


def link_profile(
    seeds: list[Signature], papers: dict[str, Signature],
) -> dict[str, tuple[int, str]]:
    """Papers of an author profile that belong to the author of the seed papers.

    Starts at the seed papers and goes on from each linked paper, so an author who changed
    institution or group is followed through the papers in between. Returns, per paper, the number
    of steps from a seed paper and the reason for the link.
    """
    known_orcids = {s.orcid for s in seeds if s.orcid}
    linked: dict[str, tuple[int, str]] = {}
    front, step = list(seeds), 1
    left = dict(papers)
    while front and left:
        found: dict[str, Signature] = {}
        for key, paper in left.items():
            if paper.orcid and known_orcids and paper.orcid not in known_orcids:
                continue
            reason = next((r for known in front if (r := _same_person(paper, known))), None)
            if reason:
                linked[key] = (step, reason)
                found[key] = paper
        for key, paper in found.items():
            del left[key]
            if paper.orcid:
                known_orcids.add(paper.orcid)
        front, step = list(found.values()), step + 1
    return linked


def _profile_works(
    author: SeedAuthor,
    *,
    fetcher: Fetcher | None,
    opener: Callable[[str], Any] | None,
    api_key: str | None,
) -> list[dict[str, Any]]:
    """All papers of an author's OpenAlex profile, newest first (at most `MAX_PROFILE_PAGES` pages)."""
    works: list[dict[str, Any]] = []
    cursor: str | None = "*"
    for page in range(1, MAX_PROFILE_PAGES + 1):
        params: dict[str, str] = {
            "filter": f"authorships.author.id:{author.author_id}",
            "per-page": str(PROFILE_PAGE),
            "sort": "publication_date:desc",
            "select": "id,doi,ids,title,publication_date,cited_by_count,open_access,best_oa_location,"
                      "primary_location,locations,authorships",
        }
        # Cursor paging needs a key; numbered pages do not.
        if api_key:
            params.update(cursor=str(cursor), api_key=api_key)
        elif page > 1:
            params["page"] = str(page)
        payload = _fetch_json(f"{OPENALEX_WORKS}?{urllib.parse.urlencode(params)}", fetcher=fetcher, opener=opener)
        if not payload:
            author.incomplete = True
            return works
        results = [w for w in payload.get("results") or [] if isinstance(w, dict)]
        works.extend(results)
        cursor = (payload.get("meta") or {}).get("next_cursor")
        if len(results) < PROFILE_PAGE or (api_key and not cursor):
            return works
    author.incomplete = True
    return works


def discover_author_works(
    authors: list[SeedAuthor],
    *,
    exclude_dois: set[str] | None = None,
    max_per_author: int = 25,
    limit: int | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    include_supplements: bool = False,
    include_unlinked: bool = False,
    fetcher: Fetcher | None = None,
    opener: Callable[[str], Any] | None = None,
    pmc_resolver: Callable[[str, bool], Work | None] | None = None,
    openalex_key: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield follow-up work dicts for the resolved seed authors, tagged with author-expansion provenance.

    Only papers that `link_profile` ties to a seed paper are yielded, the most closely linked first
    and the newest first among equals. `include_unlinked` adds the rest of the profile after them.
    """
    excluded = {normalize_doi(d) for d in (exclude_dois or set()) if normalize_doi(d)}
    seen_dois: set[str] = set(excluded)
    seen_keys: set[str] = set()
    api_key = openalex_key or os.environ.get("INTEGRITY_OPENALEX_KEY") or None
    total_yielded = 0

    for author in authors:
        if limit is not None and total_yielded >= limit:
            return
        profile = _profile_works(author, fetcher=fetcher, opener=opener, api_key=api_key)
        signatures = {
            _short_id(item.get("id")): signature
            for item in profile if (signature := _signature(item, author.author_id)) is not None
        }
        links = link_profile(author.signatures, signatures)
        author.profile_papers = len(profile)
        author.linked_papers = sum(signatures[key].label not in excluded for key in links)

        candidates: list[tuple[int, dict[str, Any], str]] = []
        for item in profile:
            oa_id = _short_id(item.get("id"))
            doi = normalize_doi(item.get("doi"))
            published = str(item.get("publication_date") or "")
            if not _VALID_OA.match(oa_id) or (doi and doi in excluded) or not _open_access(item):
                continue
            if (date_from and published < date_from.isoformat()) or (date_to and published > date_to.isoformat()):
                continue
            if oa_id in links:
                candidates.append((links[oa_id][0], item, links[oa_id][1]))
                continue
            author.unlinked_open_access += 1
            if include_unlinked:
                candidates.append((len(profile) + 1, item, ""))
        candidates.sort(key=lambda c: c[0])  # stable: the newest stay first within a step

        author_yielded = 0
        for _step, item, reason in candidates:
            if author_yielded >= max_per_author or (limit is not None and total_yielded >= limit):
                break
            doi = normalize_doi(item.get("doi"))
            if doi and doi in seen_dois:
                continue
            oa_id = _short_id(item.get("id"))

            work_obj: Work | None = None
            pmcid = _extract_pmcid(item)
            if pmcid:
                if pmc_resolver is not None:
                    work_obj = pmc_resolver(pmcid, include_supplements)
                elif fetcher is not None:
                    work_obj = pmc_article(fetcher, pmcid, include_supplements=include_supplements)

            if work_obj is None:
                pdf = _pdf_url(item)
                if not pdf:
                    continue
                best_oa = item.get("best_oa_location") or {}
                work_obj = Work(
                    key=f"author:{author.author_id}:{oa_id}",
                    source=f"author_{author.author_id}",
                    ident=oa_id,
                    title=str(item.get("title") or "").strip(),
                    doi=doi or None,
                    published=str(item.get("publication_date") or "") or None,
                    licence=str(best_oa.get("license") or "") or None,
                    landing=str(best_oa.get("landing_page_url") or item.get("id") or "") or None,
                    files={"pdf": pdf},
                )
            if work_obj.key in seen_keys:
                continue
            seen_keys.add(work_obj.key)
            if doi:
                seen_dois.add(doi)

            d = work_obj.to_dict()
            if doi and not d.get("doi"):
                d["doi"] = doi
            raw_cites = item.get("cited_by_count")
            if isinstance(raw_cites, int) and not isinstance(raw_cites, bool):
                d["citation_count"] = raw_cites
            d["cohort"] = "author_expansion"
            d["seed_doi"] = author.seed_dois[0] if author.seed_dois else None
            d["seed_paper_title"] = author.seed_titles[0] if author.seed_titles else None
            d["seed_author_id"] = author.author_id
            d["seed_author_name"] = author.name
            d["seed_author_orcid"] = author.orcid
            d["seed_author_roles"] = ",".join(author.roles)
            d["seed_author_link"] = reason or "not linked: same OpenAlex profile only, may be another person"
            yield d
            author_yielded += 1
            total_yielded += 1


def seed_followup_store(
    out_store: Store,
    seed_papers: list[dict[str, Any]],
    rules,
    *,
    tools: list[str] | None = None,
    skip: list[str] | None = None,
) -> int:
    """Index original confirmed seed papers into the isolated follow-up Store so cross-paper
    detectors automatically link reuse between seed papers and newly discovered author papers."""
    seeded = 0
    for sp in seed_papers:
        src_path = Path(sp["path"])
        orig_rep = copy.deepcopy(sp["report"])
        saved_verdicts: list[tuple[str, str, str]] = []
        for f in orig_rep.get("findings") or []:
            v = f.pop("verdict", None)
            f.pop("key", None)
            if isinstance(v, dict) and v.get("verdict"):
                saved_verdicts.append((finding_key(f), str(v["verdict"]), str(v.get("note", ""))))

        orig_sha = (orig_rep.get("file") or {}).get("sha256")
        if out_store.has(orig_sha):
            continue

        rep_to_store = orig_rep
        if src_path.is_file():
            try:
                # Re-index panels, text fingerprints, and hidden provenance into out_store
                indexed_rep = check_file(src_path, rules, collection=out_store, tools=tools, skip=skip)
                # Preserve original DOI/work metadata while adopting freshly indexed cross-paper fingerprints
                if orig_rep.get("paper"):
                    for k, v in orig_rep["paper"].items():
                        if v and not indexed_rep.get("paper", {}).get(k):
                            indexed_rep.setdefault("paper", {})[k] = v
                if orig_rep.get("work"):
                    merged_work = dict(orig_rep["work"])
                    merged_work.update(indexed_rep.get("work") or {})
                    indexed_rep["work"] = merged_work
                rep_to_store = indexed_rep
            except Exception:
                rep_to_store = orig_rep

        work = dict(rep_to_store.get("work") or {})
        work["cohort"] = "author_expansion_seed"
        if sp.get("doi"):
            work["seed_doi"] = sp["doi"]
        rep_to_store["work"] = work
        pid = out_store.add_report(rep_to_store)
        for fkey, verdict, note in saved_verdicts:
            out_store.set_verdict(pid, fkey, verdict, note)
        seeded += 1
    return seeded
