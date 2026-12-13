# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for isolated author-corpus follow-up branch (`integrity follow-authors`)."""
from __future__ import annotations

import csv
import json
import sqlite3
import urllib.parse

import numpy as np
import pytest

from integrity.check import check_file
from integrity.cli import main
from integrity.dossier import curate_issues
from integrity.harvest.authors import (
    DEFAULT_ROLES,
    Signature,
    discover_author_works,
    extract_seed_papers,
    link_profile,
    parse_roles,
    resolve_seed_authors,
    seed_followup_store,
)
from integrity.harvest.model import Work
from integrity.harvest.net import Fetcher
from integrity.harvest.run import process_job
from integrity.ruleset import load_rules
from integrity.store import Store, finding_key
from test_images import composite, png, texture


def test_parse_roles_defaults_all_and_validation():
    assert parse_roles(None) == DEFAULT_ROLES == ("corresponding", "first", "last")
    assert parse_roles("corresponding,first,last") == ("corresponding", "first", "last")
    assert parse_roles("all") == ("corresponding", "first", "last", "middle")
    with pytest.raises(ValueError, match="unknown author role"):
        parse_roles("first,bogus")


def test_resolve_seed_authors_filters_by_role_and_deduplicates():
    def fake_opener(url: str):
        decoded = urllib.parse.unquote(url)
        assert "api.openalex.org/works" in decoded
        return {
            "results": [
                {
                    "id": "https://openalex.org/W100",
                    "doi": "https://doi.org/10.1000/seed-1",
                    "title": "Seed Paper One",
                    "authorships": [
                        {
                            "author_position": "first",
                            "is_corresponding": False,
                            "author": {
                                "id": "https://openalex.org/A1001",
                                "display_name": "Author First",
                                "orcid": "https://orcid.org/0000-0001-1111-1111",
                            },
                        },
                        {
                            "author_position": "middle",
                            "is_corresponding": False,
                            "author": {
                                "id": "https://openalex.org/A1002",
                                "display_name": "Author Middle",
                                "orcid": None,
                            },
                        },
                        {
                            "author_position": "middle",
                            "is_corresponding": True,
                            "author": {
                                "id": "https://openalex.org/A1003",
                                "display_name": "Author Corresponding",
                                "orcid": "https://orcid.org/0000-0002-2222-2222",
                            },
                        },
                        {
                            "author_position": "last",
                            "is_corresponding": True,
                            "author": {
                                "id": "https://openalex.org/A1004",
                                "display_name": "Author Last",
                                "orcid": None,
                            },
                        },
                    ],
                }
            ]
        }

    seeds = [{"paper_id": 1, "path": "p.pdf", "doi": "10.1000/seed-1", "title": "Seed Paper One", "report": {}}]
    authors = resolve_seed_authors(seeds, roles=DEFAULT_ROLES, opener=fake_opener)
    by_id = {a.author_id: a for a in authors}
    assert set(by_id) == {"A1001", "A1003", "A1004"}  # Author Middle excluded!
    assert by_id["A1001"].roles == ["first"]
    assert by_id["A1003"].roles == ["corresponding"]
    assert by_id["A1004"].roles == ["corresponding", "last"]
    assert by_id["A1001"].seed_dois == ["10.1000/seed-1"]

    all_authors = resolve_seed_authors(seeds, roles=parse_roles("all"), opener=fake_opener)
    assert {a.author_id for a in all_authors} == {"A1001", "A1002", "A1003", "A1004"}


def authorship(author_id, name="", institutions=(), orcid=None, position="middle"):
    return {
        "author_position": position,
        "author": {"id": f"https://openalex.org/{author_id}" if author_id else None, "display_name": name or author_id},
        "institutions": [{"id": f"https://openalex.org/{i}", "display_name": f"Affiliation {i}"} for i in institutions],
        "raw_orcid": orcid,
    }


def signature(label, coauthors=(), institutions=(), orcid=None):
    return Signature(label, {a: a for a in coauthors}, {i: i for i in institutions}, orcid)


def test_link_profile_separates_people_with_one_name():
    seed = signature("seed", ["B", "C", "D"], ["I1"])
    papers = {
        "two coauthors": signature("p1", ["B", "C", "X"], ["I2"]),
        "one and place": signature("p2", ["B", "Y"], ["I1"]),
        "one only": signature("p3", ["B"], ["I9"]),
        "place only": signature("p4", ["Z"], ["I1"]),
        "nothing": signature("p5"),
    }
    links = link_profile([seed], papers)
    assert set(links) == {"two coauthors", "one and place"}
    assert links["one and place"] == (1, "shared co-author B and institution I1, with seed")


def test_link_profile_follows_an_author_to_a_new_institution():
    papers = {
        "later": signature("p2", ["X", "Y"], ["I2"]),
        "move": signature("p1", ["B", "C", "X"], ["I2"]),
        "stranger": signature("p3", ["Q"], ["I2"]),
    }
    links = link_profile([signature("seed", ["B", "C"], ["I1"])], papers)
    assert {k: step for k, (step, _) in links.items()} == {"move": 1, "later": 2}


def test_link_profile_uses_printed_orcids_and_distrusts_long_author_lists():
    seed = signature("seed", ["B", "C"], ["I1"], "0000-1")
    crowd = [f"N{i}" for i in range(60)]
    links = link_profile([seed], {
        "same orcid": signature("p1", [], [], "0000-1"),
        "other orcid": signature("p2", ["B", "C"], ["I1"], "0000-2"),
        "consortium": signature("p3", ["B", "C", *crowd], ["I2"]),
        "consortium, same place": signature("p4", ["B", "C", *crowd], ["I1"]),
    })
    assert set(links) == {"same orcid", "consortium, same place"}


def profile_page(url, works):
    """Answers like OpenAlex without a key: numbered pages only."""
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
    assert "cursor" not in query
    page, size = int(query.get("page", ["1"])[0]), int(query["per-page"][0])
    return {"results": works[(page - 1) * size : page * size], "meta": {"next_cursor": None}}


def test_discover_author_works_reads_the_whole_profile_and_leaves_namesakes_out(monkeypatch):
    from integrity.harvest.authors import SeedAuthor

    monkeypatch.delenv("INTEGRITY_OPENALEX_KEY", raising=False)

    def work(n, coauthors, institution, year):
        return {
            "id": f"https://openalex.org/W{n}", "doi": f"https://doi.org/10.1000/w{n}", "title": f"Paper {n}",
            "ids": {"pmcid": f"https://www.ncbi.nlm.nih.gov/pmc/articles/{n}"}, "publication_date": f"{year}-01-01",
            "open_access": {"is_oa": n != 3},
            "authorships": [authorship("A1", institutions=[institution]), *(authorship(c) for c in coauthors)],
        }

    strangers = [work(1000 + i, ["A90"], "I9", 2026) for i in range(120)]
    works = [*strangers, work(1, ["A5", "A6"], "I2", 2020), work(3, ["A2", "A3", "A5"], "I2", 2019),
             work(2, ["A2"], "I1", 2012)]
    author = SeedAuthor("A1", "Familyah Familyai", seed_dois=["10.1000/seed"],
                        signatures=[Signature("10.1000/seed", {"A2": "B", "A3": "C"}, {"I1": "U"})])
    asked = []

    def pmc(pmcid, supplements):
        asked.append(pmcid)
        return Work(key=f"pmc:{pmcid}", source="pmc", ident=pmcid, title=pmcid, files={"pdf": "https://example.org/a.pdf"})

    found = list(discover_author_works([author], opener=lambda url: profile_page(url, works), pmc_resolver=pmc))
    # Paper 1 hangs on paper 3 by one co-author and the new institution; paper 3 itself is not open access.
    assert [w["doi"] for w in found] == ["10.1000/w2", "10.1000/w1"]
    assert asked == ["PMC2", "PMC1"]
    assert found[0]["seed_author_link"] == "shared co-author B and institution U, with 10.1000/seed"
    assert (author.profile_papers, author.linked_papers, author.unlinked_open_access, author.incomplete) == (123, 3, 120, False)

    everything = list(discover_author_works([author], max_per_author=5, include_unlinked=True,
                                            opener=lambda url: profile_page(url, works), pmc_resolver=pmc))
    assert [w["doi"] for w in everything[:2]] == ["10.1000/w2", "10.1000/w1"] and len(everything) == 5
    assert everything[2]["seed_author_link"].startswith("not linked")


def test_discover_author_works_reports_an_unreadable_profile():
    from integrity.harvest.authors import SeedAuthor

    author = SeedAuthor("A1", "Familyah Familyai")
    assert list(discover_author_works([author], opener=lambda url: None)) == []
    assert author.incomplete


def test_discover_author_works_excludes_seed_prefers_pmc_and_deduplicates():
    def fake_opener(url: str):
        decoded = urllib.parse.unquote(url)
        if "A1001" in decoded:
            return {
                "results": [
                    {
                        # Seed paper itself -> must be excluded
                        "id": "https://openalex.org/W100",
                        "doi": "https://doi.org/10.1000/seed-1",
                        "ids": {"pmcid": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC100"},
                        "title": "Seed Paper One",
                        "publication_date": "2024-01-10",
                        "cited_by_count": 50,
                        "best_oa_location": {"pdf_url": "https://example.org/seed.pdf"},
                    },
                    {
                        # Follow-up paper with PMCID -> resolved via PMC S3
                        "id": "https://openalex.org/W201",
                        "doi": "https://doi.org/10.1000/follow-pmc",
                        "ids": {"pmcid": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC201"},
                        "title": "Follow-Up PMC Paper",
                        "publication_date": "2023-06-01",
                        "cited_by_count": 33,
                        "best_oa_location": {"pdf_url": "https://example.org/fallback.pdf"},
                        "authorships": [authorship("A1001", institutions=["I1"]), authorship("A1004", institutions=["I1"])],
                    },
                    {
                        # Follow-up paper without PMCID -> direct OA PDF fallback
                        "id": "https://openalex.org/W202",
                        "doi": "https://doi.org/10.1000/follow-oa",
                        "ids": {},
                        "authorships": [authorship("A1001", institutions=["I1"]), authorship("A1004")],
                        "title": "Follow-Up OA PDF Paper",
                        "publication_date": "2023-02-15",
                        "cited_by_count": 12,
                        "best_oa_location": {
                            "pdf_url": "https://example.org/follow202.pdf",
                            "license": "cc-by",
                            "landing_page_url": "https://example.org/w202",
                        },
                    },
                ],
                "meta": {"next_cursor": None},
            }
        if "A1004" in decoded:
            return {
                "results": [
                    {
                        # Duplicate of W201 co-authored by A1004 -> must be deduplicated
                        "id": "https://openalex.org/W201",
                        "doi": "https://doi.org/10.1000/follow-pmc",
                        "ids": {"pmcid": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC201"},
                        "title": "Follow-Up PMC Paper",
                        "publication_date": "2023-06-01",
                        "cited_by_count": 33,
                        "best_oa_location": {"pdf_url": "https://example.org/fallback.pdf"},
                        "authorships": [authorship("A1001", institutions=["I1"]), authorship("A1004", institutions=["I1"])],
                    }
                ],
                "meta": {"next_cursor": None},
            }
        return {"results": [], "meta": {"next_cursor": None}}

    def fake_pmc(pmcid: str, include_supplements: bool) -> Work | None:
        if pmcid == "PMC201":
            return Work(
                key="pmc:PMC201.1",
                source="pmc",
                ident="PMC201.1",
                title="Follow-Up PMC Paper",
                doi="10.1000/follow-pmc",
                files={"pdf": "https://pmc-oa-opendata.s3.amazonaws.com/PMC201.1/PMC201.1.pdf",
                       "xml": "https://pmc-oa-opendata.s3.amazonaws.com/PMC201.1/PMC201.1.xml"},
            )
        return None

    from integrity.harvest.authors import SeedAuthor

    authors = [
        SeedAuthor("A1001", "Author First", "https://orcid.org/0000-0001-1111-1111", ["first"], ["10.1000/seed-1"], ["Seed Paper One"],
                   [Signature("10.1000/seed-1", {"A1004": "Author Last"}, {"I1": "University"})]),
        SeedAuthor("A1004", "Author Last", None, ["corresponding", "last"], ["10.1000/seed-1"], ["Seed Paper One"],
                   [Signature("10.1000/seed-1", {"A1001": "Author First"}, {"I1": "University"})]),
    ]
    works = list(
        discover_author_works(
            authors,
            exclude_dois={"10.1000/seed-1"},
            max_per_author=10,
            opener=fake_opener,
            pmc_resolver=fake_pmc,
        )
    )
    assert len(works) == 2
    by_doi = {w["doi"]: w for w in works}
    assert set(by_doi) == {"10.1000/follow-pmc", "10.1000/follow-oa"}
    assert by_doi["10.1000/follow-pmc"]["source"] == "pmc"
    assert "xml" in by_doi["10.1000/follow-pmc"]["files"]
    assert by_doi["10.1000/follow-pmc"]["cohort"] == "author_expansion"
    assert by_doi["10.1000/follow-pmc"]["seed_doi"] == "10.1000/seed-1"
    assert by_doi["10.1000/follow-pmc"]["seed_author_name"] == "Author First"
    assert by_doi["10.1000/follow-pmc"]["citation_count"] == 33
    assert by_doi["10.1000/follow-oa"]["files"] == {"pdf": "https://example.org/follow202.pdf"}


def test_seed_followup_store_links_cross_paper_reuse_and_preserves_cohort_in_curate(tmp_path):
    import pymupdf

    def two_page_pdf(path, img_bytes):
        pdf = pymupdf.open()
        p1 = pdf.new_page()
        p1.insert_text((72, 72), "Title Page", fontsize=14)
        p2 = pdf.new_page()
        p2.insert_image(pymupdf.Rect(72, 100, 360, 220), stream=img_bytes)
        pdf.save(path)
        pdf.close()
        return path

    # Create a confirmed seed PDF with a duplicated rotated panel on page 2,
    # plus a follow-up PDF reusing one of its panels on page 2 (page 1 is skipped as publisher marks)
    shared_panel = texture(81)
    seed_pdf = two_page_pdf(
        tmp_path / "seed_paper.pdf",
        png(composite([shared_panel, texture(82), np.rot90(shared_panel)])),
    )
    followup_pdf = two_page_pdf(
        tmp_path / "followup_paper.pdf",
        png(composite([texture(83), shared_panel, texture(84)])),
    )

    rules = load_rules()
    baseline_db = tmp_path / "baseline.sqlite"
    with Store(baseline_db) as src:
        rep = check_file(seed_pdf, rules, tools=["image-duplication"])
        rep["paper"]["doi"] = "10.1000/seed-confirmed"
        rep["paper"]["title"] = "Confirmed Seed Paper"
        pid = src.add_report(rep)
        f0 = src.paper(pid)["report"]["findings"][0]
        src.set_verdict(pid, finding_key(f0), "confirmed", "Confirmed rotated panel")

    seeds = extract_seed_papers(baseline_db, include=("confirmed",))
    assert len(seeds) == 1 and seeds[0]["doi"] == "10.1000/seed-confirmed"

    followup_db = tmp_path / "author_followup.sqlite"

    class _LocalFetcher(Fetcher):
        def download(self, url, dest):
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(followup_pdf.read_bytes())

    work = {
        "key": "author:A1001:W900",
        "source": "author_A1001",
        "ident": "W900",
        "title": "Author Follow-Up Paper",
        "doi": "10.1000/followup-1",
        "cohort": "author_expansion",
        "seed_doi": "10.1000/seed-confirmed",
        "seed_paper_title": "Confirmed Seed Paper",
        "seed_author_id": "A1001",
        "seed_author_name": "Author First",
        "seed_author_roles": "first,corresponding",
        "citation_count": 77,
        "files": {"pdf": "https://example.org/followup.pdf"},
    }

    with Store(followup_db) as dst:
        assert seed_followup_store(dst, seeds, rules, tools=["image-duplication", "cross-paper-images"]) == 1
        status, _ = process_job(
            work, dst, _LocalFetcher(), rules, tmp_path / "dl", {"pdf"},
            keep="all", tools=["image-duplication", "cross-paper-images"],
        )
        assert status == "done"
        all_papers = dst.papers()
        assert len(all_papers) == 2
        followup_row = next(p for p in all_papers if "followup" in (dst.paper(p["id"])["report"].get("work", {}).get("doi") or ""))
        full = dst.paper(followup_row["id"])
        assert full is not None
        assert full["citation_count"] == 77
        assert full["report"]["work"]["cohort"] == "author_expansion"
        assert full["report"]["work"]["seed_doi"] == "10.1000/seed-confirmed"
        assert full["report"]["work"]["seed_author_name"] == "Author First"
        # Cross-paper image reuse between the seeded confirmed paper and the follow-up paper is detected!
        cross_findings = [f for f in full["report"]["findings"] if f["category"] == "image_reuse_across_papers"]
        assert len(cross_findings) == 1
        dst.set_verdict(followup_row["id"], finding_key(cross_findings[0]), "confirmed", "Panel reused from seed paper")

    # Curating the follow-up DB preserves cohort/seed provenance in SQLite & CSV
    cur_out = tmp_path / "followup_curated"
    cat = curate_issues(followup_db, cur_out)
    by_doi = {r["doi"]: r for r in cat["issues"]}
    assert by_doi["10.1000/followup-1"]["cohort"] == "author_expansion"
    assert by_doi["10.1000/followup-1"]["seed_doi"] == "10.1000/seed-confirmed"
    assert by_doi["10.1000/followup-1"]["seed_author"] == "Author First"
    assert by_doi["10.1000/seed-confirmed"]["cohort"] == "author_expansion_seed"

    con = sqlite3.connect(cur_out / "issues.sqlite")
    try:
        row = con.execute(
            "SELECT cohort, seed_doi, seed_author FROM curated_papers WHERE doi = '10.1000/followup-1'"
        ).fetchone()
        assert row == ("author_expansion", "10.1000/seed-confirmed", "Author First")
    finally:
        con.close()

    with (cur_out / "issues_papers.csv").open(encoding="utf-8-sig") as fh:
        csv_by_doi = {r["doi"]: r for r in csv.DictReader(fh)}
    assert csv_by_doi["10.1000/followup-1"]["cohort"] == "author_expansion"
    assert csv_by_doi["10.1000/followup-1"]["seed_author"] == "Author First"


def test_cli_follow_authors_guards_and_dry_run(tmp_path, monkeypatch, capsys):
    src_db = tmp_path / "src.sqlite"
    with Store(src_db) as store:
        rep = {
            "file": {"path": str(tmp_path / "p.pdf"), "sha256": "deadbeef", "format": "pdf"},
            "paper": {"title": "Flagged Paper", "doi": "10.1000/flagged"},
            "priority": "medium",
            "findings": [{
                "detector": "duplication", "category": "image_duplication", "strength": "moderate",
                "title": "Dup", "evidence": "e", "location": {"page": 1}, "explanation": "x", "details": {},
            }],
        }
        pid = store.add_report(rep)
        f = store.paper(pid)["report"]["findings"][0]
        store.set_verdict(pid, finding_key(f), "confirmed", "Confirmed")

    # Guard 1: refuses --offline
    with pytest.raises(SystemExit, match="--offline"):
        main(["follow-authors", "--from-db", str(src_db), "--out-db", str(tmp_path / "out.sqlite"), "--offline"])

    # Guard 2: refuses writing into the same DB as --from-db
    with pytest.raises(SystemExit, match="separate database"):
        main(["follow-authors", "--from-db", str(src_db), "--out-db", str(src_db)])

    # Dry-run JSON output (mocked Fetcher.text)
    def fake_text(self, url: str) -> str:
        decoded = urllib.parse.unquote(url)
        if "doi:" in decoded:
            return json.dumps({
                "results": [{
                    "id": "https://openalex.org/W1",
                    "doi": "https://doi.org/10.1000/flagged",
                    "title": "Flagged Paper",
                    "authorships": [{
                        "author_position": "last",
                        "is_corresponding": True,
                        "author": {"id": "https://openalex.org/A555", "display_name": "Author Last"},
                        "institutions": [{"id": "https://openalex.org/I7", "display_name": "Affiliation G"}],
                    }, authorship("A556", "Author Peer")],
                }]
            })
        return json.dumps({
            "results": [{
                "id": "https://openalex.org/W2",
                "doi": "https://doi.org/10.1000/other",
                "ids": {},
                "title": "Other Study",
                "publication_date": "2024-05-01",
                "cited_by_count": 14,
                "best_oa_location": {"pdf_url": "https://example.org/other.pdf"},
                "authorships": [authorship("A555", institutions=["I7"]), authorship("A556", "Author Peer")],
            }, {
                "id": "https://openalex.org/W3",
                "doi": "https://doi.org/10.1000/namesake",
                "title": "Paper by Another Author",
                "publication_date": "2025-05-01",
                "best_oa_location": {"pdf_url": "https://example.org/namesake.pdf"},
                "authorships": [authorship("A555", institutions=["I8"])],
            }],
            "meta": {"next_cursor": None},
        })

    monkeypatch.setattr(Fetcher, "text", fake_text)
    rc = main([
        "follow-authors",
        "--from-db", str(src_db),
        "--out-db", str(tmp_path / "followup.sqlite"),
        "--dry-run", "--format", "json",
    ])
    assert rc == 0
    printed = capsys.readouterr()
    assert "1 of 2 papers" in printed.err and "1 open-access paper(s) left out" in printed.err
    out = json.loads(printed.out)
    assert out["roles"] == ["corresponding", "first", "last"]
    assert out["resolved_authors"][0]["author_id"] == "A555"
    assert len(out["discovered_works"]) == 1
    assert out["discovered_works"][0]["doi"] == "10.1000/other"
    assert not (tmp_path / "followup.sqlite").exists()


def test_run_jobs_process_pool_preserves_cross_paper_image_reuse_and_max_workers(tmp_path, monkeypatch):
    import pymupdf

    from integrity.harvest.run import max_workers, run_jobs

    monkeypatch.setenv("INTEGRITY_MAX_WORKERS", "6")
    assert max_workers() == 6

    def two_page_pdf(path, img_bytes):
        pdf = pymupdf.open()
        pdf.new_page().insert_text((72, 72), "Cover Page", fontsize=14)
        pdf.new_page().insert_image(pymupdf.Rect(72, 100, 360, 220), stream=img_bytes)
        pdf.save(path)
        pdf.close()
        return path

    shared = texture(91)
    pdf_a = two_page_pdf(tmp_path / "a.pdf", png(composite([shared, texture(92)])))
    pdf_b = two_page_pdf(tmp_path / "b.pdf", png(composite([texture(93), shared])))
    url_map = {"https://example.org/a.pdf": pdf_a.read_bytes(), "https://example.org/b.pdf": pdf_b.read_bytes()}

    class _MemFetcher(Fetcher):
        def download(self, url, dest):
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(url_map[url])

    works = [
        {"key": "pmc:A", "source": "pmc", "ident": "A", "title": "Paper A", "files": {"pdf": "https://example.org/a.pdf"}},
        {"key": "pmc:B", "source": "pmc", "ident": "B", "title": "Paper B", "files": {"pdf": "https://example.org/b.pdf"}},
    ]
    with Store(tmp_path / "harvest_mp.sqlite") as store:
        store.add_jobs(works, "mp-test")
        counts = run_jobs(
            store, _MemFetcher(), load_rules(), tmp_path / "dl", {"pdf"},
            keep="all", workers=2, tools=["image-duplication", "cross-paper-images"],
        )
        assert counts == {"done": 2, "failed": 0}
        papers = store.papers()
        assert len(papers) == 2
        cross_counts = [
            len([f for f in store.paper(p["id"])["report"]["findings"] if f["category"] == "image_reuse_across_papers"])
            for p in papers
        ]
        assert cross_counts == [1, 1]

