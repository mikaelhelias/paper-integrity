# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for open bibliometrics (citation count + OpenAlex 2-year journal impact) and
review-phase allowed-reuse verification for image duplications."""
from __future__ import annotations

import csv
import sqlite3
import urllib.parse

import numpy as np
import pytest

from integrity.check import check_file
from integrity.cli import main
from integrity.detectors.duplication import _annotate_captions, _finding
from integrity.dossier import curate_issues
from integrity.model import Block, Document, Strength
from integrity.opinion import SYSTEM as OPINION_SYSTEM
from integrity.references.metrics import lookup_bibliometrics
from integrity.store import Store, finding_key
from test_images import composite, pdf_with_images, png, texture

# ---------------------------------------------------------------------------
# 1. Bibliometrics lookup (OpenAlex + Crossref fallback)
# ---------------------------------------------------------------------------


def test_lookup_bibliometrics_openalex_and_crossref_fallback():
    seen_urls: list[str] = []

    def fake_opener(url: str):
        seen_urls.append(url)
        decoded = urllib.parse.unquote(url)
        if "api.openalex.org/works" in decoded:
            return {
                "results": [
                    {
                        "doi": "https://doi.org/10.1000/paper-a",
                        "cited_by_count": 247,
                        "primary_location": {
                            "source": {
                                "id": "https://openalex.org/S111111",
                                "issn_l": "1234-5678",
                            }
                        },
                    }
                ]
            }
        if "api.crossref.org/works/10.1000/paper-b" in decoded:
            return {
                "message": {
                    "is-referenced-by-count": 19,
                    "ISSN": ["9876-543X"],
                }
            }
        if "api.openalex.org/sources" in decoded and "openalex:S111111" in decoded:
            return {
                "results": [
                    {
                        "id": "https://openalex.org/S111111",
                        "issn_l": "1234-5678",
                        "issn": ["1234-5678"],
                        "summary_stats": {"2yr_mean_citedness": 14.7256, "h_index": 312},
                    }
                ]
            }
        if "api.openalex.org/sources" in decoded and "issn:" in decoded:
            return {
                "results": [
                    {
                        "id": "https://openalex.org/S222222",
                        "issn_l": "9876-543X",
                        "issn": ["9876-543X"],
                        "summary_stats": {"2yr_mean_citedness": 3.45, "h_index": 58},
                    },
                    {
                        "id": "https://openalex.org/S333333",
                        "issn_l": "2045-9999",
                        "issn": ["2045-9999"],
                        "summary_stats": {"2yr_mean_citedness": 6.12, "h_index": 91},
                    },
                ]
            }
        return {}

    res = lookup_bibliometrics(
        ["https://doi.org/10.1000/Paper-A", "10.1000/paper-b"],
        issns=["2045-9999"],
        opener=fake_opener,
    )
    assert res["10.1000/paper-a"] == {
        "citation_count": 247,
        "journal_impact_2yr": 14.726,
        "journal_h_index": 312,
        "metrics_source": "openalex",
    }
    assert res["10.1000/paper-b"] == {
        "citation_count": 19,
        "journal_impact_2yr": 3.45,
        "journal_h_index": 58,
        "metrics_source": "openalex+crossref",
    }
    assert res["issn:2045-9999"]["journal_impact_2yr"] == 6.12
    assert res["issn:2045-9999"]["journal_h_index"] == 91


# ---------------------------------------------------------------------------
# 2. Store + Curated Issues DB persistence & schema migration
# ---------------------------------------------------------------------------


def test_store_metrics_persistence_and_migration(tmp_path):
    db_path = tmp_path / "legacy_review.sqlite"
    # Simulate an older Store database missing citation_count & journal_impact_2yr columns
    con = sqlite3.connect(db_path)
    con.executescript(
        """
        CREATE TABLE papers (
            id INTEGER PRIMARY KEY, path TEXT NOT NULL, sha256 TEXT, title TEXT,
            format TEXT, priority TEXT, report TEXT NOT NULL, checked_at REAL NOT NULL,
            finding_keys TEXT, kinds TEXT, link TEXT, refs_checked INTEGER
        );
        CREATE UNIQUE INDEX papers_sha ON papers(sha256);
        """
    )
    con.commit()
    con.close()

    with Store(db_path) as store:
        rep = {
            "file": {"path": str(tmp_path / "a.pdf"), "sha256": "abc123", "format": "pdf"},
            "paper": {"title": "Sample Study", "doi": "10.1000/sample"},
            "work": {"citation_count": 42, "journal_impact_2yr": 5.25},
            "priority": "none",
            "findings": [],
        }
        pid = store.add_report(rep)
        summary = store.paper_summary(pid)
        assert summary is not None
        assert summary["citation_count"] == 42
        assert summary["journal_impact_2yr"] == 5.25

        store.set_metrics(pid, citation_count=88, journal_impact_2yr=7.8912, journal_h_index=120, metrics_source="openalex")
        full = store.paper(pid)
        assert full is not None
        assert full["citation_count"] == 88
        assert full["journal_impact_2yr"] == 7.891
        assert full["report"]["work"]["journal_h_index"] == 120
        assert store.papers()[0]["citation_count"] == 88


def test_curate_issues_enriches_metrics_migrates_snapshots_and_offline_guard(tmp_path):
    (tmp_path / "p1").mkdir()
    a1, b1 = texture(71), texture(72)
    pdf1 = pdf_with_images(
        tmp_path / "p1" / "paper.pdf",
        [(png(composite([a1, b1, np.rot90(a1)])), (72, 100, 360, 220))],
    )

    src_db = tmp_path / "src.sqlite"
    with Store(src_db) as store:
        rep = check_file(pdf1, tools=["image-duplication"])
        rep["paper"]["doi"] = "10.1000/high-impact"
        rep["paper"]["title"] = "High Impact Duplication Case"
        pid = store.add_report(rep)
        f = store.paper(pid)["report"]["findings"][0]
        store.set_verdict(pid, finding_key(f), "confirmed", "Rotated panel confirmed")

    # Pre-seed an older longitudinal_snapshots table without citation_count / journal_impact_2yr
    out_dir = tmp_path / "curated"
    out_dir.mkdir()
    con = sqlite3.connect(out_dir / "issues.sqlite")
    con.execute(
        """
        CREATE TABLE longitudinal_snapshots (
            snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
            observed_at TEXT NOT NULL, paper_slug TEXT NOT NULL, doi TEXT, journal TEXT,
            published_year TEXT, field TEXT, open_access_status TEXT, manuscript_status TEXT,
            pubpeer_status TEXT, pubpeer_comments INTEGER, confirmed_findings INTEGER NOT NULL DEFAULT 0,
            total_findings INTEGER NOT NULL DEFAULT 0, confirmed_error_types TEXT
        )
        """
    )
    con.commit()
    con.close()

    def fake_metrics_opener(url: str):
        if "api.openalex.org/works" in url:
            return {
                "results": [
                    {
                        "doi": "https://doi.org/10.1000/high-impact",
                        "cited_by_count": 315,
                        "primary_location": {"source": {"id": "https://openalex.org/S999", "issn_l": "0028-0836"}},
                    }
                ]
            }
        if "api.openalex.org/sources" in url:
            return {
                "results": [
                    {
                        "id": "https://openalex.org/S999",
                        "issn_l": "0028-0836",
                        "issn": ["0028-0836"],
                        "summary_stats": {"2yr_mean_citedness": 50.52, "h_index": 1350},
                    }
                ]
            }
        return {}

    cat = curate_issues(src_db, out_dir, metrics=True, metrics_opener=fake_metrics_opener)
    assert cat["metrics_enriched"] is True
    assert cat["counts"]["papers_with_citations"] == 1
    assert cat["counts"]["papers_with_journal_impact"] == 1
    rec = cat["issues"][0]
    assert rec["citation_count"] == 315
    assert rec["journal_impact_2yr"] == 50.52
    assert rec["journal_h_index"] == 1350
    assert rec["metrics_source"] == "openalex"

    # SQLite tables (including migrated longitudinal_snapshots)
    con = sqlite3.connect(out_dir / "issues.sqlite")
    try:
        cp = con.execute("SELECT citation_count, journal_impact_2yr, journal_h_index, metrics_source FROM curated_papers").fetchone()
        assert cp == (315, 50.52, 1350, "openalex")
        cf = con.execute("SELECT citation_count, journal_impact_2yr FROM curated_findings").fetchone()
        assert cf == (315, 50.52)
        ls = con.execute("SELECT citation_count, journal_impact_2yr FROM longitudinal_snapshots").fetchone()
        assert ls == (315, 50.52)
    finally:
        con.close()

    # CSVs, CATALOG.md, REPORT.html
    with (out_dir / "issues_papers.csv").open(encoding="utf-8-sig") as fh:
        p_rows = list(csv.DictReader(fh))
    assert p_rows[0]["citation_count"] == "315"
    assert p_rows[0]["journal_impact_2yr"] == "50.52"

    with (out_dir / "issues_findings.csv").open(encoding="utf-8-sig") as fh:
        f_rows = list(csv.DictReader(fh))
    assert f_rows[0]["citation_count"] == "315"
    assert f_rows[0]["journal_impact_2yr"] == "50.52"

    assert "315 cites" in (out_dir / "CATALOG.md").read_text(encoding="utf-8")
    assert "50.52" in (out_dir / "CATALOG.md").read_text(encoding="utf-8")
    report_html = (out_dir / "REPORT.html").read_text(encoding="utf-8")
    assert "Citations: 315" in report_html
    assert "2-yr Impact: 50.52" in report_html

    # CLI --metrics --offline guard
    with pytest.raises(SystemExit, match="--offline"):
        main(["curate", "--db", str(src_db), "--out", str(tmp_path / "offline_out"), "--metrics", "--offline"])


# ---------------------------------------------------------------------------
# 3. Review-phase allowed-reuse checks (same sample, different magnification, etc.)
# ---------------------------------------------------------------------------


def _pair(*, transform: str = "identical", scale: float = 1.0, matched_by: str = "whole panel",
          changes: list[str] | None = None, page_a: int = 3, page_b: int = 3) -> dict:
    return {
        "first": {"page": page_a, "bbox": [10, 10, 90, 90], "figure": "Figure 2"},
        "second": {"page": page_b, "bbox": [110, 10, 190, 90], "figure": "Figure 2"},
        "transform": transform,
        "scale": scale,
        "changes": list(changes or []),
        "similarity": 0.93,
        "matched_by": matched_by,
        "text": f"Figure 2, page {page_a} and Figure 2, page {page_b}: similarity 0.93",
    }


def test_allowed_reuse_same_sample_different_magnification_and_scale_bars():
    # 1. Rescaled/cropped match with 100× and 400× in legend -> allowed_reuse + INFO
    doc_mag = Document(
        path="mag.pdf", format="pdf",
        blocks=[Block(text="Figure 2. H&E staining of liver sections shown at 100× (top) and 400× (bottom).", page=3)],
    )
    p_mag = _pair(scale=2.0, matched_by="keypoints", changes=["rescaled ×2.0", "partly overlapping"])
    _annotate_captions(doc_mag, [p_mag])
    assert p_mag["reuse_assessment"] == "allowed_reuse"
    assert "100× vs 400×" in p_mag["reuse_reason"]
    f_mag = _finding([p_mag], 1)
    assert f_mag.strength == Strength.INFO
    assert f_mag.details["reuse_summary"] == {
        "allowed_reuse_pairs": 1,
        "needs_review_pairs": 0,
        "all_allowed_reuse": True,
    }

    # 2. Rescaled/cropped match with paired distinct scale bars (200 μm and 50 μm) -> allowed_reuse + INFO
    doc_bar = Document(
        path="bar.pdf", format="pdf",
        blocks=[Block(text="Figure 2. IHC staining of tumor tissue. Scale bars: 200 μm (left) and 50 μm (right).", page=3)],
    )
    p_bar = _pair(scale=0.5, matched_by="keypoints", changes=["rescaled ×0.5", "partly overlapping"])
    _annotate_captions(doc_bar, [p_bar])
    assert p_bar["reuse_assessment"] == "allowed_reuse"
    assert "scale bars" in p_bar["reuse_reason"]
    assert _finding([p_bar], 1).strength == Strength.INFO

    # 3. Same-scale whole-panel copy with 100× and 400× in legend is NOT a zoom -> stays needs_review (WEAK)
    p_same_scale = _pair(scale=1.0, matched_by="whole panel", changes=[])
    _annotate_captions(doc_mag, [p_same_scale])
    assert p_same_scale["reuse_assessment"] == "needs_review"
    assert _finding([p_same_scale], 1).strength == Strength.WEAK

    # 4. Rotated copy with 100×/400× + higher magnification wording -> NEVER excused (stays MODERATE)
    doc_zoom = Document(
        path="zoom.pdf", format="pdf",
        blocks=[Block(text="Figure 2. White rectangle shows higher magnification (400× vs 100×) of the same sample.", page=3)],
    )
    p_rot = _pair(transform="rotated 90°", scale=2.0, matched_by="keypoints", changes=["rotated 90°", "rescaled ×2.0"])
    _annotate_captions(doc_zoom, [p_rot])
    assert p_rot["reuse_assessment"] == "needs_review"
    assert not p_rot.get("caption_note")
    f_rot = _finding([p_rot], 1)
    assert f_rot.strength == Strength.MODERATE
    assert f_rot.details["reuse_summary"]["all_allowed_reuse"] is False

    # 5. Unturned boxed zoom inset ("white rectangle") -> allowed_reuse + INFO
    p_box = _pair(scale=2.0, matched_by="keypoints", changes=["rescaled ×2.0", "partly overlapping"])
    _annotate_captions(doc_zoom, [p_box])
    assert p_box["reuse_assessment"] == "allowed_reuse"
    assert _finding([p_box], 1).strength == Strength.INFO

    # 6. Unexplained duplicate across different treatments -> needs_review + WEAK
    doc_diff = Document(
        path="diff.pdf", format="pdf",
        blocks=[Block(text="Figure 2. Transwell migration assays of Control, Drug A, and Drug B groups.", page=3)],
    )
    p_diff = _pair(scale=1.0, matched_by="whole panel")
    _annotate_captions(doc_diff, [p_diff])
    assert p_diff["reuse_assessment"] == "needs_review"
    assert _finding([p_diff], 1).strength == Strength.WEAK


def test_second_opinion_prompt_checks_allowed_vs_disallowed_reuse():
    assert "Allowed vs. disallowed image reuse" in OPINION_SYSTEM
    assert "different magnifications" in OPINION_SYSTEM
    assert "scale bars" in OPINION_SYSTEM
    assert "Rotated or mirrored" in OPINION_SYSTEM


def test_institutions_figure_legends_and_report_html_filters_and_magnifier(tmp_path):
    from integrity.dossier import _extract_figure_legends, _extract_jats_metadata
    from integrity.dossier_html import format_report_html

    # 1. JATS <aff> fallback (no <institution> child) + <fig> caption extraction
    xml_path = tmp_path / "article.xml"
    xml_path.write_text(
        """<article>
          <front><article-meta>
            <article-title>Test Oncology Study</article-title>
            <aff id="aff1"><label>1</label>Department of Oncology, Affiliation A, Boston, USA</aff>
          </article-meta></front>
          <body>
            <fig id="F2"><label>Figure 2</label><caption><p>Transwell migration of Control vs Drug X cells.</p></caption></fig>
          </body>
        </article>""",
        encoding="utf-8",
    )
    jm = _extract_jats_metadata(xml_path)
    assert "Affiliation A" in (jm.get("institutions") or "")

    legends = _extract_figure_legends(
        xml_path,
        xml_path,
        [{"category": "image_duplication", "location": {"page": 4, "figure": "Figure 2"}, "details": {}}],
    )
    assert len(legends) == 1
    assert legends[0]["label"] == "Figure 2"
    assert "Control vs Drug X" in legends[0]["text"]

    # 2. OpenAlex authorships institution extraction
    def fake_opener(url: str):
        decoded = urllib.parse.unquote(url)
        if "api.openalex.org/works" in decoded:
            return {
                "results": [{
                    "doi": "https://doi.org/10.1000/inst-test",
                    "cited_by_count": 12,
                    "primary_location": {"source": {"id": "https://openalex.org/S1", "issn_l": "1111-2222"}},
                    "authorships": [{"institutions": [{"display_name": "Affiliation B"}, {"display_name": "Affiliation C"}]}],
                }]
            }
        return {"results": []}

    mres = lookup_bibliometrics(["10.1000/inst-test"], opener=fake_opener, crossref_fallback=False)
    assert mres["10.1000/inst-test"]["institutions"] == ["Affiliation B", "Affiliation C"]

    # 3. REPORT.html: fixed filter buttons (no broken onclick="setCat("), magnifier loupe, institutions, figure legends
    html_out = format_report_html({
        "generated_at": "2026-12-12T00:00:00Z",
        "tool_version": "0.2.0",
        "counts": {"total_papers": 1, "total_findings": 1, "confirmed_findings": 1, "unreported_on_pubpeer": 1},
        "counts_by_category": {"image_duplication": 1},
        "issues": [{
            "slug": "PMC9999999",
            "title": "Test Oncology Study",
            "authors": "A. Author",
            "institutions": "Affiliation A",
            "journal": "Test J",
            "published_year": "2026",
            "priority": "high",
            "pubpeer_status": "unreported",
            "comparison_plates": ["crops/PMC9999999.png"],
            "figure_legends": legends,
            "findings": [{
                "category": "image_duplication",
                "status": "confirmed",
                "strength": "moderate",
                "title": "Duplicated panel",
                "operator": "Mirrored",
                "location_text": "Figure 2, p. 4",
                "evidence": "sim 0.96",
                "note": "Verified disallowed copy",
            }],
        }],
    })
    assert 'onclick="setCat("' not in html_out
    assert 'data-cat="image_duplication"' in html_out
    assert 'id="magLoupe"' in html_out
    assert "Affiliation A" in html_out
    assert "Verify Allowed vs. Disallowed Reuse" in html_out
    assert "Control vs Drug X" in html_out

