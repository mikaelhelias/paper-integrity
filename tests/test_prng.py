# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for PRNG / synthetic-data detection across PDF vectors, tables, JATS, and .xlsx/.csv Source Data."""
from __future__ import annotations

import random
import zipfile
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from integrity.check import check_file
from integrity.detectors import prng
from integrity.harvest import pmc
from integrity.parse import ParseError, detect_format, load_document
from integrity.review.export import export_markdown
from integrity.ruleset import load_rules


def _by_cat(report: dict, cat: str) -> list[dict]:
    return [f for f in report["findings"] if f["category"] == cat]


def _make_xlsx(path: Path, sheets: dict[str, list[list[object]]]) -> Path:
    """Create a minimal valid OOXML .xlsx file using Python stdlib only."""
    shared: list[str] = []
    shared_idx: dict[str, int] = {}

    def _s_idx(val: str) -> int:
        if val not in shared_idx:
            shared_idx[val] = len(shared)
            shared.append(val)
        return shared_idx[val]

    def _col(idx: int) -> str:
        out: list[str] = []
        n = idx + 1
        while n > 0:
            n, r = divmod(n - 1, 26)
            out.append(chr(ord("A") + r))
        return "".join(reversed(out))

    sheet_xmls: list[tuple[str, str, str]] = []
    for s_i, (sname, rows) in enumerate(sheets.items(), start=1):
        row_xml_parts: list[str] = []
        for r_i, row in enumerate(rows, start=1):
            cells_xml: list[str] = []
            for c_i, val in enumerate(row):
                if val is None or val == "":
                    continue
                ref = f"{_col(c_i)}{r_i}"
                if isinstance(val, (int, float)):
                    cells_xml.append(f'<c r="{ref}"><v>{val}</v></c>')
                else:
                    si = _s_idx(str(val))
                    cells_xml.append(f'<c r="{ref}" t="s"><v>{si}</v></c>')
            row_xml_parts.append(f'<row r="{r_i}">{"".join(cells_xml)}</row>')
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<sheetData>{"".join(row_xml_parts)}</sheetData>'
            "</worksheet>"
        )
        sheet_xmls.append((sname, f"worksheets/sheet{s_i}.xml", xml))

    wb_sheets = "".join(
        f'<sheet name="{sname}" sheetId="{i}" r:id="rId{i}"/>'
        for i, (sname, _, _) in enumerate(sheet_xmls, start=1)
    )
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f"<sheets>{wb_sheets}</sheets></workbook>"
    )
    rels_items = "".join(
        f'<Relationship Id="rId{i}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        f'Target="{target}"/>'
        for i, (_, target, _) in enumerate(sheet_xmls, start=1)
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{rels_items}</Relationships>"
    )
    sst_items = "".join(f"<si><t>{s}</t></si>" for s in shared)
    sst_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"{sst_items}</sst>"
    )

    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        zf.writestr("xl/sharedStrings.xml", sst_xml)
        for _, target, xml in sheet_xmls:
            zf.writestr(f"xl/{target}", xml)
    return path


def test_r_mt19937_exact_reference_values():
    """Verify bit-exact match against R `set.seed(42); runif(5)` and `rnorm(5)`."""
    u = prng._r_mt19937_runif(42, 10)
    expected_runif = [0.9148060, 0.9370754, 0.2861395, 0.8304476, 0.6417455]
    assert np.allclose(u[:5], expected_runif, atol=1e-6)

    rn = prng._r_mt19937_rnorm_from_unif(u, 5)
    expected_rnorm = [1.3709584, -0.5646982, 0.3631284, 0.6328626, 0.4042683]
    assert np.allclose(rn, expected_rnorm, atol=1e-6)


def test_pdf_vector_line_plot_numpy_seed42(tmp_path):
    """A vector line plot of scaled `np.random.RandomState(42).randn()` is flagged as strong."""
    pdf_path = tmp_path / "line_seed42.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page(width=600, height=800)
    page.insert_text((60, 80), "Measured serum biomarker concentration across 25 clinical patients.", fontsize=11)

    vals = 14.2 + 3.7 * np.random.RandomState(42).randn(25)
    pts = [pymupdf.Point(80.0 + i * 16.0, 360.0 - float(v) * 8.0) for i, v in enumerate(vals)]
    shape = page.new_shape()
    shape.draw_polyline(pts)
    shape.finish(color=(0.1, 0.3, 0.8), width=1.2)
    shape.commit()
    pdf.save(pdf_path)
    pdf.close()

    report = check_file(pdf_path, load_rules(), tools=["prng-data"])
    hits = _by_cat(report, "prng_generated_data")
    assert len(hits) == 1
    hit = hits[0]
    assert hit["strength"] == "strong"
    assert hit["details"]["generator"] == "numpy_mt19937_randn"
    assert hit["details"]["seed"] == 42
    assert hit["details"]["offset"] == 0
    assert abs(hit["details"]["correlation"]) > 0.9999
    assert report["priority"] == "high"
    assert any(c["name"] == "fabrication" for c in report["clusters"])


def test_pdf_vector_scatter_2d_pcg64_and_offset(tmp_path):
    """2D scatter markers drawn from `default_rng(7).standard_normal()` (X at 0, Y at offset 20) corroborate."""
    pdf_path = tmp_path / "scatter_pcg64.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page(width=600, height=800)
    page.insert_text((60, 70), "Experimental fluorescence intensity vs cell area (n=20).", fontsize=11)

    rng = np.random.default_rng(7)
    xs = rng.standard_normal(20)
    ys = rng.standard_normal(20)
    for x, y in zip(xs, ys):
        cx = 260.0 + float(x) * 45.0
        cy = 340.0 - float(y) * 45.0
        page.draw_circle(pymupdf.Point(cx, cy), 2.5, color=(0.0, 0.0, 0.0), fill=(0.2, 0.5, 0.9))
    pdf.save(pdf_path)
    pdf.close()

    report = check_file(pdf_path, load_rules(), tools=["prng-data"])
    hits = _by_cat(report, "prng_generated_data")
    assert hits
    assert any(
        h["details"]["generator"] == "numpy_pcg64_normal"
        and h["details"]["seed"] == 7
        and h["details"]["paired_corroborated"] is True
        for h in hits
    )
    assert any(h["details"]["offset"] == 20 for h in hits)


def test_pdf_vector_bar_chart_r_runif(tmp_path):
    """A vertical bar chart whose heights come from `R set.seed(42); runif(15)` is detected."""
    pdf_path = tmp_path / "bars_r.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page(width=600, height=800)
    page.insert_text((60, 70), "Relative expression across 15 patient biopsies.", fontsize=11)

    vals = prng._r_mt19937_runif(42, 15)
    baseline = 420.0
    for i, v in enumerate(vals):
        x0 = 80.0 + i * 24.0
        h = 20.0 + v * 150.0
        page.draw_rect(pymupdf.Rect(x0, baseline - h, x0 + 16.0, baseline), fill=(0.2, 0.6, 0.4))
    pdf.save(pdf_path)
    pdf.close()

    report = check_file(pdf_path, load_rules(), tools=["prng-data"])
    hits = _by_cat(report, "prng_generated_data")
    assert hits
    assert hits[0]["details"]["generator"] == "r_mt19937_runif"
    assert hits[0]["details"]["seed"] == 42


def test_pdf_random_walk_cumsum_detection(tmp_path):
    """A cumulative random walk (`np.cumsum(randn)`) is caught via first-differences."""
    pdf_path = tmp_path / "walk.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page(width=600, height=800)
    page.insert_text((60, 70), "Longitudinal blood pressure drift over 20 visits.", fontsize=11)

    walk = 120.0 + np.cumsum(np.random.RandomState(123).randn(20))
    pts = [pymupdf.Point(70.0 + i * 20.0, 500.0 - float(v) * 2.0) for i, v in enumerate(walk)]
    shape = page.new_shape()
    shape.draw_polyline(pts)
    shape.finish(color=(0.8, 0.2, 0.2), width=1.0)
    shape.commit()
    pdf.save(pdf_path)
    pdf.close()

    report = check_file(pdf_path, load_rules(), tools=["prng-data"])
    hits = _by_cat(report, "prng_generated_data")
    assert hits
    assert hits[0]["details"]["generator"] == "numpy_mt19937_randn"
    assert hits[0]["details"]["seed"] == 123
    assert hits[0]["details"]["mode"] == "diff"


def test_sorted_prng_series_detection(tmp_path):
    """A sorted PRNG curve (`np.sort(np.random.RandomState(42).rand(25))`) is caught via sorted-spacing matching."""
    vals = np.sort(np.random.RandomState(42).rand(25)) * 10.0 + 1.0
    csv_path = tmp_path / "sorted_cdf.csv"
    lines = ["rank,value"] + [f"S{i + 1},{v:.6f}" for i, v in enumerate(vals)]
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    report = check_file(csv_path, load_rules(), tools=["prng-data"])
    hits = _by_cat(report, "prng_generated_data")
    assert len(hits) == 1
    assert hits[0]["details"]["generator"] == "numpy_mt19937_rand"
    assert hits[0]["details"]["seed"] == 42
    assert hits[0]["details"]["mode"] == "sorted"


def test_strip_plot_x_jitter_is_not_flagged(tmp_path):
    """Legitimate strip-plot X-axis jitter (`seed=42`) with real Y data must not trigger a flag."""
    pdf_path = tmp_path / "jitter.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page(width=600, height=800)
    page.insert_text((60, 70), "Group comparison of measured optical density.", fontsize=11)

    # X is PRNG seed 42 jitter around 2 categorical columns; Y is non-bank real data
    jx = np.random.RandomState(42).randn(24) * 3.0
    real_y = np.random.RandomState(987654321).randn(24) * 45.0 + 320.0
    for i in range(24):
        col_x = 180.0 if i < 12 else 360.0
        page.draw_circle(pymupdf.Point(col_x + float(jx[i]), float(real_y[i])), 2.5, fill=(0.2, 0.2, 0.2))
    pdf.save(pdf_path)
    pdf.close()

    report = check_file(pdf_path, load_rules(), tools=["prng-data"])
    assert not _by_cat(report, "prng_generated_data")
    assert report["priority"] == "none"


def test_simulation_disclosure_downgrades_to_info(tmp_path):
    """A figure explicitly described as simulated on the same page is downgraded to INFO."""
    pdf_path = tmp_path / "simulated.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page(width=600, height=800)
    page.insert_text(
        (60, 80),
        "Figure 1. Simulated benchmark trajectory generated with a random number generator (seed 42).",
        fontsize=11,
    )
    vals = np.random.RandomState(42).randn(20)
    pts = [pymupdf.Point(80.0 + i * 18.0, 350.0 - float(v) * 35.0) for i, v in enumerate(vals)]
    shape = page.new_shape()
    shape.draw_polyline(pts)
    shape.finish(color=(0.0, 0.0, 0.0), width=1.0)
    shape.commit()
    pdf.save(pdf_path)
    pdf.close()

    report = check_file(pdf_path, load_rules(), tools=["prng-data"])
    hits = _by_cat(report, "prng_generated_data")
    assert len(hits) == 1
    assert hits[0]["strength"] == "info"
    assert hits[0]["details"]["simulation_disclosed"] == "local"
    assert report["priority"] == "none"


def test_clean_curves_and_non_bank_data_produce_zero_false_positives(tmp_path):
    """Smooth mathematical curves and unseeded/high-seed random data do not trigger false alarms."""
    pdf_path = tmp_path / "clean.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page(width=600, height=800)
    page.insert_text((60, 70), "Calibration curve and empirical measurements.", fontsize=11)

    # Smooth sine curve (monotonic + oscillatory)
    pts1 = [pymupdf.Point(60.0 + i * 12.0, 260.0 - 50.0 * float(np.sin(i * 0.3))) for i in range(30)]
    s1 = page.new_shape()
    s1.draw_polyline(pts1)
    s1.finish(color=(0.1, 0.1, 0.8), width=1.0)
    s1.commit()

    # Smooth sorted sigmoid (monotonic negative control for sorted matcher)
    xs_sig = np.linspace(-4, 4, 25)
    ys_sig = 1.0 / (1.0 + np.exp(-xs_sig))
    pts2 = [pymupdf.Point(60.0 + i * 14.0, 480.0 - float(y) * 120.0) for i, y in enumerate(ys_sig)]
    s2 = page.new_shape()
    s2.draw_polyline(pts2)
    s2.finish(color=(0.8, 0.1, 0.1), width=1.0)
    s2.commit()

    # Empirical/high-seed measurements
    emp = np.random.RandomState(7654321).randn(30)
    pts3 = [pymupdf.Point(60.0 + i * 12.0, 660.0 - float(v) * 25.0) for i, v in enumerate(emp)]
    s3 = page.new_shape()
    s3.draw_polyline(pts3)
    s3.finish(color=(0.1, 0.6, 0.1), width=1.0)
    s3.commit()

    pdf.save(pdf_path)
    pdf.close()

    report = check_file(pdf_path, load_rules(), tools=["prng-data"])
    assert not _by_cat(report, "prng_generated_data")


def test_xlsx_source_data_detection_and_xxe_guard(tmp_path):
    """OOXML .xlsx Source Data is parsed with stdlib only, detects Python gauss(seed=42), and rejects XXE."""
    pr = random.Random(42)
    fake_col = [round(50.0 + 5.0 * pr.gauss(0.0, 1.0), 4) for _ in range(18)]
    clean_col = [round(float(v), 4) for v in np.random.RandomState(999111).randn(18)]
    rows: list[list[object]] = [["SampleID", "Measured_Control", "Measured_Treated"]]
    for i in range(18):
        rows.append([f"P{i + 1}", clean_col[i], fake_col[i]])

    xlsx = _make_xlsx(tmp_path / "Source_Data_Fig2.xlsx", {"Fig2a": rows})
    assert detect_format(xlsx) == "spreadsheet"

    report = check_file(xlsx, load_rules())
    assert report["file"]["format"] == "spreadsheet"
    assert report["tools"]["prng-data"]["status"] == "ok"
    assert report["tools"]["tortured-phrases"]["status"] == "not run"
    hits = _by_cat(report, "prng_generated_data")
    assert len(hits) == 1
    assert hits[0]["details"]["generator"] == "python_random_gauss"
    assert hits[0]["details"]["seed"] == 42
    assert "Measured_Treated" in (hits[0]["details"]["series_source"] or "")

    # Markdown export formats PRNG match details cleanly
    paper_rec = {
        "report": {
            **report,
            "findings": [{**hits[0], "verdict": {"verdict": "confirmed", "note": "Matches Python random.gauss(seed=42)"}}],
        }
    }
    md = export_markdown(paper_rec)
    assert "PRNG match:" in md and "Python random.Random(42).gauss" in md

    # XXE entity declaration guard
    bad_xlsx = tmp_path / "xxe.xlsx"
    with zipfile.ZipFile(bad_xlsx, "w") as zf:
        zf.writestr("xl/workbook.xml", '<!DOCTYPE x [<!ENTITY a "b">]><workbook/>')
    with pytest.raises(ParseError, match="entity declarations"):
        load_document(bad_xlsx)


def test_csv_matlab_default_rand_detection(tmp_path):
    """A CSV file containing MATLAB `rng('default')` (`seed=5489`) `rand` outputs is detected."""
    vals = np.random.RandomState(5489).rand(16) * 100.0
    csv_path = tmp_path / "source_data.csv"
    lines = ["replicate,absorbance"] + [f"R{i + 1},{v:.5f}" for i, v in enumerate(vals)]
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    assert detect_format(csv_path) == "spreadsheet"
    report = check_file(csv_path, load_rules(), tools=["prng-data"])
    hits = _by_cat(report, "prng_generated_data")
    assert len(hits) == 1
    assert hits[0]["details"]["generator"] == "numpy_mt19937_rand"
    assert hits[0]["details"]["seed"] == 5489
    assert "MATLAB rng('default')" in hits[0]["details"]["generator_label"]


def test_jats_table_r_rnorm_detection(tmp_path):
    """Numeric columns inside a JATS XML `<table>` matching `R set.seed(0); rnorm()` are detected."""
    u = prng._r_mt19937_runif(0, 32)
    rn = prng._r_mt19937_rnorm_from_unif(u, 16)
    trs = "".join(f"<tr><td>S{i + 1}</td><td>{10.0 + 2.5 * v:.5f}</td></tr>" for i, v in enumerate(rn))
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<article><front><article-meta><title-group><article-title>Clinical Biomarker Study</article-title>"
        "</title-group></article-meta></front>"
        f"<body><sec><title>Results</title><table-wrap><table><tbody>{trs}</tbody></table></table-wrap></sec></body>"
        "</article>"
    )
    xml_path = tmp_path / "article.xml"
    xml_path.write_text(xml, encoding="utf-8")

    report = check_file(xml_path, load_rules(), tools=["prng-data"])
    hits = _by_cat(report, "prng_generated_data")
    assert len(hits) == 1
    assert hits[0]["details"]["generator"] == "r_mt19937_rnorm"
    assert hits[0]["details"]["seed"] == 0


def test_pmc_supplement_suffixes_include_spreadsheets():
    """PMC harvester includes .xlsx, .csv, and .tsv Source Data files in supplement suffixes."""
    for ext in (".pdf", ".docx", ".xlsx", ".csv", ".tsv"):
        assert ext in pmc._SUPP_SUFFIXES


def test_pdf_linear_detrended_noise_and_caption_linkage(tmp_path):
    """A trend + PRNG noise curve (`y = m*x + b + sigma*randn`) is caught via linear detrending
    and linked to its nearest PDF figure caption + inline overlay preview."""
    pdf_path = tmp_path / "detrended.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page(width=600, height=800)

    xs = np.linspace(0.0, 10.0, 25)
    ys = 2.5 * xs + 10.0 + 0.8 * np.random.RandomState(42).randn(25)
    pts = [pymupdf.Point(80.0 + float(x) * 32.0, 320.0 - float(y) * 5.0) for x, y in zip(xs, ys)]
    shape = page.new_shape()
    shape.draw_polyline(pts)
    shape.finish(color=(0.1, 0.2, 0.7), width=1.2)
    shape.commit()
    page.insert_textbox(
        pymupdf.Rect(70, 330, 500, 370),
        "Figure 2. Dose-response curve measured across clinical patient cohort.",
        fontsize=9,
    )
    pdf.save(pdf_path)
    pdf.close()

    report = check_file(pdf_path, load_rules(), tools=["prng-data"])
    hits = _by_cat(report, "prng_generated_data")
    assert len(hits) == 1
    hit = hits[0]
    assert hit["details"]["mode"] == "detrended"
    assert hit["details"]["generator"] == "numpy_mt19937_randn"
    assert hit["details"]["seed"] == 42
    assert hit["location"]["figure"] == "Figure 2"
    ps = hit["details"]["plot_series"]
    assert len(ps["observed"]) == 25 and len(ps["fitted"]) == 25


def test_lognormal_and_exponential_and_arbitrary_offset(tmp_path):
    """Verify lognormal (`mode='log'`), exponential (`seed=3407`), and arbitrary sliding offset (`offset=37`)."""
    # 1. Lognormal
    log_vals = np.random.RandomState(7).lognormal(mean=2.0, sigma=0.5, size=18)
    csv_log = tmp_path / "lognormal.csv"
    csv_log.write_text(
        "sample,conc\n" + "\n".join(f"S{i + 1},{v:.6f}" for i, v in enumerate(log_vals)) + "\n",
        encoding="utf-8",
    )
    rep_log = check_file(csv_log, load_rules(), tools=["prng-data"])
    hits_log = _by_cat(rep_log, "prng_generated_data")
    assert len(hits_log) == 1
    assert hits_log[0]["details"]["mode"] == "log"
    assert hits_log[0]["details"]["generator"] == "numpy_mt19937_randn"
    assert hits_log[0]["details"]["seed"] == 7

    # 2. Exponential with famous ML seed 3407
    exp_vals = np.random.default_rng(3407).exponential(scale=4.5, size=16)
    csv_exp = tmp_path / "exponential.csv"
    csv_exp.write_text(
        "id,survival_days\n" + "\n".join(f"P{i + 1},{v:.6f}" for i, v in enumerate(exp_vals)) + "\n",
        encoding="utf-8",
    )
    rep_exp = check_file(csv_exp, load_rules(), tools=["prng-data"])
    hits_exp = _by_cat(rep_exp, "prng_generated_data")
    assert len(hits_exp) == 1
    assert hits_exp[0]["details"]["generator"] == "numpy_pcg64_exponential"
    assert hits_exp[0]["details"]["seed"] == 3407

    # 3. Arbitrary non-round sliding offset (offset=37) on seed 42
    arb_vals = 5.0 + 2.0 * np.random.RandomState(42).randn(60)[37:55]
    csv_off = tmp_path / "offset37.csv"
    csv_off.write_text(
        "id,reading\n" + "\n".join(f"R{i + 1},{v:.6f}" for i, v in enumerate(arb_vals)) + "\n",
        encoding="utf-8",
    )
    rep_off = check_file(csv_off, load_rules(), tools=["prng-data"])
    hits_off = _by_cat(rep_off, "prng_generated_data")
    assert len(hits_off) == 1
    assert hits_off[0]["details"]["generator"] == "numpy_mt19937_randn"
    assert hits_off[0]["details"]["seed"] == 42
    assert hits_off[0]["details"]["offset"] == 37


def test_pdf_compound_batched_scatter_markers(tmp_path):
    """Scatter markers packed into a single compound PDF drawing path are split and detected."""
    pdf_path = tmp_path / "compound_scatter.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page(width=600, height=800)
    page.insert_text((60, 70), "Single-cell expression intensity measurements.", fontsize=11)

    vals = np.random.RandomState(517).randn(20)  # also tests expanded 0..1000 seed bank
    shape = page.new_shape()
    for i, v in enumerate(vals):
        cx = 90.0 + i * 20.0
        cy = 340.0 - float(v) * 40.0
        shape.draw_rect(pymupdf.Rect(cx - 2.0, cy - 2.0, cx + 2.0, cy + 2.0))
    shape.finish(color=(0.0, 0.0, 0.0), fill=(0.2, 0.4, 0.8))
    shape.commit()
    pdf.save(pdf_path)
    pdf.close()

    report = check_file(pdf_path, load_rules(), tools=["prng-data"])
    hits = _by_cat(report, "prng_generated_data")
    assert hits
    assert hits[0]["details"]["generator"] == "numpy_mt19937_randn"
    assert hits[0]["details"]["seed"] == 517


def test_latex_embedded_svg_and_pdf_vector_figures(tmp_path):
    """LaTeX source folders with standalone .svg and .pdf figures feed vector series to `prng-data`."""
    src_dir = tmp_path / "arxiv_paper"
    src_dir.mkdir()
    (src_dir / "main.tex").write_text(
        "\\documentclass{article}\n\\begin{document}\n"
        "\\title{Empirical Biomarker Assays}\n"
        "We report experimental outcomes in \\includegraphics{fig_svg.svg} and \\includegraphics{fig_pdf.pdf}.\n"
        "\\end{document}\n",
        encoding="utf-8",
    )

    # Embedded SVG polyline from seed 517
    svg_vals = np.random.RandomState(517).randn(20)
    svg_pts = " ".join(f"{40.0 + i * 15.0:.2f},{200.0 - float(v) * 30.0:.2f}" for i, v in enumerate(svg_vals))
    (src_dir / "fig_svg.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="400" height="300">'
        f'<polyline points="{svg_pts}" fill="none" stroke="black"/></svg>',
        encoding="utf-8",
    )

    # Embedded standalone PDF figure from PCG64 seed 42
    fig_pdf = pymupdf.open()
    pg = fig_pdf.new_page(width=400, height=300)
    pdf_vals = np.random.default_rng(42).random(20)
    sh = pg.new_shape()
    sh.draw_polyline([pymupdf.Point(30.0 + i * 16.0, 250.0 - float(v) * 180.0) for i, v in enumerate(pdf_vals)])
    sh.finish(color=(0.0, 0.0, 0.0), width=1.0)
    sh.commit()
    fig_pdf.save(src_dir / "fig_pdf.pdf")
    fig_pdf.close()

    report = check_file(src_dir, load_rules(), tools=["prng-data"])
    hits = _by_cat(report, "prng_generated_data")
    gens = {(h["details"]["generator"], h["details"]["seed"]) for h in hits}
    assert ("numpy_mt19937_randn", 517) in gens
    assert ("numpy_pcg64_uniform", 42) in gens


def test_matlab_ziggurat_randn_exact_reference_and_detection(tmp_path):
    """Verify bit-exact MATLAB `rng('default')` / `rng(1)` Ziggurat `randn` and end-to-end PDF detection."""
    expected_default_25 = [
        0.5377, 1.8339, -2.2588, 0.8622, 0.3188,
        -1.3077, -0.4336, 0.3426, 3.5784, 2.7694,
        -1.3499, 3.0349, 0.7254, -0.0631, 0.7147,
        -0.2050, -0.1241, 1.4897, 1.4090, 1.4172,
        0.6715, -1.2075, 0.7172, 1.6302, 0.4889,
    ]
    got_default = prng._matlab_mt19937_randn(5489, 25)
    assert np.allclose(np.round(got_default, 4), expected_default_25, atol=1e-4)

    got_seed1 = prng._matlab_mt19937_randn(1, 5)
    assert np.allclose(np.round(got_seed1, 4), [-0.6490, 1.1812, -0.7585, -1.1096, -0.8456], atol=1e-4)

    # End-to-end PDF vector line plot with MATLAB rng('default'); randn(1, 20)
    pdf_path = tmp_path / "matlab_randn_default.pdf"
    pdf = pymupdf.open()
    page = pdf.new_page(width=600, height=800)
    page.insert_text((60, 70), "Measured accelerometer vibration traces from 20 field trials.", fontsize=11)
    pts = [pymupdf.Point(70.0 + i * 20.0, 360.0 - float(v) * 40.0) for i, v in enumerate(got_default[:20])]
    shape = page.new_shape()
    shape.draw_polyline(pts)
    shape.finish(color=(0.1, 0.2, 0.6), width=1.2)
    shape.commit()
    pdf.save(pdf_path)
    pdf.close()

    report = check_file(pdf_path, load_rules(), tools=["prng-data"])
    hits = _by_cat(report, "prng_generated_data")
    assert len(hits) == 1
    assert hits[0]["strength"] == "strong"
    assert hits[0]["details"]["generator"] == "matlab_mt19937_randn"
    assert hits[0]["details"]["seed"] == 5489
    assert "MATLAB rng('default')" in hits[0]["details"]["generator_label"]


def test_pytorch_cpu_rand_and_randn_detection(tmp_path):
    """Verify bit-exact PyTorch CPU `torch.manual_seed(42)` `rand`/`randn` and end-to-end detection."""
    u32 = np.random.RandomState(42).randint(0, 1 << 32, size=64, dtype=np.uint32)
    pt_rand = prng._pytorch_mt19937_rand_from_u32(u32, 32)
    assert np.allclose(pt_rand[:3], [0.882269, 0.915004, 0.382864], atol=1e-5)

    pt_randn = prng._pytorch_mt19937_randn_from_u(pt_rand)
    assert np.allclose(
        np.round(pt_randn[:9], 4),
        [1.9269, 1.4873, 0.9007, -2.1055, 0.6784, -1.2345, -0.0431, -1.6047, -0.7521],
        atol=1e-4,
    )

    csv_path = tmp_path / "pytorch_source_data.csv"
    rows = ["sample,torch_rand_col,torch_randn_col"] + [
        f"S{i + 1},{5.0 + 10.0 * pt_rand[i]:.6f},{100.0 + 15.0 * pt_randn[i]:.6f}" for i in range(32)
    ]
    csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    report = check_file(csv_path, load_rules(), tools=["prng-data"])
    hits = _by_cat(report, "prng_generated_data")
    gens = {(h["details"]["generator"], h["details"]["seed"]) for h in hits}
    assert ("pytorch_mt19937_rand", 42) in gens
    assert ("pytorch_mt19937_randn", 42) in gens


def test_expanded_r_seeds_above_200(tmp_path):
    """Vectorized R MT19937 bank covers seeds above 200 (e.g. `set.seed(517); rnorm(20)`)."""
    u = prng._r_mt19937_runif(517, 40)
    rn = prng._r_mt19937_rnorm_from_unif(u, 20)
    csv_path = tmp_path / "r_seed517.csv"
    csv_path.write_text(
        "id,expression\n" + "\n".join(f"G{i + 1},{50.0 + 8.0 * v:.6f}" for i, v in enumerate(rn)) + "\n",
        encoding="utf-8",
    )

    report = check_file(csv_path, load_rules(), tools=["prng-data"])
    hits = _by_cat(report, "prng_generated_data")
    assert len(hits) == 1
    assert hits[0]["details"]["generator"] == "r_mt19937_rnorm"
    assert hits[0]["details"]["seed"] == 517


