# SPDX-License-Identifier: AGPL-3.0-or-later
"""The title and DOI read from a PDF, and what an exported evidence file says and shows."""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pymupdf
import pytest

from integrity.check import check_file
from integrity.links import identifiers, printed_dois
from integrity.parse import load_document
from integrity.parse.pdf import title_of
from integrity.review.export import export_bundle, export_markdown
from integrity.store import Store, finding_key
from test_images import composite, png, texture

TITLE = "Knockdown of GENE1 suppresses the growth of colon cancer cells"


def first_page(path, meta=None, *, masthead="", title=TITLE, lines=(), xmp=""):
    pdf = pymupdf.open()
    pdf.set_metadata(meta or {})
    if xmp:
        pdf.set_xml_metadata(xmp)
    page = pdf.new_page()
    if masthead:
        page.insert_text((72, 60), masthead, fontsize=26)
    page.insert_text((72, 100), title[:40], fontsize=16)
    page.insert_text((72, 120), title[40:], fontsize=16)
    page.insert_text((72, 145), "Author A, Author B, Author C, Author D, Author E", fontsize=12)
    for i, text in enumerate(lines):
        page.insert_text((72, 180 + 30 * i), text, fontsize=9)
    pdf.save(path)
    pdf.close()
    return path


@pytest.mark.parametrize("field", [
    "Optical measurements of mineral solutions in glass tubes",  # the layout's earlier article
    "PUB_A_100001 1..12", "TX_1~ABS:AT/TX_2~ABS:AT", "Example Publisher", "",
])
def test_title_not_printed_on_the_first_page_is_not_used(tmp_path, field):
    path = first_page(tmp_path / "a.pdf", {"title": field}, masthead="Journal of Cells")
    assert load_document(path).title == TITLE
    with pymupdf.open(path) as pdf:
        assert title_of(pdf) == TITLE


def test_title_field_printed_on_the_page_is_kept(tmp_path):
    field = "Knockdown of GENE1 suppresses the growth of <i>colon</i> cancer cells"
    path = first_page(tmp_path / "a.pdf", {"title": field}, masthead="A very large heading of a special issue")
    assert load_document(path).title == field


def test_title_field_is_used_when_the_page_has_no_text(tmp_path):
    pdf = pymupdf.open()
    pdf.set_metadata({"title": "Effects of light on the growth of maize"})
    pdf.new_page()
    pdf.save(tmp_path / "scan.pdf")
    assert load_document(tmp_path / "scan.pdf").title == "Effects of light on the growth of maize"


@pytest.mark.parametrize("text, expected", [
    ("Reporting Checklist: available at https://jex.example.com/article/view/10.1000/jex-22-723/rc", ["10.1000/jex-22-723"]),
    ("e185269. https://doi.org/10.1000/jex. insight.185269.", ["10.1000/jex.insight.185269"]),
    ("Commentary: https://doi.org/10.1000/JEX181798\nhttps://doi.org/10.1000/JEX176355.", ["10.1000/JEX176355"]),
    ("https://doi.org/10.1000/cells\nCells 2022, 11, 3893. https://doi.org/10.1000/cells11233893", ["10.1000/cells11233893"]),
    ("DOI: 10.1000/10.1000/ol.2024.14411", ["10.1000/ol.2024.14411"]),
    ("https://doi.org/10.1000/ j.ex.2023.108729", ["10.1000/j.ex.2023.108729"]),
    ("doi: 10.1000/S0140-6736(05)12345-6).", ["10.1000/S0140-6736(05)12345-6"]),
    ("PMCID: PMC1234567 doi: 10.1000/pub.103762 This article", []),
    ("DOI: 10.1000/182 in 2024", ["10.1000/182"]),
])
def test_printed_dois(text, expected):
    assert printed_dois(text) == expected


def test_doi_in_the_metadata_decides_between_printed_ones(tmp_path):
    xmp = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
           '<rdf:Description xmlns:prism="http://prismstandard.org/namespaces/basic/2.0/">'
           '<prism:doi>10.1000/own.2</prism:doi></rdf:Description></rdf:RDF></x:xmpmeta>')
    both = first_page(tmp_path / "a.pdf", xmp=xmp, lines=["See https://doi.org/10.1000/cited.1", "https://doi.org/10.1000/own.2"])
    assert identifiers(load_document(both))["doi"] == "10.1000/own.2"
    other = first_page(tmp_path / "b.pdf", xmp=xmp, lines=["https://doi.org/10.1000/printed.3"])
    assert identifiers(load_document(other))["doi"] == "10.1000/printed.3"
    none = first_page(tmp_path / "c.pdf", xmp=xmp)
    assert identifiers(load_document(none))["doi"] == "10.1000/own.2"


def shared_image_paper(path, title, panels, page_no):
    pdf = pymupdf.open()
    pdf.set_metadata({"title": title})
    for n in range(1, 5):
        pdf.new_page().insert_text((72, 60), title if n == 1 else f"Page {n}", fontsize=14)
    fig = composite(panels)
    pdf[page_no - 1].insert_image(pymupdf.Rect(72, 100, 72 + fig.shape[1] * 0.6, 100 + fig.shape[0] * 0.6), stream=png(fig))
    pdf.save(path)
    pdf.close()
    return path


def test_export_shows_only_the_pages_of_the_paper_itself(tmp_path):
    shared, other = texture(21), texture(22)
    with Store(tmp_path / "review.sqlite") as store:
        store.add_report(check_file(
            shared_image_paper(tmp_path / "a.pdf", "Growth of lung cells in the dark", [shared, other], 2), collection=store))
        second = store.add_report(check_file(
            shared_image_paper(tmp_path / "b.pdf", "Growth of liver cells in the light", [texture(23), np.rot90(shared)], 3), collection=store))
        found = [f for f in store.paper(second)["report"]["findings"] if f["category"] == "image_reuse_across_papers"]
        assert len(found) == 1
        store.set_verdict(second, finding_key(found[0]), "confirmed")
        record = store.paper(second)

    with zipfile.ZipFile(io.BytesIO(export_bundle(record))) as zf:
        pictures = [n for n in zf.namelist() if n.endswith(".png")]
        text = zf.read("report.md").decode("utf-8")
    assert pictures == ["images/finding_01_page_3_marked.png"]  # page 2 is the other paper's
    assert "**Other paper:** Growth of lung cells in the dark: " in text
    assert "page 3 here" in text and "page 2 there" in text


def test_export_does_not_say_who_set_the_verdict():
    record = {"id": 1, "path": "p.pdf", "report": {"file": {"path": "p.pdf"}, "paper": {"title": "T"}, "findings": []}}
    text = export_markdown(record, include=("confirmed", "false_positive"))
    assert "by a person" not in text
    assert "identified by automated screening" in text and "(confirmed, false positive)" in text


def test_long_legends_and_funder_names(tmp_path):
    from integrity.dossier import _extract_jats_fig_captions, _extract_jats_metadata
    long = "Growth of the cells. " + "(A) One more panel of the figure. " * 80 + "The end."
    xml = tmp_path / "article.xml"
    xml.write_text(
        "<article><front><article-meta><funding-group>"
        "<award-group><funding-source><institution-wrap><institution>Funder A</institution>"
        "<institution-id>http://dx.doi.org/10.13039/000000000000</institution-id></institution-wrap></funding-source></award-group>"
        "<award-group><funding-source>Funder A10.13039/000000000000</funding-source></award-group>"
        "<award-group><funding-source>Funder B</funding-source></award-group>"
        "</funding-group><aff><label>1</label><institution-wrap><institution-id>grid.1.2</institution-id></institution-wrap>"
        "Affiliation A, Sampletown, France</aff></article-meta></front><body>"
        f"<fig><label>Figure 1</label><caption><p>{long}</p></caption></fig>"
        "<fig-group><label>Figure 2</label><caption><p>Migration of the cells.</p></caption><fig><graphic/></fig></fig-group>"
        "</body></article>", encoding="utf-8")
    caps = {label: text for label, text in _extract_jats_fig_captions(xml).values()}
    assert caps == {"Figure 1": long, "Figure 2": "Migration of the cells."}
    meta = _extract_jats_metadata(xml)
    assert meta["funders"] == "Funder A; Funder B" and meta["funder_count"] == 2
    assert meta["institutions"] == "Affiliation A, Sampletown, France"
