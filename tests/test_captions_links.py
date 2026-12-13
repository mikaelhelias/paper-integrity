# SPDX-License-Identifier: AGPL-3.0-or-later
"""Figure labels from captions, links to papers, and the figure view of the review screen."""
from __future__ import annotations

import pymupdf

from integrity.images.captions import figure_label
from integrity.links import paper_link
from integrity.model import Location


def _page_with_captions(path):
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 80), "Results are shown in Figure 2A and B, which also", fontsize=9)
    page.draw_rect(pymupdf.Rect(72, 100, 300, 250), color=None, fill=(0.5, 0.5, 0.5))
    page.insert_textbox(pymupdf.Rect(72, 255, 300, 290), "Figure 3. Compound A reduces cell viability.", fontsize=9)
    page.draw_rect(pymupdf.Rect(320, 100, 540, 250), color=None, fill=(0.4, 0.4, 0.4))
    page.insert_textbox(pymupdf.Rect(320, 255, 540, 290), "Fig. 4 | Western blots of the controls.", fontsize=9)
    page.draw_rect(pymupdf.Rect(72, 400, 300, 550), color=None, fill=(0.3, 0.3, 0.3))
    page.insert_text((72, 565), "Fig.5. Combination therapy", fontsize=9)  # label and number as one word
    pdf.save(path)
    pdf.close()
    return path


def test_figure_label_is_read_from_the_nearest_caption(tmp_path):
    path = str(_page_with_captions(tmp_path / "captions.pdf"))
    assert figure_label(path, 1, (72, 100, 300, 250)) == "Figure 3"
    assert figure_label(path, 1, (320, 100, 540, 250)) == "Figure 4"  # the caption in its own column
    assert figure_label(path, 1, (72, 400, 300, 550)) == "Figure 5"
    assert figure_label(path, 2, (72, 100, 300, 250)) is None
    from integrity.images.captions import JOINED
    assert JOINED.match("Fig. 4").group(1) == "4"  # a narrow no-break space inside the label


def test_location_names_the_figure():
    loc = Location(page=9, bbox=(1, 2, 3, 4), section="figure", figure="Figure 3")
    assert loc.describe() == "Figure 3, page 9"
    assert Location.from_dict(loc.to_dict()) == loc
    assert Location(page=9, section="figure").describe() == "page 9, figure"


def test_paper_link_from_harvest_record_identifiers_or_path():
    assert paper_link({"work": {"landing": "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/"}}) == \
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC1/"
    assert paper_link({"paper": {"doi": "10.1000/xyz.1"}}) == "https://doi.org/10.1000/xyz.1"
    assert paper_link({"paper": {}}, r"build\eval\batch1\papers\pmc\PMC12345678.1\paper.pdf") == \
        "https://pmc.ncbi.nlm.nih.gov/articles/PMC12345678/"
    assert paper_link({"paper": {}}, "build/eval/arxiv/2401.00001v1/paper.pdf") == "https://arxiv.org/abs/2401.00001v1"
    assert paper_link({"paper": {}}, "papers/my-paper.pdf") is None


JATS = """<?xml version="1.0"?>
<article><body><fig id="F3"><label>Fig. 3</label><caption><title>Compound A reduces cell viability.</title>
<p><bold>a</bold> Viability of the cells. <bold>b</bold> Western blots, <italic>n</italic> = 3.</p></caption></fig></body></article>
"""


def test_legend_from_the_pdf_caption_or_the_article_xml(tmp_path):
    from integrity.images.captions import figure_legend, normalise_label

    pdf = _page_with_captions(tmp_path / "paper.pdf")
    legend = figure_legend(pdf, "pdf", 1, (72, 100, 300, 250), None)
    assert legend["label"] == "Figure 3" and legend["source"] == "PDF, page 1"
    assert "".join(t for t, _ in legend["runs"]).startswith("Figure 3. Compound A reduces cell viability.")
    # the article's XML beside the PDF (as harvested from PubMed Central) is preferred
    (tmp_path / "article.xml").write_text(JATS, encoding="utf-8")
    legend = figure_legend(pdf, "pdf", 1, (72, 100, 300, 250), None)
    assert legend["source"] == "article XML" and legend["label"] == "Fig. 3"
    assert ("a", True) in legend["runs"] and ("b", True) in legend["runs"]  # panel letters stay bold
    assert "Viability of the cells." in "".join(t for t, _ in legend["runs"])
    assert figure_legend(pdf, "pdf", 1, (72, 100, 300, 250), "Figure 9") is None
    assert normalise_label("FIG. 3:") == normalise_label("Figure 3") == "figure 3"


def test_continued_caption_points_back_to_the_full_legend(tmp_path):
    from integrity.images.captions import figure_legend

    pdf = pymupdf.open()
    first = pdf.new_page()
    first.insert_textbox(pymupdf.Rect(72, 300, 500, 340), "Figure 2. Expression levels in treated cultured cells.", fontsize=9)
    second = pdf.new_page()
    second.insert_text((72, 300), "Figure 2. Cont.", fontsize=9)
    pdf.save(tmp_path / "cont.pdf")
    pdf.close()
    legend = figure_legend(tmp_path / "cont.pdf", "pdf", 2, None, "Figure 2")
    assert legend["source"] == "PDF, page 1" and "Expression levels" in "".join(t for t, _ in legend["runs"])


def test_marked_figure_outlines_numbered_pairs(tmp_path):
    from integrity.review.server import marked_figure, parse_marks

    path = str(_page_with_captions(tmp_path / "fig.pdf"))
    marks = parse_marks("1,80,110,150,140;1,200,110,270,140;2,330,110,400,140")
    png = marked_figure(path, 1, marks, width_px=800)
    pix = pymupdf.Pixmap(png)
    assert 700 <= pix.width <= 900  # the region holding both figures, not the whole page width at this zoom
    assert marked_figure(path, 5, marks) is None
