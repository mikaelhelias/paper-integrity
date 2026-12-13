# SPDX-License-Identifier: AGPL-3.0-or-later
"""A picture in the casebook carries the legend of its own figure, or says that none was found."""
from __future__ import annotations

import pymupdf
import pytest

from integrity.dossier import _extract_figure_legends
from integrity.dossier_html import (
    _extract_ordered_plate_pairs,
    _noted_pairs_first,
    _pair_legend_cards,
    _pictured_locations,
)
from integrity.images.captions import figure_label, figure_of

PICTURE = (72, 100, 300, 250)


def _pdf(path, pages):
    doc = pymupdf.open()
    for texts in pages:
        page = doc.new_page(width=595, height=842)
        for x, y, text in texts:
            page.insert_text((x, y), text, fontsize=9)
    doc.save(path)
    return str(path)


@pytest.mark.parametrize("caption, label", [
    ("F I G U R E 6 Knockdown suppresses growth.", "Figure 6"),
    ("FI G U R E 6 Knockdown suppresses growth.", "Figure 6"),
    ("Scheme 1. Synthesis of the particles.", "Scheme 1"),
    ("Fig. 4 Effect on growth.", "Figure 4"),
])
def test_figure_of_reads_the_caption_below_the_picture(tmp_path, caption, label):
    path = _pdf(tmp_path / "p.pdf", [[(72, 60, "Figure 1. The figure above."), (72, 280, caption)]])
    assert figure_of(path, 1, PICTURE) == label


def test_figure_of_takes_the_caption_that_opens_the_next_page(tmp_path):
    pages = [[(72, 60, "Running head")], [(72, 70, "Figure 7. Growth of the cells."), (72, 700, "Figure 8. Other.")]]
    path = _pdf(tmp_path / "p.pdf", pages)
    assert figure_of(path, 1, PICTURE) == "Figure 7"
    assert figure_label(path, 1, PICTURE) is None  # the name a finding was made with does not change
    assert figure_of(path, 9, PICTURE) is None


def test_figure_of_does_not_take_a_sentence_for_a_caption(tmp_path):
    path = _pdf(tmp_path / "p.pdf", [[(72, 280, "as drawn in Scheme 1 and in F I G U R E 6 of the paper")]])
    assert figure_of(path, 1, PICTURE) is None


def _pair(page_a, page_b, shift=0):
    box = [72 + shift, 100, 300 + shift, 250]
    return {"first": {"page": page_a, "bbox": box}, "second": {"page": page_b, "bbox": box}}


def test_legend_of_the_picture_not_of_another_caption_on_its_page(tmp_path):
    pages = [
        [(72, 60, "Figure 1. Legend of the figure on the page before this one.")],
        [(72, 70, "Figure 2. Legend of the pictured figure, on the next page.")],
        [(72, 280, "Figure 3. Legend printed below its own picture.")],
    ]
    path = tmp_path / "paper.pdf"
    _pdf(path, pages)
    pair = _pair(1, 3)
    legends = _extract_figure_legends(path, path, [{"category": "image_duplication", "location": {"page": 1}, "details": {"pairs": [pair]}}])
    by_label = {lg["label"]: lg for lg in legends}
    assert by_label["Figure 2"]["regions"] == [[1, [72, 100, 300, 250]]]
    html, cards = _pair_legend_cards(pair, legends)
    assert [c["label"] for c in cards] == ["Figure 2", "Figure 3"]
    assert "No figure legend" not in html


def test_the_limit_keeps_the_figure_of_every_picture(tmp_path):
    path = tmp_path / "paper.pdf"
    _pdf(path, [[(72, 280, f"Figure {n}. Legend of figure number {n}.")] for n in range(1, 9)])
    pairs = [_pair(1, 2), _pair(3, 4), _pair(5, 6)]
    legends = _extract_figure_legends(path, path, [{"category": "image_duplication", "details": {"pairs": pairs}}])
    assert {lg["label"] for lg in legends} == {f"Figure {n}" for n in range(1, 7)}


def test_a_panel_without_a_legend_is_named_and_gets_no_other_legend():
    legends = [{"label": "Figure 1", "page": 2, "text": "Unrelated."}, {"label": "Figure 4", "page": 5, "text": "Shown."}]
    pair = {"first": {"page": 2, "bbox": [1, 2, 3, 4]}, "second": {"page": 5, "figure": "Figure 4"}}
    html, cards = _pair_legend_cards(pair, legends)
    assert [c["label"] for c in cards] == ["Figure 4"]
    assert "No figure legend was found for panel A (p. 2)" in html
    html, cards = _pair_legend_cards({"first": {"page": 2}, "second": {"page": 2}}, legends)
    assert cards == [] and "Unrelated." not in html


def test_cross_paper_plate_shows_the_figure_matched_with_the_paper_it_names():
    legends = [{"label": f"Figure {n}", "page": n, "text": f"Legend {n}."} for n in (7, 8)]
    findings = [{"category": "image_reuse_across_papers", "status": "confirmed", "details": {"pairs": [
        {"first": {"figure": "Figure 7", "page": 11}, "other": {"title": "A third paper"}},
        {"first": {"figure": "Figure 8", "page": 12}, "other": {"title": "The peer"}},
    ]}}]
    pictured = _pictured_locations({"cross_paper_peers": [{"peer_title": "The peer"}]}, findings)
    _, cards = _pair_legend_cards(None, legends, is_cross=True, pictured=pictured)
    assert [c["label"] for c in cards] == ["Figure 8"]


def test_plates_include_the_pair_the_note_describes():
    pairs = [_pair(11, 11), _pair(2, 15), _pair(2, 4), _pair(7, 13)]
    note = "Control and target rows alike in panel G (p.7) and panel E (p.13) (sim=0.95)"
    assert _noted_pairs_first(pairs, note)[0] is pairs[3]
    assert _noted_pairs_first(pairs, "see pages 7 and 13")[0] is pairs[3]
    assert _noted_pairs_first(pairs, "the two panels on page 11") is pairs  # already among those shown
    assert _noted_pairs_first(pairs, "Figure 3 (sim=0.95), checked by eye") is pairs
    finding = {"category": "image_duplication", "status": "confirmed", "note": note, "details": {"pairs": pairs}}
    assert _extract_ordered_plate_pairs([finding]) == [pairs[3], pairs[0], pairs[1]]
