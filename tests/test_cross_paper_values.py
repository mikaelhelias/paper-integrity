# SPDX-License-Identifier: AGPL-3.0-or-later
"""Measured values that two papers of one review collection both report."""
from __future__ import annotations

import sqlite3

from integrity.check import check_file
from integrity.harvest.run import replay_captured, worker_check_with_capture
from integrity.model import Block, Document
from integrity.store import Store
from integrity.valueindex import MAX_WORKS, ValueIndex, extract, value_key

CATEGORY = "values_reused_across_papers"
RUN = ("The library was quantified at 48 pg/µL. The global 412,345 passed filter sequences generated 84.62 Mb with a "
       "length average of 310 bp. The yield of the library was 6.42% for the shotgun and 14.83% for the paired end.")


def doc(title: str, *texts: str, references: str = "") -> Document:
    d = Document(path=f"{title}.txt", format="text", title=title)
    d.blocks = [Block(text=t) for t in texts]
    if references:
        d.blocks.append(Block(text=references, section="references"))
    return d


def keys(d: Document) -> set[str]:
    found = extract(d)
    return {r.key for r in found.records} if found else set()


def test_one_spelling_for_each_value_and_only_distinctive_ones():
    assert value_key("1,234,567") == value_key("1 234 567") == value_key("1234567") == "1234567"
    assert value_key("12.34") == "12.34" and value_key("2.345E+08") == "2.345e8"
    for plain in ("2015", "790,000", "100.00", "0.001", "99.1", "310", "2.34E+08"):
        assert value_key(plain) is None, plain


def test_values_are_read_from_result_sentences_only():
    d = doc("Microbium alpha sp. nov.", RUN,
            "Total information of 12.4 Gb was obtained from a 1200K/mm2 cluster density (18 400 120 clusters).",
            "The marker gene was amplified with the primers P-101.20 and P-101.201 as described.",
            "Protein-coding genes 4,332 98.23%",
            "The strain shared 98.38% identity with Microbium reference strain B12.",
            "The strain was deposited as ATCC 90001 and DSM 80002 in 2014.",
            references="Familya J. 1,234,567 reads were obtained. Genome Res. 2012;22:1234-1245.")
    assert keys(d) == {"412345", "84.62", "14.83"}


def test_shared_values_are_reported_in_both_papers(tmp_path):
    store = Store(tmp_path / "review.sqlite")
    a = tmp_path / "a.txt"
    a.write_text("Microbium alpha sp. nov.\n\n" + RUN + "\n", encoding="utf-8")
    b = tmp_path / "b.txt"
    b.write_text("Microbium beta sp. nov.\n\n" + RUN.replace("48 pg", "61 pg") + "\n", encoding="utf-8")
    c = tmp_path / "c.txt"
    c.write_text("Microbium gamma sp. nov.\n\nThe global 521,889 passed filter sequences generated 73.19 Mb.\n",
                 encoding="utf-8")
    ids = [store.add_report(check_file(p, collection=store, tools=["cross-paper-values"])) for p in (a, b, c)]
    found = {i: [f for f in store.paper(i)["report"]["findings"] if f["category"] == CATEGORY] for i in ids}
    assert not found[ids[2]]
    for mine, other in ((ids[0], ids[1]), (ids[1], ids[0])):  # the earlier paper's report is updated too
        assert len(found[mine]) == 1
        match = found[mine][0]["details"]["matches"][0]
        assert match["other_id"] == other and [v["value"] for v in match["values"]] == ["412,345", "84.62", "14.83"]
        assert "passed filter" in match["values"][0]["here"]["sentence"]
        assert "passed filter" in match["values"][0]["there"]["sentence"]


def test_quoted_reference_values_and_common_values_are_left_out():
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    index = ValueIndex(db)
    own = "The genome is 2,345,678 bp long with a 41.25% G+C content and 2,145 predicted genes in total."
    quoting = ("The G+C content of M. epsilon is larger than that of M. delta (41.25%), whose genome of 2,345,678 bp "
               "has fewer genes in total.")
    index.replace("t", "t", extract(doc("Microbium delta sp. nov.", own)))
    index.replace("o", "o", extract(doc("Microbium epsilon sp. nov.", quoting)))
    assert index.matches_of("o") == [] and index.matches_of("t") == []

    common = "A total of 1,520,340 paired reads were filtered according to the read qualities in this sample."
    for n in range(MAX_WORKS):
        index.replace(f"s{n}", f"s{n}", extract(doc(f"Species{n} alpha{n} sp. nov.", common)))
    assert len(index.matches_of("s0")) == MAX_WORKS - 1
    index.replace("extra", "extra", extract(doc("Species beta sp. nov.", common)))  # now a value of many papers
    assert index.matches_of("s0") == []


def test_one_work_is_not_compared_with_itself_and_harvest_workers_keep_the_values(tmp_path):
    store = Store(tmp_path / "review.sqlite")
    paths = []
    for name, title in (("a", "Microbium alpha sp. nov."), ("a_copy", "Microbium alpha sp. nov."),
                        ("b", "Microbium beta sp. nov.")):
        p = tmp_path / f"{name}.txt"
        p.write_text(f"{title}\n\n{RUN}\n", encoding="utf-8")
        paths.append(p)
    ids = []
    for p, group in zip(paths, ("work-a", "work-a", "work-b")):
        report, captured = worker_check_with_capture(str(p), (), (), group, ["cross-paper-values"], None, None, False)
        replay_captured(store, captured)
        ids.append(store.add_report(report))
    matches = [f for f in store.paper(ids[2])["report"]["findings"] if f["category"] == CATEGORY][0]["details"]["matches"]
    assert len(matches) == 1  # the PDF and the XML of one paper are one work
    copy = store.paper(ids[1])["report"]["findings"]
    assert [m["other_id"] for f in copy if f["category"] == CATEGORY for m in f["details"]["matches"]] == [ids[2]]
