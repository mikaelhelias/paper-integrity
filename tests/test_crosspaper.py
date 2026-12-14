# SPDX-License-Identifier: AGPL-3.0-or-later
"""Images shared between papers of one review collection."""
from __future__ import annotations

import json

import numpy as np
import pymupdf

from integrity.check import check_file
from integrity.dossier import build_triage_pack, curate_issues
from integrity.store import Store, finding_key
from test_images import composite, png, texture


def paper(path, title: str, panels: list[np.ndarray]):
    """A two-page paper with one figure on page 2 (images on page 1 are not indexed)."""
    pdf = pymupdf.open()
    pdf.set_metadata({"title": title})
    pdf.new_page().insert_text((72, 72), title, fontsize=14)
    page = pdf.new_page()
    page.insert_text((72, 60), "Results", fontsize=14)
    fig = composite(panels)
    page.insert_image(pymupdf.Rect(72, 100, 72 + fig.shape[1] * 0.6, 100 + fig.shape[0] * 0.6), stream=png(fig))
    pdf.save(path)
    pdf.close()
    return path


def add(store, path, group=None):
    return store.add_report(check_file(path, collection=store, group=group))


def shared(store, paper_id):
    report = store.paper(paper_id)["report"]
    return [f for f in report["findings"] if f["category"] == "image_reuse_across_papers"], report["priority"]


def test_image_shared_between_papers_is_reported_in_both(tmp_path):
    a, b, c = texture(11), texture(12), texture(13)
    store = Store(tmp_path / "review.sqlite")
    first = add(store, paper(tmp_path / "a.pdf", "First paper", [a, b]))
    assert shared(store, first) == ([], "none")
    second = add(store, paper(tmp_path / "b.pdf", "Second paper", [c, np.rot90(a)]))

    found, priority = shared(store, second)
    assert priority == "medium" and len(found) == 1 and found[0]["strength"] == "moderate"
    pair = found[0]["details"]["pairs"][0]
    assert pair["first"]["page"] == 2 and pair["second"]["page"] == 2
    assert pair["second"]["paper"] == first and pair["other"]["title"] == "First paper"

    back, priority = shared(store, first)  # the earlier paper's report is updated too
    assert priority == "medium" and len(back) == 1
    other = back[0]["details"]["pairs"][0]
    assert other["second"]["paper"] == second and other["other"]["title"] == "Second paper"
    assert {pair["transform"], other["transform"]} == {"rotated 90°", "rotated 270°"}

    add(store, tmp_path / "b.pdf")  # checked again: still one pair
    assert shared(store, second)[0][0]["details"]["total_pairs"] == 1
    assert shared(store, first)[0][0]["details"]["total_pairs"] == 1
    store.close()


def test_papers_indexed_at_the_same_time_still_find_each_other(tmp_path, monkeypatch):
    import hashlib
    import threading

    from integrity.harvest.run import replay_captured, worker_check_with_capture
    from integrity.images import panelindex

    a = texture(14)
    store = Store(tmp_path / "review.sqlite")
    paths = [paper(tmp_path / "a.pdf", "First paper", [a, texture(15)]),
             paper(tmp_path / "b.pdf", "Second paper", [texture(16), a])]
    # screened first, as harvest workers do; only the indexing runs at the same time
    tools = ["image-duplication", "cross-paper-images"]
    screened = [worker_check_with_capture(str(p), (), (), str(p), tools, None,
                                          hashlib.sha256(p.read_bytes()).hexdigest(), False) for p in paths]

    # Hold each comparison until the other paper has taken its snapshot too, if it can: two papers
    # compared against the same snapshot would each miss the other's panels.
    both_compared = threading.Barrier(2, timeout=1)
    original = panelindex.find_candidate_hits

    def wait_for_the_other(*args, **kwargs):
        try:
            both_compared.wait()
        except threading.BrokenBarrierError:
            pass
        return original(*args, **kwargs)

    monkeypatch.setattr(panelindex, "find_candidate_hits", wait_for_the_other)

    def index(report, captured):
        replay_captured(store, captured)
        store.add_report(report)

    threads = [threading.Thread(target=index, args=s) for s in screened]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert [len(shared(store, p["id"])[0]) for p in store.papers()] == [1, 1]
    store.close()


def test_unrelated_papers_and_files_of_one_work_are_not_linked(tmp_path):
    a, b, c, d = texture(21), texture(22), texture(23), texture(24)
    store = Store(tmp_path / "review.sqlite")
    one = add(store, paper(tmp_path / "a.pdf", "One", [a, b]))
    two = add(store, paper(tmp_path / "c.pdf", "Two", [c, d]))
    assert shared(store, one)[0] == [] and shared(store, two)[0] == []
    # the PDF and another file of the same work show the same figure
    pdf = add(store, paper(tmp_path / "w.pdf", "Work", [texture(25), texture(26)]), group="work-1")
    copy = add(store, paper(tmp_path / "w2.pdf", "Work, accepted version", [texture(25), texture(26)]), group="work-1")
    assert shared(store, pdf)[0] == [] and shared(store, copy)[0] == []
    store.close()


def test_image_in_many_papers_is_a_shared_graphic(tmp_path):
    logo = texture(31)
    store = Store(tmp_path / "review.sqlite")
    ids = [add(store, paper(tmp_path / f"p{n}.pdf", f"Paper {n}", [logo, texture(40 + n)])) for n in range(4)]
    assert all(shared(store, i) == ([], "none") for i in ids)  # also the matches among the first three
    store.close()


def test_reports_show_the_shared_image_of_both_papers_side_by_side(tmp_path):
    a, b, c = texture(31), texture(32), texture(33)
    db = tmp_path / "review.sqlite"
    with Store(db) as store:
        first = add(store, paper(tmp_path / "a.pdf", "First paper", [a, b]))
        second = add(store, paper(tmp_path / "b.pdf", "Second paper", [c, np.rot90(a)]))
        for paper_id in (first, second):
            store.set_verdict(paper_id, finding_key(shared(store, paper_id)[0][0]), "confirmed", "Same image.")

    pack = build_triage_pack(db, tmp_path / "pack", min_priority="medium", include_reviewed=True)
    assert len(pack["items"]) == 2 and all((tmp_path / "pack" / item["plate"]).is_file() for item in pack["items"])

    out = tmp_path / "out"
    curate_issues(db, out)
    issues = json.loads((out / "issues_index.json").read_text(encoding="utf-8"))["issues"]
    assert len(issues) == 2
    page = (out / "REPORT.html").read_text(encoding="utf-8")
    assert "Open findings, not confirmed" not in page
    for issue in issues:
        (plate,) = issue["comparison_plates"]
        assert (out / plate).is_file() and plate in page
        assert issue["plate_pairs"][0]["names"][1].startswith(("First paper", "Second paper"))

    with Store(db) as store:
        store.set_verdict(first, finding_key(shared(store, first)[0][0]), None)
    curate_issues(db, tmp_path / "open", include=("none",), paper_ids=[first, second])
    page = (tmp_path / "open" / "REPORT.html").read_text(encoding="utf-8")
    assert page.count("Open findings, not confirmed") == 1

    with Store(db) as store:
        store.set_verdict(first, finding_key(shared(store, first)[0][0]), "benign", "Credited.")
    curate_issues(db, tmp_path / "out2", include=("confirmed", "benign"))
    issues = json.loads((tmp_path / "out2" / "issues_index.json").read_text(encoding="utf-8"))["issues"]
    assert sorted(len(issue["comparison_plates"]) for issue in issues) == [0, 1]
