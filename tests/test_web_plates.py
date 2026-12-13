# SPDX-License-Identifier: AGPL-3.0-or-later
"""Comparison plates of saved web pages in the triage pack and in a curated issues database."""
import json
import sqlite3

import numpy as np
import pytest

pytest.importorskip("cv2")

from integrity.check import check_file
from integrity.dossier import build_triage_pack, curate_issues
from integrity.images import backgroundindex
from integrity.store import Store
from test_shared_parts import edited, page, tissue


def store_picture(folder):
    return next(p.name for p in folder.iterdir() if p.suffix == ".jpg")


def test_pages_get_plates_in_triage_and_curation(tmp_path):
    photo = tissue(7)
    db = tmp_path / "review.sqlite"
    with Store(db) as store:
        ids = [store.add_report(check_file(page(tmp_path / name, name, img), collection=store, tools=["cross-paper-images"]))
               for name, img in (("A100", photo[:420, :560]), ("B200", np.rot90(edited(photo.copy())[60:500, 80:640])))]
        store.refresh_shared_parts()
        (found,) = store.paper(ids[0])["report"]["findings"]
        store.set_verdict(ids[0], found["key"], "confirmed", "The same field; cells differ in one place.")

    pack = build_triage_pack(db, tmp_path / "triage", min_priority="low", include_reviewed=True)
    assert pack["total_papers"] == 2 and pack["plates_rendered"] == 1  # one pair, listed by both pages
    (plate,) = [p for item in pack["items"] for p in item["plates"]]
    assert (tmp_path / "triage" / plate["file"]).stat().st_size > 10_000
    assert {"A100", "B200"} == {name for name in ("A100", "B200") for text in plate["legends"] if name in text}
    assert "Tissue stained with A100" in (tmp_path / "triage" / "TRIAGE.html").read_text(encoding="utf-8")

    curate_issues(db, tmp_path / "issues")
    assert len(list((tmp_path / "issues" / "crops").glob("*_comparison.png"))) == 1
    assert list((tmp_path / "issues" / "papers").glob("*/A100.jpg"))

def test_a_confirmed_shared_background_and_the_named_pair_reach_the_report(tmp_path):
    photo = tissue(11)
    db = tmp_path / "review.sqlite"
    with Store(db) as store:
        ids = [store.add_report(check_file(page(tmp_path / name, name, img), collection=store, tools=["cross-paper-images"]))
               for name, img in (("C300", photo), ("D400", tissue(12)))]
        report = store.paper(ids[0])["report"]
        sides = [{"source": store_picture(tmp_path / name)} for name in ("C300", "D400")]
        report["findings"] = [{
            "detector": backgroundindex.NAME, "category": "blot_background_reuse", "strength": "moderate",
            "title": "The same blot background appears under different bands", "evidence": "", "explanation": "",
            "location": sides[0], "details": {"pairs": [
                {"first": sides[0], "second": {**sides[1], "paper": ids[1]}, "similarity": 0.8, "matched_by": "blot background"},
                {"first": sides[0], "second": {**sides[0], "paper": ids[0]}, "similarity": 1.0, "matched_by": "whole panel"}]}}]
    with sqlite3.connect(db) as con:  # as the background check stores it
        con.execute("UPDATE papers SET report = ? WHERE id = ?", (json.dumps(report), ids[0]))
    with Store(db) as store:
        (kept,) = store.paper(ids[0])["report"]["findings"]
        store.set_verdict(ids[0], kept["key"], "confirmed", "One background. Pictures: C300, D400.")

    catalog = curate_issues(db, tmp_path / "issues")
    (record,) = catalog["issues"]
    assert [f["category"] for f in record["findings"] if f["status"] == "confirmed"] == ["blot_background_reuse"]
    (shown,) = record["plate_pairs"]
    assert shown["changes"] == ["same background, different bands"]
    html = (tmp_path / "issues" / "REPORT.html").read_text(encoding="utf-8")
    assert "Tissue stained with C300" in html and "Tissue stained with D400" in html
