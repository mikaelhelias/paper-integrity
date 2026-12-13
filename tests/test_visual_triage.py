# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for visual triage optimizations:
- Open-PDF LRU cache in ReviewServer
- Store triage_meta (`needs_review`, `allowed_only`, `opinion_priority`) and `set_second_opinion`
- `opinion.review_store` (`integrity opinion --db`) and parallel `collect_many`
- `build_triage_pack` (`integrity triage-pack`) parallel contact-sheet rendering
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from integrity.check import check_file
from integrity.cli import main
from integrity.dossier import build_triage_pack
from integrity.opinion import review_store
from integrity.opinion.evidence import collect_many
from integrity.review import ReviewServer
from integrity.review.server import _PDF_CACHE, close_pdf_cache, render_page
from integrity.store import Store, finding_key
from test_images import composite, pdf_with_images, png, texture


def test_pdf_handle_lru_cache_reuses_and_closes_on_server_stop(tmp_path):
    close_pdf_cache()
    a, b = texture(31), texture(32)
    pdf = pdf_with_images(
        tmp_path / "cached.pdf",
        [(png(composite([a, b, np.rot90(a)])), (72, 100, 360, 220))],
    )
    png1 = render_page(str(pdf), 1, None, clip=(72, 100, 200, 200))
    png2 = render_page(str(pdf), 1, None, clip=(150, 100, 300, 200))
    assert png1 and png1.startswith(b"\x89PNG")
    assert png2 and png2.startswith(b"\x89PNG")
    assert len(_PDF_CACHE._docs) == 1

    with Store(tmp_path / "rev.sqlite") as store:
        srv = ReviewServer(store, port=0)
        srv.start()
        srv.stop()
    assert len(_PDF_CACHE._docs) == 0


def test_review_store_persists_second_opinion_and_triage_meta(tmp_path):
    a, b = texture(41), texture(42)
    pdf1 = pdf_with_images(
        tmp_path / "p1.pdf",
        [(png(composite([a, b, np.rot90(a)])), (72, 100, 360, 220))],
    )
    c, d = texture(43), texture(44)
    pdf2 = pdf_with_images(
        tmp_path / "p2.pdf",
        [(png(composite([c, d, np.rot90(c)])), (72, 100, 360, 220))],
    )

    db = tmp_path / "triage.sqlite"
    with Store(db) as store:
        r1 = check_file(pdf1, tools=["image-duplication"])
        r1["paper"]["title"] = "Paper One"
        id1 = store.add_report(r1)
        r2 = check_file(pdf2, tools=["image-duplication"])
        r2["paper"]["title"] = "Paper Two"
        id2 = store.add_report(r2)
        # Verify parallel evidence collection across both reports
        evs, errs = collect_many([store.paper(id1)["report"], store.paper(id2)["report"]], workers=2)
        assert not errs and all(e is not None and e.panels for e in evs)

    class _FakeBatches:
        def create(self, requests):
            assert len(requests) == 2
            return SimpleNamespace(id="batch_1", processing_status="ended", request_counts=SimpleNamespace(processing=0))

        def results(self, batch_id):
            msg_confirm = SimpleNamespace(
                stop_reason="end_turn",
                model="claude-test",
                content=[SimpleNamespace(type="text", text=json.dumps({
                    "verdicts": [{"id": "F1", "verdict": "confirm", "reason": "Rotated wet-lab panel."}],
                    "other_concerns": [],
                    "summary": "Confirmed rotated panel.",
                }))],
            )
            msg_dismiss = SimpleNamespace(
                stop_reason="end_turn",
                model="claude-test",
                content=[SimpleNamespace(type="text", text=json.dumps({
                    "verdicts": [{"id": "F1", "verdict": "dismiss", "reason": "Allowed reuse: same sample at 100x vs 400x."}],
                    "other_concerns": [],
                    "summary": "Allowed reuse.",
                }))],
            )
            return [
                SimpleNamespace(custom_id="paper-0", result=SimpleNamespace(type="succeeded", message=msg_confirm)),
                SimpleNamespace(custom_id="paper-1", result=SimpleNamespace(type="succeeded", message=msg_dismiss)),
            ]

    fake_client = SimpleNamespace(messages=SimpleNamespace(batches=_FakeBatches()))
    res = review_store(db, min_priority="medium", batch=True, workers=2, client=fake_client, progress=lambda _: None)
    assert res["selected"] == 2
    assert res["ok"] == 2 and res["errors"] == 0
    assert res["verdicts"] == {"confirm": 1, "dismiss": 1, "uncertain": 0}
    assert res["regraded"]["medium"] == 1
    assert res["regraded"]["none"] == 1

    with Store(db) as store:
        by_title = {p["title"]: p for p in store.papers()}
        assert by_title["Paper One"]["opinion_priority"] == "medium"
        assert by_title["Paper Two"]["opinion_priority"] == "none"
        # Re-running without --force skips already-reviewed second opinions
        res2 = review_store(db, min_priority="medium", batch=True, client=fake_client, progress=lambda _: None)
        assert res2["selected"] == 0


def test_triage_pack_renders_parallel_plates_html_and_cli(tmp_path, capsys):
    a, b = texture(51), texture(52)
    pdf1 = pdf_with_images(
        tmp_path / "tp1.pdf",
        [(png(composite([a, b, np.rot90(a)])), (72, 100, 360, 220))],
    )
    c, d = texture(53), texture(54)
    pdf2 = pdf_with_images(
        tmp_path / "tp2.pdf",
        [(png(composite([c, d, np.rot90(c)])), (72, 100, 360, 220))],
    )

    db = tmp_path / "batch.sqlite"
    with Store(db) as store:
        r1 = check_file(pdf1, tools=["image-duplication"])
        r1["paper"]["title"] = "Unreviewed Lead 1"
        r1["work"] = {"citation_count": 120, "journal_impact_2yr": 9.4}
        store.add_report(r1)

        r2 = check_file(pdf2, tools=["image-duplication"])
        r2["paper"]["title"] = "Unreviewed Lead 2"
        pid2 = store.add_report(r2)
        # Mark paper 2 as already reviewed -> excluded by default
        f2 = store.paper(pid2)["report"]["findings"][0]
        store.set_verdict(pid2, finding_key(f2), "benign", "Already checked")

    out1 = tmp_path / "pack_unreviewed"
    pack = build_triage_pack(db, out1, min_priority="medium", workers=2)
    assert pack["total_papers"] == 1
    assert pack["plates_rendered"] == 1
    assert pack["items"][0]["citation_count"] == 120
    assert pack["items"][0]["journal_impact_2yr"] == 9.4
    assert pack["items"][0]["reuse_assessment"] == "needs_review"
    assert (out1 / pack["items"][0]["plate"]).is_file()
    html_txt = (out1 / "TRIAGE.html").read_text(encoding="utf-8")
    assert "Unreviewed Lead 1" in html_txt and "Citations: 120" in html_txt

    # CLI with --include-reviewed renders both plates in parallel
    out2 = tmp_path / "pack_all"
    rc = main(["triage-pack", "--db", str(db), "--out", str(out2), "--include-reviewed", "--workers", "2", "--format", "json"])
    assert rc == 0
    cli_pack = json.loads(capsys.readouterr().out)
    assert cli_pack["total_papers"] == 2
    assert cli_pack["plates_rendered"] == 2
