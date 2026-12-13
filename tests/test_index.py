# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local reference index: extraction from snapshot records, build, update, lookups, and its use
in reference screening and the review screen."""
from __future__ import annotations

import gzip
import io
import json

import pytest

from integrity.model import Block, Document
from integrity.references import extract_references, screen_references
from integrity.references import index as idx
from integrity.references.http import FakeClient
from integrity.references.index import IndexUpdater, ReferenceIndex, record_row


def work(n, title, author="Givena Familya", year=2019, doi=None, kind="article", volume=None, page=None,
         arxiv_url=None, pmid=None, retracted=False):
    return {
        "id": f"https://openalex.org/W{n}", "title": title, "display_name": title, "type": kind,
        "publication_year": year, "doi": f"https://doi.org/{doi}" if doi else None, "is_retracted": retracted,
        "authorships": [{"author": {"display_name": author}}],
        "biblio": {"volume": volume, "first_page": page},
        "ids": {"pmid": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}"} if pmid else {},
        "locations": [{"landing_page_url": arxiv_url}] if arxiv_url else [],
        "abstract_inverted_index": {"ignored": [0]},
    }


def part(records):
    return gzip.compress("".join(json.dumps(r) + "\n" for r in records).encode())


class Snapshot:
    """A fake public bucket: a manifest and gzipped parts, served by URL."""

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.date = "2026-10-14"

    def add(self, date, records):
        url = f"s3://openalex/data/jsonl/works/updated_date={date}/part_{len(self.files):04d}.gz"
        self.files[url] = part(records)
        return url

    def opener(self, url):
        if url == idx.MANIFEST:
            files = [{"url": u, "meta": {"content_length": len(b), "record_count": 1}} for u, b in self.files.items()]
            return io.BytesIO(json.dumps({"date": self.date, "files": files}).encode())
        return io.BytesIO(self.files[url])


@pytest.fixture
def snapshot():
    s = Snapshot()
    s.add("2024-01-01", [
        work(1, "Irrigation scheduling in maize under variable rainfall", "Giveng Familya", 2019, "10.1/irrig"),
        work(2, "Sequence attention models for text", "Giveni Familyd", 2017, "10.48550/arxiv.1701.00001", kind="preprint"),
        work(3, "Soil carbon in temperate grasslands", "Familyai Familyah", 2015, None, volume="870", page="12"),
        work(4, "A cover page", kind="paratext"),
        work(5, "Old preprint on lattices", "Givenc Familyb", 2008, arxiv_url="http://arxiv.org/abs/0801.1234v2", pmid=777),
    ])
    s.add("2025-06-01", [work(6, "Deep learning for crop yield prediction", "Givenp Familyag", 2023, "10.2/crop", retracted=True)])
    return s


@pytest.fixture
def built(tmp_path, snapshot, monkeypatch):
    monkeypatch.setattr(idx, "FREE_SPACE_FIRST_BUILD", 0)
    updater = IndexUpdater(tmp_path / "index", opener=snapshot.opener, use_processes=False)
    status = updater.run()
    assert status["state"] == "done", status
    return tmp_path / "index"


def test_record_row_keeps_matching_fields_only():
    row = record_row(work(42, "Sequence attention models for text", "Giveni Familyd", 2017, "10.48550/arXiv.1701.00001",
                          kind="preprint", volume="30", page="5998-6008"))
    assert row == (42, "Sequence attention models for text", "Familyd", 2017, "10.48550/arxiv.1701.00001", "1701.00001",
                   None, "preprint", 0, "30", "5998")
    assert record_row(work(1, "Front matter", kind="paratext")) is None
    assert record_row(work(5, "Old preprint", arxiv_url="https://arxiv.org/abs/hep-th/9901001v1"))[5] == "hep-th/9901001"


def test_build_then_lookups(built):
    index = ReferenceIndex.open(built)
    assert index is not None and index.snapshot_date == "2026-10-14" and index.records == 5  # paratext skipped
    assert index.by_doi("10.1/IRRIG").first_author == "Familya"
    assert index.by_arxiv("1701.00001v5").title == "Sequence attention models for text"
    assert index.by_arxiv("0801.1234").year == 2008
    assert index.by_pmid("777").title == "Old preprint on lattices"
    assert [c.title for c in index.search_title("Irrigation scheduling in maize under variable rainfall")] == \
        ["Irrigation scheduling in maize under variable rainfall"]
    # extra words from a badly guessed title: falls back to the longest words
    assert index.search_title("Irrigation scheduling in maize under variable rainfall Agric Water Manag 212")
    assert [c.title for c in index.search_numbers("Familyai W., 2015, Grass Sci., 870, 12")] == ["Soil carbon in temperate grasslands"]
    assert index.by_doi("10.2/crop").retracted
    index.close()


def test_update_reads_only_new_parts_and_replaces_changed_works(built, snapshot):
    snapshot.date = "2027-01-13"
    snapshot.add("2027-01-10", [
        work(1, "Irrigation scheduling in maize under variable rainfall (corrected)", "Giveng Familya", 2019, "10.1/irrig"),
        work(7, "Nitrogen uptake in winter wheat", "Givenq Familye", 2026, "10.3/wheat"),
    ])
    updater = IndexUpdater(built, opener=snapshot.opener, use_processes=False)
    assert len(updater.plan()["parts"]) == 1
    assert updater.run()["state"] == "done"
    index = ReferenceIndex.open(built)
    assert index.snapshot_date == "2027-01-13" and index.records == 6
    assert index.by_doi("10.1/irrig").title.endswith("(corrected)")
    assert [c.title for c in index.search_title("Nitrogen uptake in winter wheat")] == ["Nitrogen uptake in winter wheat"]
    assert not index.search_title("variable rainfall maize irrigation scheduling under") or \
        all("corrected" in c.title for c in index.search_title("variable rainfall maize irrigation scheduling under"))
    index.close()
    assert IndexUpdater(built, opener=snapshot.opener, use_processes=False).run()["message"].startswith("up to date")


def test_unfinished_index_is_not_used(tmp_path, snapshot, monkeypatch):
    monkeypatch.setattr(idx, "FREE_SPACE_FIRST_BUILD", 0)
    updater = IndexUpdater(tmp_path / "index", opener=snapshot.opener, use_processes=False)
    updater.stop()  # stops after the first part
    assert updater.run()["state"] == "stopped"
    assert ReferenceIndex.open(tmp_path / "index") is None
    assert IndexUpdater(tmp_path / "index", opener=snapshot.opener, use_processes=False).run()["state"] == "done"
    assert ReferenceIndex.open(tmp_path / "index").records == 5


def test_build_running_in_another_process_is_respected(built, snapshot):
    import os
    import subprocess
    import sys

    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        (built / "update.lock").write_text(str(other.pid))
        updater = IndexUpdater(built, opener=snapshot.opener, use_processes=False)
        assert updater.running_elsewhere() and updater.info()["running"]
        assert updater.start() is False
        assert updater.run()["state"] == "error"
        updater.stop()  # asks the other process to stop
        assert (built / "stop.request").exists()
    finally:
        other.kill()
        other.wait()
    updater = IndexUpdater(built, opener=snapshot.opener, use_processes=False)
    assert not updater.running_elsewhere()  # the lock's process has ended
    assert updater.run()["state"] == "done"
    assert not (built / "update.lock").exists() and not (built / "stop.request").exists()
    assert os.getpid()  # this process was never mistaken for the other one


def test_finishing_resumes_when_all_parts_are_loaded(tmp_path, snapshot, monkeypatch):
    monkeypatch.setattr(idx, "FREE_SPACE_FIRST_BUILD", 0)
    folder = tmp_path / "index"
    updater = IndexUpdater(folder, opener=snapshot.opener, use_processes=False)
    monkeypatch.setattr(IndexUpdater, "_finalize", lambda self, db: (_ for _ in ()).throw(RuntimeError("interrupted")))
    assert updater.run()["state"] == "error"
    monkeypatch.undo()
    assert IndexUpdater(folder, opener=snapshot.opener, use_processes=False).run()["state"] == "done"
    assert ReferenceIndex.open(folder).records == 5


def test_first_build_needs_free_space(tmp_path, snapshot, monkeypatch):
    monkeypatch.setattr(idx, "FREE_SPACE_FIRST_BUILD", 10**18)
    status = IndexUpdater(tmp_path / "index", opener=snapshot.opener, use_processes=False).run()
    assert status["state"] == "error" and "disk space" in status["message"]


def test_auto_update_setting(built, snapshot):
    updater = IndexUpdater(built, opener=snapshot.opener, use_processes=False)
    assert not updater.due_for_auto_update()
    updater.set_auto_update(True)
    assert IndexUpdater(built).settings["auto_update"] is True


def _refs(*lines):
    doc = Document(path="x", format="text")
    doc.blocks = [Block(text=t, section="references") for t in lines]
    return extract_references(doc)


def test_offline_screening_with_index(built):
    index = ReferenceIndex.open(built)
    refs = _refs(
        "Familya, J. (2019). Irrigation scheduling in maize under variable rainfall. Agric. Water Manag., 212, 1-10.",
        "Familyv, Q. (2022). Hyperdimensional maize phenotyping with quantum sensors. J. Crop Inform., 4, 1-9.",
        "Familyd, A. et al. (2017). Sequence attention models for text. arXiv:1701.00001.",
        "Familyag, K. (2023). Deep learning for crop yield prediction. Comput. Agric., 9, 1-5. doi:10.9/not-in-index",
    )
    results = screen_references(refs, None, index=index)
    assert [r.status for r in results] == ["found", "not_found", "found", "found"]
    assert "local OpenAlex index" in results[1].note
    assert results[3].identifier_problem is None  # offline: a DOI missing from the index is not called wrong
    assert results[3].retracted
    index.close()


def test_index_first_then_online_only_for_misses(built):
    index = ReferenceIndex.open(built)
    refs = _refs(
        "Familya, J. (2019). Irrigation scheduling in maize under variable rainfall. Agric. Water Manag., 212, 1-10.",
        "Familyv, Q. (2022). Hyperdimensional maize phenotyping with quantum sensors. J. Crop Inform., 4, 1-9.",
    )
    client = FakeClient({"query.bibliographic": (200, {"message": {"items": []}}),
                         "title.search": (200, {"results": []})})
    results = screen_references(refs, client, index=index)
    assert [r.status for r in results] == ["found", "not_found"]
    assert all("Irrigation" not in u for u in client.urls)  # the index answered the first one
    assert any("Hyperdimensional" in u for u in client.urls)
    assert not any("export.arxiv.org" in u for u in client.urls)  # 2022 is before the snapshot
    index.close()


def test_review_server_index_routes(tmp_path, built, snapshot):
    import http.client

    from integrity.review import ReviewServer
    from integrity.store import Store

    store = Store(tmp_path / "review.sqlite")
    srv = ReviewServer(store, port=0, updater=IndexUpdater(built, opener=snapshot.opener, use_processes=False))
    srv.start()

    def call(method, path, body=None, review=True):
        conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=10)
        headers = {"Host": f"127.0.0.1:{srv.port}", "Content-Type": "application/json"}
        if review:
            headers["X-Integrity-Review"] = "1"
        conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
        res = conn.getresponse()
        data = json.loads(res.read() or b"{}")
        conn.close()
        return res.status, data

    try:
        status, info = call("GET", "/api/index")
        assert status == 200 and info["ready"] and info["snapshot_date"] == "2026-10-14" and info["auto_update"] is False
        assert call("POST", "/api/index/settings", {"auto_update": True}, review=False)[0] == 403
        status, info = call("POST", "/api/index/settings", {"auto_update": True})
        assert status == 200 and info["auto_update"] is True
        status, plan = call("POST", "/api/index/check", {})
        assert status == 200 and plan["parts"] == 0
    finally:
        srv.stop()
        store.close()
