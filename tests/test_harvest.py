# SPDX-License-Identifier: AGPL-3.0-or-later
"""Harvesting: JATS parsing, arXiv and PMC searches, the job queue and the batch runner."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from integrity.harvest import FetchFailed, arxiv, pmc, run_jobs
from integrity.parse import detect_format, load_document
from integrity.references import extract_references
from integrity.ruleset import load_rules
from integrity.store import Store

JATS = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE article PUBLIC "-//TEST//DTD JATS (Z39.96) Journal Archiving and Interchange DTD v1.3 20210610//EN" "JATS-archivearticle1-3.dtd">
<article xmlns:xlink="http://www.w3.org/1999/xlink" xmlns:mml="http://www.w3.org/1998/Math/MathML" article-type="research-article">
<front><article-meta>
  <title-group><article-title>Root exudates and soil microbes</article-title></title-group>
  <abstract><p>We study root exudates in maize.</p></abstract>
</article-meta></front>
<body>
  <sec><title>Methods</title>
    <p>Samples were taken with counterfeit consciousness models <inline-formula><mml:math><mml:mi>x</mml:mi></mml:math></inline-formula> daily.</p>
    <fig><caption><p>Figure 1. Sampling sites.</p></caption></fig>
  </sec>
</body>
<back>
  <ack><p>We thank the field team.</p></ack>
  <fn-group><fn><p>ChatGPT was used to improve the language of this manuscript.</p></fn></fn-group>
  <ref-list><title>References</title>
    <ref id="r1"><element-citation publication-type="journal">
      <person-group person-group-type="author"><name><surname>Familyc</surname><given-names>P</given-names></name></person-group>
      <article-title>Deep learning</article-title><source>J Agron</source><year>2015</year><volume>521</volume><fpage>436</fpage>
      <pub-id pub-id-type="doi">10.1000/jex.14539</pub-id><pub-id pub-id-type="pmid">12345678</pub-id>
    </element-citation></ref>
    <ref id="r2"><mixed-citation publication-type="journal">Familya J. Irrigation scheduling in maize under variable rainfall. <source>Agric Water Manag</source>. 2019;212:1-10.</mixed-citation></ref>
  </ref-list>
</back>
</article>"""


def test_jats_document_and_references(tmp_path):
    path = tmp_path / "article.xml"
    path.write_text(JATS, encoding="utf-8")
    assert detect_format(path) == "jats"
    doc = load_document(path)
    assert doc.format == "jats" and doc.title == "Root exudates and soil microbes"
    texts = [b.text for b in doc.blocks if b.section == "body"]
    assert any("counterfeit consciousness" in t and "mml" not in t for t in texts)
    assert "Figure 1. Sampling sites." in texts and any("ChatGPT was used" in t for t in texts)
    methods = next(b for b in doc.blocks if "counterfeit" in b.text)
    assert methods.source == "Methods"
    refs = extract_references(doc)
    assert len(refs) == 2
    assert refs[0].doi == "10.1000/jex.14539" and refs[0].pmid == "12345678" and refs[0].title == "Deep learning"
    assert refs[0].title_given and refs[0].years == [2015]
    assert refs[1].title and "Irrigation scheduling" in refs[1].title
    assert "Methods" in texts  # section titles are text too


def test_chatbot_text_left_as_a_jats_section_heading_is_found(tmp_path):
    from integrity.detectors import leftover

    path = tmp_path / "article.xml"
    path.write_text(
        '<article><front><article-meta><title-group><article-title>Sample measurements</article-title></title-group>'
        '</article-meta></front><body><sec><title>Regenerate Response</title><p>According to most previous studies, '
        'the dosage ranges from 50 to 200 units.</p></sec></body></article>', encoding="utf-8")
    found = leftover.detect(load_document(path), load_rules())
    assert found and found[0].strength.value == "strong" and "Regenerate" in found[0].title


class FakeFetcher:
    """Pages by URL substring; downloads write the given bytes."""

    def __init__(self, pages: dict[str, str | bytes]):
        self.pages = pages
        self.urls: list[str] = []
        self.bytes = 0

    def _find(self, url):
        self.urls.append(url)
        for key, value in self.pages.items():
            if key in url:
                return value
        raise FetchFailed("HTTP 404")

    def text(self, url):
        value = self._find(url)
        return value.decode() if isinstance(value, bytes) else value

    def download(self, url, dest: Path):
        value = self._find(url)
        data = value if isinstance(value, bytes) else value.encode()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        self.bytes += len(data)
        return len(data)


ATOM = """<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom"
 xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"><opensearch:totalResults>2</opensearch:totalResults>
<entry><id>http://arxiv.org/abs/2611.00001v1</id><title>A  study of
 maize roots</title><published>2026-11-02T10:00:00Z</published><arxiv:doi>10.1/x</arxiv:doi></entry>
<entry><id>http://arxiv.org/abs/2611.00002v2</id><title>Another paper</title><published>2026-11-03T10:00:00Z</published></entry>
</feed>"""


def test_arxiv_query_and_search():
    q = arxiv.build_query("maize roots", ["q-bio.GN", "cs.CL"], date(2026, 11, 1), date(2026, 11, 7))
    assert q == "all:maize AND all:roots AND (cat:q-bio.GN OR cat:cs.CL) AND submittedDate:[202611010000 TO 202611072359]"
    assert arxiv.build_query("ti:transformer AND abs:maize", [], None, None) == "(ti:transformer AND abs:maize)"
    with pytest.raises(ValueError):
        arxiv.build_query(None, [], None, None)
    works = list(arxiv.search(FakeFetcher({"export.arxiv.org/api/query": ATOM}), "maize", limit=10))
    assert [w.key for w in works] == ["arxiv:2611.00001v1", "arxiv:2611.00002v2"]
    assert works[0].title == "A study of maize roots" and works[0].doi == "10.1/x" and works[0].published == "2026-11-02"
    assert works[0].files == {"pdf": "https://export.arxiv.org/pdf/2611.00001v1",
                              "source": "https://export.arxiv.org/e-print/2611.00001v1"}


def test_pmc_search_uses_latest_version_in_bucket():
    assert pmc.build_term("root microbiome", date(2026, 11, 3), date(2026, 11, 10)) == \
        "(root microbiome) AND (open_access[Filter] OR author_manuscript[Filter]) AND 2026/11/03:2026/11/10[pmcrdat]"
    meta = {"pmcid": "PMC123", "version": 2, "doi": "10.3389/x", "title": "Soil enzymes", "license_code": "CC BY",
            "xml_url": "s3://pmc-oa-opendata/PMC123.2/PMC123.2.xml?md5=a",
            "pdf_url": "s3://pmc-oa-opendata/PMC123.2/PMC123.2.pdf?md5=b"}
    fetcher = FakeFetcher({
        "esearch.fcgi": json.dumps({"esearchresult": {"count": "1", "idlist": ["123"]}}),
        "prefix=PMC123.": "<ListBucketResult><CommonPrefixes><Prefix>PMC123.1/</Prefix></CommonPrefixes>"
                          "<CommonPrefixes><Prefix>PMC123.2/</Prefix></CommonPrefixes></ListBucketResult>",
        "PMC123.2/PMC123.2.json": json.dumps(meta),
    })
    works = list(pmc.search(fetcher, "root microbiome", limit=5))
    assert len(works) == 1 and works[0].key == "pmc:PMC123.2" and works[0].licence == "CC BY"
    assert works[0].files == {"xml": "https://pmc-oa-opendata.s3.amazonaws.com/PMC123.2/PMC123.2.xml",
                              "pdf": "https://pmc-oa-opendata.s3.amazonaws.com/PMC123.2/PMC123.2.pdf"}
    assert works[0].landing == "https://pmc.ncbi.nlm.nih.gov/articles/PMC123/"


def _work(ident, url):
    return {"key": f"arxiv:{ident}", "source": "arxiv", "ident": ident, "title": ident, "doi": None,
            "published": None, "licence": None, "landing": f"https://arxiv.org/abs/{ident}", "files": {"pdf": url}}


def test_job_queue_and_runner_keep_only_flagged_files(tmp_path):
    store = Store(tmp_path / "review.sqlite")
    flagged = "A study.\n\nWe trained counterfeit consciousness models and profound learning networks.\n\nAs an AI language model, I cannot do that.\n"
    clean = "A study.\n\nWe measured soil moisture with capacitance probes in maize fields.\n"
    works = [_work("2611.00001v1", "https://x/flagged"), _work("2611.00002v1", "https://x/clean"),
             _work("2611.00003v1", "https://x/missing")]
    assert store.add_jobs(works, "test") == 3
    assert store.add_jobs(works[:1], "test") == 0  # known works are not queued twice
    fetcher = FakeFetcher({"https://x/flagged": flagged, "https://x/clean": clean})
    seen = []
    counts = run_jobs(store, fetcher, load_rules(), tmp_path / "papers", {"pdf"}, keep="flagged",
                      report=lambda n, total, w, status, note: seen.append((w["key"], status)))
    assert counts == {"done": 2, "failed": 1} and len(seen) == 3
    assert (tmp_path / "papers" / "arxiv" / "2611.00001v1" / "paper.pdf").exists()
    assert not (tmp_path / "papers" / "arxiv" / "2611.00002v1").exists()  # nothing found: deleted
    papers = store.papers()
    assert len(papers) == 2
    report = store.paper(next(p["id"] for p in papers if "00001" in p["path"]))["report"]
    assert report["work"]["landing"] == "https://arxiv.org/abs/2611.00001v1" and report["priority"] != "none"
    # the failed job is retried on the next run, up to the retry limit
    assert [w["key"] for w in store.pending_jobs()] == ["arxiv:2611.00003v1"]
    run_jobs(store, fetcher, load_rules(), tmp_path / "papers", {"pdf"})
    run_jobs(store, fetcher, load_rules(), tmp_path / "papers", {"pdf"})
    assert store.pending_jobs() == [] and store.job_counts() == {"done": 2, "failed": 1}
    store.close()


def test_harvest_command_resumes_queued_jobs(tmp_path, monkeypatch):
    import integrity.harvest as harvest
    from integrity import cli

    store = Store(tmp_path / "review.sqlite")
    store.add_jobs([_work("2611.00009v1", "https://x/paper")], "earlier run")
    store.close()
    monkeypatch.setattr(harvest, "Fetcher", lambda: FakeFetcher({"https://x/paper": "Title\n\nPlain text about soil.\n"}))
    assert cli.main(["harvest", "--db", str(tmp_path / "review.sqlite"), "--dir", str(tmp_path / "papers")]) == 0
    store = Store(tmp_path / "review.sqlite")
    assert store.job_counts() == {"done": 1}
    store.close()


def test_references_are_checked_once_per_work_in_the_best_file(tmp_path):
    from integrity.harvest import process_job
    from integrity.references.http import FakeClient

    store = Store(tmp_path / "review.sqlite")
    text = "A study.\n\nWe measured soil moisture.\n\nReferences\n\nFamilya J. Irrigation scheduling in maize under variable rainfall. Agric Water Manag. 2019;212:1-10.\n"
    work = {"key": "pmc:PMC1.1", "source": "pmc", "ident": "PMC1.1", "files": {"xml": "https://x/xml", "pdf": "https://x/pdf"}}
    fetcher = FakeFetcher({"https://x/xml": JATS, "https://x/pdf": text})
    client = FakeClient({"filter=doi:": (200, {"message": {"items": []}}),
                         "query.bibliographic": (200, {"message": {"items": []}}),
                         "export.arxiv.org": (200, '<feed xmlns="http://www.w3.org/2005/Atom"></feed>')})
    status, _ = process_job(work, store, fetcher, load_rules(), tmp_path / "papers", {"xml", "pdf"}, "all", client)
    assert status == "done"
    checked = {store.paper(p["id"])["report"]["file"]["format"]: store.paper(p["id"])["report"]["references"]["checked"]
               for p in store.papers()}
    assert checked == {"jats": True, "text": False}
    store.close()


def test_doi_identifier_normalization_and_loading(tmp_path):
    from integrity.harvest import doi as doi_harvest

    assert doi_harvest.normalize_identifier("https://doi.org/10.1000/jex-024-00001-x") == (
        "doi",
        "10.1000/jex-024-00001-x",
    )
    assert doi_harvest.normalize_identifier("doi:10.1000/journal.ex.0000308.") == (
        "doi",
        "10.1000/journal.ex.0000308",
    )
    assert doi_harvest.normalize_identifier("PMID: 12345678") == ("pmid", "12345678")
    assert doi_harvest.normalize_identifier("https://pubmed.ncbi.nlm.nih.gov/12345678/") == ("pmid", "12345678")
    assert doi_harvest.normalize_identifier("# comment") is None

    csv_file = tmp_path / "papers.csv"
    csv_file.write_text(
        "title,doi\n"
        "Paper A,10.1000/jex.14539\n"
        "Paper B,12345678\n"
        "Duplicate,https://doi.org/10.1000/JEX.14539\n",
        encoding="utf-8",
    )
    items = doi_harvest.load_identifiers(["10.1000/journal.ex.0000308"], csv_file)
    assert items == [
        ("doi", "10.1000/journal.ex.0000308"),
        ("doi", "10.1000/jex.14539"),
        ("pmid", "12345678"),
    ]
    assert len(doi_harvest.load_identifiers(None, csv_file, limit=1)) == 1


def test_fetchpdf_bridge_and_harvest_doi_cli(tmp_path, monkeypatch):
    import types

    import numpy as np
    import pymupdf

    from integrity import cli
    from integrity.harvest import doi as doi_harvest

    # Clear error when fetchpdf is missing
    monkeypatch.setattr(doi_harvest, "is_available", lambda: False)
    with pytest.raises(SystemExit, match="pip install fetchpdf"):
        cli.main(["harvest", "doi", "--id", "10.1000/jex.14539", "--db", str(tmp_path / "missing.sqlite")])

    # Mock fetchpdf module that writes native PDF + JATS XML + numbered SI CSV + sidecar JSON + data artifacts
    captured_kwargs: dict = {}

    def fake_batch_fetch_pdfs(
        dois,
        output_dir=".",
        get_xml_or_html=False,
        prioritize_xml=False,
        pull_supplementary=False,
        download_data_artifacts=False,
        to_markdown=False,
        generate_pdf_from_xml=False,
        workers=1,
        delay=0.2,
        verbose=False,
        track_source=False,
    ):
        captured_kwargs.update(
            {
                "get_xml_or_html": get_xml_or_html,
                "pull_supplementary": pull_supplementary,
                "download_data_artifacts": download_data_artifacts,
                "to_markdown": to_markdown,
                "generate_pdf_from_xml": generate_pdf_from_xml,
            }
        )
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        stem = "10.1000_jex.14539"
        pdf_path = out / f"{stem}.pdf"
        doc = pymupdf.open()
        pg = doc.new_page()
        pg.insert_text((72, 72), "Clinical biomarker study using measured patient samples.")
        doc.save(pdf_path)
        doc.close()

        if get_xml_or_html:
            (out / f"{stem}.xml").write_text(JATS, encoding="utf-8")
        if pull_supplementary:
            vals = np.random.RandomState(42).randn(16)
            (out / f"{stem}_1.csv").write_text(
                "sample,biomarker\n" + "\n".join(f"S{i + 1},{10.0 + 2.0 * v:.5f}" for i, v in enumerate(vals)) + "\n",
                encoding="utf-8",
            )
            # Sidecar manifest JSON should be ignored by integrity
            (out / f"{stem}_linked_artifacts.json").write_text('{"files": []}', encoding="utf-8")
        if download_data_artifacts:
            ddir = out / f"{stem}_data_artifacts"
            ddir.mkdir(exist_ok=True)
            (ddir / "raw.tsv").write_text("id\tval\n1\t2.5\n", encoding="utf-8")
        return [(dois[0], True, str(pdf_path), "unpaywall")]

    fake_mod = types.SimpleNamespace(batch_fetch_pdfs=fake_batch_fetch_pdfs)
    monkeypatch.setattr(doi_harvest, "is_available", lambda: True)
    monkeypatch.setitem(__import__("sys").modules, "fetchpdf", fake_mod)

    db_path = tmp_path / "doi_review.sqlite"
    rc = cli.main(
        [
            "harvest",
            "doi",
            "--id",
            "10.1000/jex.14539",
            "--files",
            "pdf,xml,supplement,data",
            "--keep",
            "flagged",
            "--db",
            str(db_path),
            "--dir",
            str(tmp_path / "papers"),
        ]
    )
    assert rc == 0
    assert captured_kwargs == {
        "get_xml_or_html": True,
        "pull_supplementary": True,
        "download_data_artifacts": True,
        "to_markdown": False,
        "generate_pdf_from_xml": False,
    }

    with Store(db_path) as store:
        assert store.job_counts() == {"done": 1}
        papers = store.papers()
        formats = {store.paper(p["id"])["report"]["file"]["format"] for p in papers}
        assert {"pdf", "jats", "spreadsheet"} <= formats
        # PRNG hit in the numbered SI CSV (`_1.csv`) should be captured!
        all_cats = {
            f["category"]
            for p in papers
            for f in store.paper(p["id"])["report"]["findings"]
        }
        assert "prng_generated_data" in all_cats


def test_groups_recognizes_fetchpdf_flat_layout(tmp_path):
    from integrity.cli import _groups

    f_main = tmp_path / "10.1038_foo.pdf"
    f_si1 = tmp_path / "10.1038_foo_1.pdf"
    f_si2 = tmp_path / "10.1038_foo_2.xlsx"
    f_data_dir = tmp_path / "10.1038_foo_data_artifacts"
    f_data_dir.mkdir()
    f_data = f_data_dir / "dataset.xlsx"
    g_main = tmp_path / "10.1038_bar.pdf"
    g_si1 = tmp_path / "10.1038_bar_1.pdf"
    for p in (f_main, f_si1, f_si2, f_data, g_main, g_si1):
        p.write_bytes(b"placeholder")

    groups = _groups(
        [f_main, f_si1, f_si2, f_data, g_main, g_si1],
        {f_main: "pdf", f_si1: "pdf", f_si2: "spreadsheet", f_data: "spreadsheet", g_main: "pdf", g_si1: "pdf"},
    )
    assert groups[f_main] == groups[f_si1] == groups[f_si2] == groups[f_data]
    assert groups[g_main] == groups[g_si1]
    assert groups[f_main] != groups[g_main]

