# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the tool says about a paper's standing: cell-line identity statements, PubPeer answers, and notices."""
from __future__ import annotations

import io
import urllib.error

import pytest

from conftest import by_category
from integrity.check import check_file
from integrity.detectors import celllines
from integrity.dossier import curate_issues
from integrity.links import identifiers
from integrity.model import Block, Document, Strength
from integrity.parse import load_document
from integrity.references import pubpeer
from integrity.ruleset import load_rules
from integrity.store import Store


def lines(*texts: str) -> dict[str, bool]:
    """Cell lines found in a paper with these paragraphs, and whether the paper states the problem."""
    doc = Document(path="p.xml", format="jats", blocks=[Block(text=t) for t in texts])
    return {f.details["cell_line"]: f.details["acknowledged"] for f in celllines.detect(doc, load_rules())}


@pytest.mark.parametrize("sentence", [
    "All cells were authenticated by STR profiling.",
    "All cell lines were authenticated by STR profiling and tested for mycoplasma contamination.",
    "No cross-contamination of human cells was detected by STR analysis.",
    "A new tip was used for each well to prevent cross-contamination.",
    "None of the cell lines used here is listed as misidentified by ICLAC.",
])
def test_authentication_statements_do_not_count_as_stating_the_problem(sentence):
    assert lines("SMMC-7721 cells were cultured in DMEM. " + sentence) == {"SMMC-7721": False}


@pytest.mark.parametrize("sentence", [
    "SMMC-7721 is listed by ICLAC as misidentified.",
    "SMMC-7721 cells have been shown to be HeLa derivatives.",
    "These cells are, however, contaminated with HeLa cells.",
])
def test_statement_about_the_line_lowers_the_finding(sentence):
    assert lines("SMMC-7721 cells were cultured in DMEM. " + sentence) == {"SMMC-7721": True}


def test_statement_counts_only_for_the_lines_it_names():
    found = lines("BGC-823 and MGC-803 cells were cultured in RPMI-1640.", "BGC-823 is known to be HeLa.")
    assert found == {"BGC-823": True, "MGC-803": False}


@pytest.mark.parametrize("text", [
    "HCT-8, HNE-1, CNE-2Z, TAD-2 and JHU-011 cells were cultured in DMEM.",
    "NF-KB signalling was measured in HepG2 cells.",
    "CHO-K1 cells were transfected; thyroid tissue was stained.",
    "TAK1_FL and FL-WT constructs were expressed in HCC cell lines.",
    "WISH was used to stain zebrafish embryos injected with tumour cells.",
    "The BTB domain of SPOP binds its substrates in carcinoma cells.",
    "Cells were analysed with GAPDH primers 5'-CTGACTTCAACAGCGAC ACC-3' in adenoid cystic carcinoma.",
])
def test_lines_without_a_registration_and_look_alikes_are_not_reported(text):
    assert lines(text) == {}


def test_short_names_are_still_found_where_they_are_the_cell_line():
    assert lines("Human thyroid cancer cell lines BCPAP, K1 and TPC-1 were cultured in RPMI-1640.") == {"K1": False}
    assert lines("Adenoid cystic carcinoma ACC-2 cells were cultured in DMEM.") == {"ACC-2": False}


def busy(status: int = 429, after: str | None = None) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://pubpeer.com", status, "Too Many Requests",
                                  {"Retry-After": after} if after else {}, io.BytesIO())


def test_pubpeer_request_is_repeated_when_refused(monkeypatch):
    waits: list[float] = []
    monkeypatch.setattr(pubpeer.time, "sleep", waits.append)
    answers = [busy(), busy(after="7"), {"feedbacks": [{"id": "10.1000/a", "total_comments": 2, "url": "https://pubpeer.com/x"}]}]

    def post(_url, _payload, timeout=15.0):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    assert pubpeer.lookup_dois(["10.1000/A"], opener=post)["10.1000/a"]["total_comments"] == 2
    assert waits == [5.0, 7.0]


def test_pubpeer_silence_is_not_reported_as_no_comments(monkeypatch):
    monkeypatch.setattr(pubpeer.time, "sleep", lambda _s: None)

    def refuse(_url, _payload, timeout=15.0):
        raise busy()

    with pytest.raises(pubpeer.PubPeerUnavailable) as caught:
        pubpeer.lookup_dois(["10.1000/a"], opener=refuse)
    assert caught.value.unanswered == ["10.1000/a"]

    doc = Document(path="p.pdf", format="pdf", blocks=[Block(text="DOI: 10.1000/a", page=1)])
    assert pubpeer.check_pubpeer(doc, opener=refuse) == []
    assert len(doc.warnings) == 1 and "own DOI" in doc.warnings[0]


def test_pubpeer_keeps_the_answers_it_got(monkeypatch):
    monkeypatch.setattr(pubpeer.time, "sleep", lambda _s: None)
    monkeypatch.setattr(pubpeer, "BATCH_SIZE", 1)

    def post(_url, payload, timeout=15.0):
        if payload["dois"] == ["10.1000/b"]:
            raise busy(503)
        return {"feedbacks": [{"id": payload["dois"][0], "total_comments": 1}]}

    with pytest.raises(pubpeer.PubPeerUnavailable) as caught:
        pubpeer.lookup_dois(["10.1000/a", "10.1000/b"], opener=post)
    assert list(caught.value.hits) == ["10.1000/a"] and caught.value.unanswered == ["10.1000/b"]


def jats(path, related: str = "", title: str = "A study of cells", article_type: str = "research-article"):
    path.write_text(f'''<article article-type="{article_type}" xmlns:xlink="http://www.w3.org/1999/xlink"><front><article-meta>
<article-id pub-id-type="doi">10.1000/own</article-id><title-group><article-title>{title}</article-title></title-group>{related}
</article-meta></front><body><p>Earlier work (10.1000/other) is discussed. SMMC-7721 cells were cultured in DMEM.</p></body></article>''',
                    encoding="utf-8")
    return path


def related(kind: str, target: str = "PMC123") -> str:
    return f'<related-article related-article-type="{kind}" ext-link-type="pmc" xlink:href="{target}"/>'


def test_own_doi_of_jats_comes_from_its_field(tmp_path):
    assert identifiers(load_document(jats(tmp_path / "a.xml")))["doi"] == "10.1000/own"


def test_notices_in_the_file_are_reported(tmp_path):
    rules = load_rules()

    def notice(name: str, *args, **kwargs):
        return by_category(check_file(jats(tmp_path / name, *args, **kwargs), rules, tools=["publication-notices"]), "publication_notice")

    (found,) = notice("retracted.xml", related("retraction-forward"))
    assert found["strength"] == Strength.STRONG.value and "PMC123" in found["evidence"]
    (found,) = notice("corrected.xml", related("correction-forward"))
    assert found["strength"] == Strength.INFO.value and found["details"]["notice"] == "correction"
    (found,) = notice("title.xml", title="RETRACTED ARTICLE: A study of cells")
    assert found["details"]["notice"] == "retraction"
    assert notice("plain.xml", related("preprint")) == []
    assert notice("is_a_notice.xml", related("retracted-article"), title="Retraction: A study", article_type="retraction") == []
    assert notice("about.xml", title="Retracted papers and how they are cited") == []
    assert notice("expression.xml", title="Expression of BRCA1 in cells") == []


def test_curate_marks_unanswered_papers_and_takes_the_status_from_the_notice(tmp_path, monkeypatch):
    monkeypatch.setattr(pubpeer.time, "sleep", lambda _s: None)
    path = jats(tmp_path / "article.xml", related("retraction-forward"))
    with Store(tmp_path / "src.sqlite") as store:
        pid = store.add_report(check_file(path, load_rules(), tools=["cell-lines", "publication-notices"]))
        for f in store.paper(pid)["report"]["findings"]:
            store.set_verdict(pid, f["key"], "confirmed")

    def refuse(_url, _payload, timeout=15.0):
        raise busy()

    catalog = curate_issues(tmp_path / "src.sqlite", tmp_path / "out", pubpeer=True, pubpeer_opener=refuse)
    (record,) = catalog["issues"]
    assert record["pubpeer_status"] == "lookup_failed"
    assert record["manuscript_status"] == "retracted"
