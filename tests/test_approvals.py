# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reused ethics approval numbers and trial registrations that belong to another study."""
from __future__ import annotations

from dataclasses import replace

import pytest

from conftest import by_category
from integrity import approvals
from integrity.approvals import distinctive, extract, number_key, scope
from integrity.check import check_document, check_file
from integrity.harvest.run import replay_captured, worker_check_with_capture
from integrity.model import Block, Document, Strength
from integrity.references.approval_lookup import LookupUnavailable, look_up
from integrity.references.http import FakeClient
from integrity.ruleset import load_rules
from integrity.store import Store
from integrity.tools import TOOLS, select

INSTITUTE = "University, Department of Microbiology, Northbridge, France"


def document(*texts: str, title: str = "A study", abstract: str = "", place: str = INSTITUTE, article_type: str = "research-article"):
    return Document(path="p.xml", format="jats", title=title, abstract=abstract, blocks=[Block(text=t) for t in texts],
                    metadata={"affiliations": [place], "article_type": article_type})


def numbers(*texts: str) -> dict[str, str]:
    found = extract(document(*texts))
    return {r.key: r.kind for r in found.records} if found else {}


# Reading the numbers --------------------------------------------------------------------------

@pytest.mark.parametrize("sentence, key", [
    ("The study was approved by the ethics committee of the IR-48 under number 20-042.", "20-042"),
    ("The local ethics committee approved the study (agreement 2021–019).", "2021-019"),
    ("The protocol was approved by the Ethics Committee of the hospital (No.102030-4-2108*).", "102030-4-2108"),
    ("The approval numbers of the ethics committee for human specimens is 102030-4-2108*, as stated.", "102030-4-2108"),
    ("Approved by the Ethics Committee of the hospital (Approval No. EC-2021(AB)-209).", "EC-2021-AB-209"),
    ("Approved by the Institutional Review Board of the hospital (approval No. [2021]034).", "2021-034"),
    ("Ethical approval was obtained from the review board (2018-L055) and all patients gave consent.", "2018-L055"),
])
def test_approval_numbers_are_read_whole(sentence, key):
    assert numbers(sentence) == {key: "human"}


def test_number_in_the_sentence_after_the_committee():
    assert numbers("The work was reviewed by the ethics committee. The approval number is 2024-K117.") == {"2024-K117": "human"}


def test_animal_and_human_approvals_are_told_apart():
    found = numbers("Use of patient samples was approved by the ethics committee (KY-2021-101), and animal experiments were "
                    "approved by the Animal Care and Use Committee (approval No. SYXY-2021-202).",
                    "Mice were used as approved by the Animal Care and Use Committee of the hospital (IRB number B-2019-003).")
    assert found == {"KY-2021-101": "human", "SYXY-2021-202": "animal", "B-2019-003": "animal"}


@pytest.mark.parametrize("sentence", [
    "Animal experiments followed Directive 2010/63/EU and were approved by the ethics committee.",
    "Animals were handled under the care guide (publication No. 85-23, revised 1996) and the ethics committee's rules.",
    "The ethics committee approved the study, which ran from 2015-2019 and enrolled 1250 patients.",
    "The study was approved by the ethics committee on 12/05/2019.",
    "The study was approved by the ethics committee and funded by the the foundation (grant No. 81972345).",
    "Sections were stained with Marker A (cat. AB-12345, 1:500).",
    "Mice for the animal experiments were treated with Compound B (lot BX-0146).",
    "The review board (IRB00001052) and its assurance (FWA00004567) approved the study.",
    "Samples were collected from 2019 onwards.",
])
def test_other_numbers_are_not_taken_for_approvals(sentence):
    assert numbers(sentence) == {}


def test_references_are_not_read():
    doc = document("Nothing here.")
    doc.blocks.append(Block(text="Approved by the ethics committee under number 20-042.", section="references"))
    assert extract(doc) is None


def test_supplier_and_resource_are_recognised():
    found = extract(document(
        "Tissue arrays were approved by the Ethics Committee of a supplier LLC (number ABCD-BA-22101102).",
        "A public cohort has approval from the research ethics committee (11/NW/0000)."))
    assert {r.key: r.origin for r in found.records} == {"ABCD-BA-22101102": "supplier", "11-NW-0000": "public"}
    cohort = extract(document("This retrospective cohort study was approved by the ethics committee (number 2021-024)."))
    assert [r.origin for r in cohort.records] == [""]


def test_number_spellings_agree():
    assert number_key("2021–019") == number_key("2021.019") == number_key("2021/019") == "2021-019"
    assert not distinctive("2021-019")
    assert distinctive("SUPP-BA-22101102")


def test_own_registration_is_told_from_trials_discussed():
    own = extract(document("This trial was registered at ClinicalTrials.gov (NCT01234567)."))
    other = extract(document("Compound X is in a phase II study in solid tumours (ClinicalTrials.gov identifier: NCT09876543)."))
    review = extract(document("The trial was registered (NCT01234567).", title="Statins: a systematic review"))
    many = extract(document(*(f"This trial was registered as NCT0000000{i}." for i in range(5))))
    assert [r.own for r in own.records] == [True]
    assert not any(r.own for found in (other, review, many) for r in found.records)


# Scope ----------------------------------------------------------------------------------------

def test_scope_needs_more_than_one_paper_per_value():
    narrow = scope([("Blood biomarkers in serum", "Blood of patients in Canada")] * 9 + [("Urine of one child in Brazil", "")])
    assert narrow["wide"] == []
    wide = scope([("Blood markers, Brazil", "")] * 3 + [("Skin flora, Canada", "")] * 3 + [("Urine culture, Japan", "")] * 3)
    assert wide["wide"] == ["samples", "countries"]
    assert wide["countries"] == {"Brazil": 3, "Canada": 3, "Japan": 3}


# In a collection ------------------------------------------------------------------------------

def jats(path, title, abstract, statement, place="Northbridge"):
    path.write_text(
        f"""<article article-type="research-article"><front><article-meta><title-group><article-title>{title}</article-title>
        </title-group><aff>University, {place}, France</aff><abstract><p>{abstract}</p></abstract></article-meta></front>
        <body><sec><title>Methods</title><p>{statement}</p></sec></body></article>""", encoding="utf-8")
    return path


TOPICS = [("Blood markers in Brazil", "Blood samples of children."), ("Skin flora in Canada", "Skin swabs of women."),
          ("Urine culture in Japan", "Urine of patients."), ("Blood cells in Brazil", "Blood of healthy volunteers."),
          ("Skin microbes in Canada", "Skin samples."), ("Urine microbes in Japan", "Urine samples.")]
STATEMENT = "The study was approved by the ethics committee under number 20-042."


def fill(store, tmp_path, statement=STATEMENT, places=("Northbridge",) * 6, **kwargs):
    ids = []
    for i, ((title, abstract), place) in enumerate(zip(TOPICS, places)):
        path = jats(tmp_path / f"{i}.xml", title, abstract, statement, place)
        ids.append(store.add_report(check_file(path, load_rules(), collection=store, approvals=True, **kwargs)))
    store.refresh_approvals()
    return ids


def test_off_by_default(tmp_path):
    assert not TOOLS["study-approvals"].default
    assert "study-approvals" not in [t.name for t in select()]
    with Store(tmp_path / "r.sqlite") as store:
        ids = [store.add_report(check_file(jats(tmp_path / f"{i}.xml", *t, STATEMENT), load_rules(), collection=store))
               for i, t in enumerate(TOPICS)]
        for pid in ids:
            report = store.paper(pid)["report"]
            assert "study-approvals" not in report["tools"]
            assert not by_category(report, "approval_number_reuse")


def test_number_shared_by_different_studies_is_reported_on_each(tmp_path):
    with Store(tmp_path / "r.sqlite") as store:
        for pid in fill(store, tmp_path):
            (found,) = by_category(store.paper(pid)["report"], "approval_number_reuse")
            assert found["details"]["local_papers"] == 6
            assert found["tool"] == "study-approvals"
            assert found["strength"] == Strength.WEAK.value  # a count of papers alone is never more than weak
            assert "countries" in found["details"]["scope"]["wide"]


def test_short_number_of_unrelated_institutions_is_not_linked(tmp_path):
    with Store(tmp_path / "r.sqlite") as store:
        places = ("Northbridge", "Osaka", "Boston", "Leipzig", "Toronto", "Lisbon")
        for pid in fill(store, tmp_path, places=places):
            assert not by_category(store.paper(pid)["report"], "approval_number_reuse")


def test_supplier_number_is_not_reported(tmp_path):
    statement = "The arrays were approved by the Ethics Committee of a supplier LLC (number SUPP-BA-22101102)."
    with Store(tmp_path / "r.sqlite") as store:
        for pid in fill(store, tmp_path, statement):
            assert not by_category(store.paper(pid)["report"], "approval_number_reuse")


def test_adding_a_paper_does_not_rewrite_the_others(tmp_path, monkeypatch):
    with Store(tmp_path / "r.sqlite") as store:
        refreshed = []
        original = store._refresh
        monkeypatch.setattr(store, "_refresh", lambda sha: (refreshed.append(sha), original(sha)))
        path = jats(tmp_path / "first.xml", "Skin flora", "", STATEMENT)
        store.add_report(check_file(path, load_rules(), collection=store, tools=["study-approvals"]))
        for i, topic in enumerate(TOPICS):
            path = jats(tmp_path / f"{i}.xml", *topic, STATEMENT)
            store.add_report(check_file(path, load_rules(), collection=store, tools=["study-approvals"]))
        assert refreshed == []
        assert store.refresh_approvals() == 6  # each once; the last one was stored up to date
        assert len(refreshed) == 6
        assert store.refresh_approvals() == 0


def test_rechecking_without_the_number_withdraws_the_finding(tmp_path):
    with Store(tmp_path / "r.sqlite") as store:
        ids = fill(store, tmp_path)
        shas = [store.paper(i)["report"]["file"]["sha256"] for i in ids]
        for sha in shas[2:]:
            store.index_approvals(sha, None, sha)
        assert store.refresh_approvals() == 5
        assert not by_category(store.paper(ids[0])["report"], "approval_number_reuse")


def test_worker_processes_hand_the_numbers_over(tmp_path):
    with Store(tmp_path / "r.sqlite") as store:
        ids = []
        for i, topic in enumerate(TOPICS):
            path = jats(tmp_path / f"{i}.xml", *topic, STATEMENT)
            report, captured = worker_check_with_capture(str(path), (), (), None, None, None, None, False, True)
            replay_captured(store, captured)
            ids.append(store.add_report(report))
        store.refresh_approvals()
        assert by_category(store.paper(ids[0])["report"], "approval_number_reuse")


# Lookups --------------------------------------------------------------------------------------

def hit(title, place="Northbridge", kind="Journal Article"):
    return {"title": title, "abstractText": "", "affiliation": f"University, {place}", "pubTypeList": {"pubType": [kind]}, "pubYear": "2019"}


def answer(n):
    results = [hit(TOPICS[i % len(TOPICS)][0]) for i in range(n)] + [hit("Retraction: Blood markers", kind="Retraction of Publication")]
    return {"hitCount": len(results), "resultList": {"result": results}}


def looked_up(payload, *texts, **kwargs):
    paper = extract(document(*(texts or (STATEMENT,)), **kwargs))
    record = paper.records[0]
    return paper, record, look_up(FakeClient(payload), record, paper)


def test_literature_count_takes_the_institution_and_leaves_notices_out():
    _paper, _record, data = looked_up({'"20-042" AND AFF:"northbridge"': (200, answer(40))})
    assert data["place"] == "northbridge"
    assert data["papers"] == 40


def test_second_place_name_is_tried_when_the_first_finds_nothing():
    paper = extract(document(STATEMENT, place="Institute, Northbridge, France"))
    paper = replace(paper, places=("quelconque", "northbridge", "westport"))
    nothing = {"hitCount": 0, "resultList": {"result": []}}
    client = FakeClient({"quelconque": (200, nothing), "northbridge": (200, answer(12))})
    data = look_up(client, paper.records[0], paper)
    assert (data["place"], data["papers"], client.requests) == ("northbridge", 12, 2)


def test_the_town_of_the_committee_comes_first():
    doc = document("Approved by the Ethics Committee of Hospital A, Lyon (number 2021-K125).")
    doc.metadata["affiliations"] = ["Department of Vascular Surgery, Hospital B, Nantes, France", "Hospital A, Lyon, France"]
    assert extract(doc).places[0] == "lyon"
    doc.metadata["affiliations"] = ["1https://ror.org/00xx00000grid.111111.10000 0001 0000 0001Department of Family Medicine, University B, Nantes, France"]
    doc.blocks = [Block(text="Approved by the institutional ethics committee (number 2021-K125).")]
    assert extract(doc).places[0] == "nantes"


def test_lookups_per_run_are_limited_and_shared_numbers_go_first(tmp_path):
    with Store(tmp_path / "r.sqlite") as store:
        single = jats(tmp_path / "single.xml", "Skin flora", "", "Approved by the ethics committee under number 2019-555.")
        store.add_report(check_file(single, load_rules(), collection=store, approvals=True))
        fill(store, tmp_path)
        client = FakeClient({"europepmc": (200, answer(40))})
        result = store.look_up_approvals(client, limit=1)
        assert (result["looked_up"], result["left"]) == (1, 1)
        assert "20-042" in client.urls[0]
        assert store.look_up_approvals(client, limit=1)["left"] == 0


def test_wide_use_in_the_literature_is_moderate_and_narrow_use_is_only_noted():
    paper, record, data = looked_up({"europepmc": (200, answer(40))})
    (found,) = approvals.findings(paper, {}, {record.key: data})
    assert found.strength == Strength.MODERATE
    assert "40 papers in Europe PMC" in found.title
    assert "One approval can properly cover several papers" in found.explanation
    assert found.explanation.startswith("These papers cover")
    (found,) = approvals.findings(paper, {}, {record.key: {**data, "papers": 180}})
    assert found.details["papers_read"] == 40
    assert found.explanation.startswith("The titles and abstracts of 40 of them name")
    same = {"hitCount": 40, "resultList": {"result": [hit("Gastric cancer genes")] * 40}}
    paper, record, data = looked_up({"europepmc": (200, same)})
    (found,) = approvals.findings(paper, {}, {record.key: data})
    assert found.strength == Strength.INFO


def test_no_answer_is_not_taken_for_no_use(tmp_path):
    with pytest.raises(LookupUnavailable):
        looked_up({"europepmc": (503, "")})
    with Store(tmp_path / "r.sqlite") as store:
        fill(store, tmp_path)
        result = store.look_up_approvals(FakeClient({"europepmc": (503, "")}))
        assert (result["looked_up"], result["unanswered"]) == (0, 1)
        assert store.look_up_approvals(FakeClient({"europepmc": (200, answer(40))}))["looked_up"] == 1


def test_one_lookup_serves_every_paper_giving_the_number(tmp_path):
    client = FakeClient({"europepmc": (200, answer(40))})
    with Store(tmp_path / "r.sqlite") as store:
        ids = fill(store, tmp_path)
        assert store.look_up_approvals(client)["looked_up"] == 1
        assert client.requests == 1
        for pid in ids:
            (found,) = by_category(store.paper(pid)["report"], "approval_number_reuse")
            assert found["strength"] == Strength.MODERATE.value
        assert store.look_up_approvals(client)["numbers"] == 0  # kept in the database


REGISTERED = "This trial was registered at ClinicalTrials.gov (NCT01234567)."
ABSTRACT = ("Blood pressure was measured in adults with mild hypertension before and after dietary salt "
            "reduction in outpatient clinics, and compared with matched controls by ambulatory monitoring.")


def record_of(title, *conditions):
    return {"protocolSection": {"identificationModule": {"officialTitle": title}, "conditionsModule": {"conditions": list(conditions)}}}


@pytest.mark.parametrize("payload, expected", [
    ((404, ""), "missing"),
    ((200, record_of("Inhaled bronchodilator therapy in persistent asthma", "Asthma")), "different"),
    ((200, record_of("Dietary salt reduction for mild hypertension", "Hypertension")), "same"),
    ((200, record_of("Extension", "Pain")), "unclear"),
])
def test_registry_record_is_compared_with_the_paper(payload, expected):
    paper, record, data = looked_up({"clinicaltrials.gov": payload}, REGISTERED, title="Salt reduction in mild hypertension", abstract=ABSTRACT)
    assert data["registry"] == expected
    found = approvals.findings(paper, {}, {record.key: data})
    assert [f.category for f in found] == (["trial_registration_mismatch"] if expected in ("missing", "different") else [])
    assert all(f.strength == Strength.WEAK for f in found)


def test_single_paper_is_looked_up_at_once():
    client = FakeClient({"europepmc": (200, answer(40))})
    report = check_document(document(STATEMENT), load_rules(), approvals=True, approval_client=client)
    assert len(by_category(report, "approval_number_reuse")) == 1
    failed = check_document(document(STATEMENT), load_rules(), approvals=True, approval_client=FakeClient({"europepmc": (500, "")}))
    assert not by_category(failed, "approval_number_reuse")
    assert any("not looked up" in w for w in failed["warnings"])
    idle = check_document(document(STATEMENT), load_rules(), approvals=True)
    assert idle["tools"]["study-approvals"]["status"] == "not run"


def test_check_refuses_offline(tmp_path):
    from integrity.cli import main

    with pytest.raises(SystemExit, match="review"):
        main(["check", str(jats(tmp_path / "a.xml", *TOPICS[0], STATEMENT)), "--approvals", "--offline"])
