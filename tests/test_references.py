# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reference screener: extraction (offline) and classification against canned service answers."""
from __future__ import annotations

import json
import urllib.parse

from integrity.check import check_file
from integrity.model import Block, Document
from integrity.parse.latex import bib_entries
from integrity.references import extract_references, reference_findings, screen_references
from integrity.references.extract import clean_doi, guess_title
from integrity.references.http import FakeClient, Response

# Extraction -------------------------------------------------------------------------------

BBL = r"""
\begin{thebibliography}{3}
\bibitem[{Familyc et~al.(2015)}]{familyc2015}
Givenh Familyc, Giveni Familyd, and Givenj Familye. 2015.
\newblock Deep learning.
\newblock \emph{J. Agron.}, 521(7553):436--444. \doi{10.1000/jex.14539}

\bibitem[{Familyf et~al.(2019)}]{familyf2019}
Givenk Familyf, Givenl Familyg, Givenm Familyh, and Givenn Familyi. 2019.
\newblock {Model-B}: Pre-training of bidirectional sequence encoders for text classification.
\newblock \emph{arXiv preprint arXiv:1801.00005}.

% \bibitem{commented}{Not a reference}
\bibitem{web}
Research Group. 2023.
\newblock {Model-4} technical report.
\newblock \url{https://example.org/research/model-4%20report}.
\end{thebibliography}
"""

BIBLATEX = r"""
\entry{familya2020}{article}{}{}
  \name{author}{2}{}{%
    {{hash=1}{family={Familya},familyi={S\bibinitperiod},given={Giveno},giveni={A\bibinitperiod}}}%
    {{hash=2}{family={Familyb},familyi={J\bibinitperiod},given={Givenc},giveni={B\bibinitperiod}}}%
  }
  \field{title}{Soil moisture sensing with capacitance probes}
  \field{journaltitle}{Agricultural Water Management}
  \field{year}{2020}
  \verb{doi}
  \verb 10.1000/agwat.2020.106000
  \endverb
\endentry
"""


def test_bbl_entries_with_fields():
    entries = bib_entries("main.bbl", BBL)
    assert len(entries) == 3
    first = entries[0]
    assert first.fields["title"] == "Deep learning"
    assert first.fields["doi"] == "10.1000/jex.14539"
    assert entries[2].fields["url"].endswith("%20report")  # % inside a URL is not a comment


def test_biblatex_entries():
    entries = bib_entries("main.bbl", BIBLATEX)
    assert len(entries) == 1
    f = entries[0].fields
    assert f["title"] == "Soil moisture sensing with capacitance probes"
    assert f["doi"] == "10.1000/agwat.2020.106000" and f["authors"] == "Familya, Familyb"


def _doc_from_bbl(text):
    doc = Document(path="x", format="latex")
    doc.bib_entries = bib_entries("main.bbl", text)
    return doc


def test_identifiers_from_bbl():
    refs = extract_references(_doc_from_bbl(BBL))
    assert refs[0].doi == "10.1000/jex.14539" and refs[0].title == "Deep learning" and refs[0].title_given
    assert refs[1].arxiv == "1801.00005" and refs[1].doi is None
    assert refs[2].looks_unverifiable


def _pdf_like(texts):
    doc = Document(path="x", format="pdf")
    doc.blocks = [Block(text=t, page=9, section="references") for t in texts]
    return doc


def test_numbered_list_split_across_blocks():
    texts = [
        "References",
        "[1] A. Familya and B. Familyb, “Soil moisture sensing with capacitance probes,” Agric. Water Manag., vol. 230, 2020. [2] C. Familyk,",
        "“Maize yield under deficit irrigation,” Field Crops Res., vol. 12, pp. 1–9, 2019. doi:10.1000/fcr.2019.01.002.",
        "[3] D. Familym, “A third paper on irrigation scheduling methods,” arXiv:2101.00001, 2021.",
    ]
    refs = extract_references(_pdf_like(texts))
    assert len(refs) == 3
    assert refs[1].doi == "10.1000/fcr.2019.01.002"
    assert refs[1].title == "Maize yield under deficit irrigation"
    assert refs[2].arxiv == "2101.00001"


def test_author_year_blocks():
    texts = [
        "Familya, J., & Familyj, A. (2019). Irrigation scheduling in maize under variable rainfall. Agricultural Water Management, 212, 1-10.",
        "Familyk, C. (2020). Capacitance probes for soil moisture. Sensors, 20(3), 100.",
    ]
    refs = extract_references(_pdf_like(texts))
    assert [r.title for r in refs] == [
        "Irrigation scheduling in maize under variable rainfall",
        "Capacitance probes for soil moisture",
    ]


def test_title_guess_styles():
    assert guess_title('A. Familya, "Deep nets for crops," in Proc. CVPR, 2019.') == "Deep nets for crops"
    assert guess_title("Givenf Familya and Giveno Familyj. 2019. Deep nets for crop yield. In Proceedings of KDD.") == "Deep nets for crop yield"
    assert clean_doi("https://doi.org/10.1000/xyz123).") == "10.1000/xyz123"
    # Springer/LNCS, alphabetic labels, "? In …" and trailing years
    assert guess_title("Familyl, J., Familym, S., Familyn, S.K.: Adaptive entropy coding for multi-scale "
                       "image compression. In: ICLR (2019)") == "Adaptive entropy coding for multi-scale image compression"
    assert guess_title("[Ref13] R. Familyt, 2013, Asymptotic bounds for stopping rules, The Math. Scientist, "
                       "Vol.38, n2, pages 111-123.") == "Asymptotic bounds for stopping rules"
    assert guess_title("Givenh Familyc, Givenk Familyf, and Giveni Familyd. How well do sequence models "
                       "generalize? In International conference on machine learning, 2023.") == "How well do sequence models generalize?"
    assert guess_title("Givenm Familyh, Givenj Familye, and Givenn Familyi. Scaling trends in preference optimization, 2023.") == \
        "Scaling trends in preference optimization"
    # Vancouver: initials without periods; the journal name must not be taken for the title
    assert guess_title("9. Familyo-Familyc S, Familyp W. Transformer-based forecasting of soil moisture. "
                       "Agricultural Water Management. 2022;265:107512.") == "Transformer-based forecasting of soil moisture"
    assert guess_title("Familyq J, Familyr R, et al. Accurate structural modelling of folded proteins. "
                       "J. Struct. Biol.. 2021;596:583-589.") == "Accurate structural modelling of folded proteins"


def test_latex_accents_in_references():
    from integrity.parse.latex import detex

    assert detex(r"Test\'{\i}ng-\~{n} and \'e-\`a") == "Testíng-ñ and é-à"
    assert detex(r"Pr\"ufung, \c{c}a, id\H{o}, Stra\ss e") == \
        "Prüfung, ça, idő, Straße"


def test_renamed_preprint_by_same_author_is_found():
    refs = _refs("Familyi, M., Familys, Y. (2024). Stepwise reasoning in sequence models: an evaluation. arXiv:2401.01113.")
    renamed = ARXIV_FOUND.replace("1801.00005v2", "2401.01113v3").replace(
        "Model-B: Pre-training of Bidirectional Sequence Encoders for Text Classification",
        "Iterative Stepwise Reasoning Evaluation in Sequence Models").replace("Givenk Familyf", "Givenn Familyi").replace("2018", "2026")
    client = FakeClient({"export.arxiv.org": (200, renamed), "filter=doi": (200, {"results": []})})
    (result,) = screen_references(refs, client)
    assert result.status == "found" and "partial" in result.note


def test_journal_record_is_not_a_match():
    refs = _refs("Familyt P, Familyu E. Hyperspectral phenotyping of nitrogen-use efficiency. Field Crops Research. 2023;290:108771.")
    journal = {"title": ["Field Crops Research"], "type": "journal", "issued": {"date-parts": [[2023]]}}
    client = FakeClient({
        "query.bibliographic": (200, {"message": {"items": [journal]}}),
        "title.search": (200, {"results": [{"display_name": "Field Crops Research", "type": "journal", "publication_year": 2023}]}),
    })
    (result,) = screen_references(refs, client)
    assert result.status == "not_found"


# Screening against canned answers --------------------------------------------------------------

def cr(title, family, year, doi):
    return {"title": [title], "author": [{"family": family}], "issued": {"date-parts": [[year]]}, "DOI": doi, "type": "journal-article"}


ARXIV_FOUND = """<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/1801.00005v2</id>
<title>Model-B: Pre-training of Bidirectional Sequence Encoders for Text Classification</title>
<published>2018-10-11T00:00:00Z</published><author><name>Givenk Familyf</name></author></entry></feed>"""
ARXIV_EMPTY = '<feed xmlns="http://www.w3.org/2005/Atom"></feed>'


def _refs(*lines):
    doc = Document(path="x", format="text")
    doc.blocks = [Block(text=t, section="references") for t in lines]
    return extract_references(doc)


def test_found_by_doi_and_arxiv():
    refs = extract_references(_doc_from_bbl(BBL))[:2]
    client = FakeClient({
        "api.crossref.org/works/10.1000/jex.14539": (200, {"message": cr("Deep learning", "Familyc", 2015, "10.1000/jex.14539")}),
        "export.arxiv.org": (200, ARXIV_FOUND),
        "api.openalex.org/works?filter=doi": (200, {"results": []}),
    })
    results = screen_references(refs, client)
    assert [r.status for r in results] == ["found", "found"]


def test_doi_of_unrelated_work_is_mismatch():
    refs = _refs("Familyk, A. (2021). Quantum entanglement in maize root signalling. J. Agron., 590, 1-5. doi:10.1000/jex.14539")
    client = FakeClient({
        "api.crossref.org/works/10.1000/jex.14539": (200, {"message": cr("Deep learning", "Familyc", 2015, "10.1000/jex.14539")}),
        "query.bibliographic": (200, {"message": {"items": [cr("Root signalling in cereals", "Familyu", 2018, "10.1/x")]}}),
        "title.search": (200, {"results": []}),
    })
    (result,) = screen_references(refs, client)
    assert result.status == "mismatch"
    findings, summary, _ = reference_findings([result])
    assert findings[0].category == "reference_mismatch" and findings[0].strength.value == "moderate"


def test_non_existent_doi_is_not_found():
    refs = _refs("Familyk, A. (2021). Photosynthetic yield modelling with transformers. Field Crops Res., 3, 1-5. doi:10.9999/fake.2021.001")
    client = FakeClient({
        "doi.org/api/handles": (200, {"responseCode": 100}),
        "query.bibliographic": (200, {"message": {"items": []}}),
        "title.search": (200, {"results": []}),
    })
    (result,) = screen_references(refs, client)
    assert result.status == "not_found" and "does not exist" in result.note


def test_wrong_doi_but_work_exists():
    refs = _refs("Familya, J. (2019). Irrigation scheduling in maize under variable rainfall. Agric. Water Manag., 212, 1-10. doi:10.1000/agwat.2019.999999")
    client = FakeClient({
        "doi.org/api/handles": (200, {"responseCode": 100}),
        "query.bibliographic": (200, {"message": {"items": [cr("Irrigation scheduling in maize under variable rainfall", "Familya", 2019, "10.1000/agwat.2019.01.001")]}}),
        "api.openalex.org/works?filter=doi": (200, {"results": []}),
    })
    (result,) = screen_references(refs, client)
    assert result.status == "found" and "does not exist" in result.identifier_problem


def test_search_found_not_found_and_unverifiable():
    refs = _refs(
        "Familya, J. (2019). Irrigation scheduling in maize under variable rainfall. Agric. Water Manag., 212, 1-10.",
        "Familyv, Q. (2022). Hyperdimensional maize phenotyping with quantum sensors. J. Crop Inform., 4, 1-9.",
        "R Core Team (2023). R: A language and environment for statistical computing. Retrieved from https://www.r-project.org",
    )
    client = FakeClient({
        "query.bibliographic=Familya": (200, {"message": {"items": [cr("Irrigation scheduling in maize under variable rainfall", "Familya", 2019, "10.1/a")]}}),
        "query.bibliographic": (200, {"message": {"items": [cr("Deep learning", "Familyc", 2015, "10.1000/jex.14539")]}}),
        "title.search": (200, {"results": []}),
        "api.openalex.org/works?filter=doi": (200, {"results": [{"doi": "https://doi.org/10.1/a", "is_retracted": True}]}),
    })
    results = screen_references(refs, client)
    assert [r.status for r in results] == ["found", "not_found", "unverifiable"]
    assert results[0].retracted
    findings, summary, _ = reference_findings(results)
    cats = {f.category: f.strength.value for f in findings}
    assert cats == {"reference_not_found": "weak", "reference_retracted": "weak"}
    assert summary["found"] == 1 and summary["unverifiable"] == 1


def test_trec_and_nist_reports_are_unverifiable():
    refs = _refs(
        "Familyw, D.: Overview of the fourth text retrieval conference (trec-4). TECHNICAL REPORT SP pp. 1-24 (1996)",
        "Familyx, D.W., Familyy, F.C.: The TREC 2002 arabic/english clir track. In: TREC (2002)",
        "Familya, J. (2019). Irrigation scheduling in maize under variable rainfall. Agric. Water Manag., 212, 1-10.",
    )
    assert [r.looks_unverifiable for r in refs] == [True, True, False]


def test_missing_arxiv_identifier():
    refs = _refs("Familyj, A. (2024). Maize transformers for everything. arXiv:2401.99999.")
    client = FakeClient({
        "export.arxiv.org": (200, ARXIV_EMPTY),
        "query.bibliographic": (200, {"message": {"items": []}}),
        "title.search": (200, {"results": []}),
    })
    (result,) = screen_references(refs, client)
    assert result.status == "not_found" and "arXiv" in result.note


def test_network_failure_is_error_not_finding():
    refs = _refs("Familya, J. (2019). Irrigation scheduling in maize under variable rainfall. Agric. Water Manag., 212, 1-10.")
    client = FakeClient({"": (0, "")})  # no service reachable
    (result,) = screen_references(refs, client)
    assert result.status == "error"
    findings, summary, warnings = reference_findings([result])
    assert findings == [] and warnings


def test_not_found_strength_grows_with_share():
    lines = [f"Author{i}, A. (2020). Invented study number {i} on maize root hydraulics. J. Fake, {i}, 1-2." for i in range(5)]
    lines += [f"Familya{i}, J. (2019). Real study number {i} on maize irrigation. Agric. Water Manag., 1, 1-2." for i in range(5)]
    refs = _refs(*lines)

    class Answers(FakeClient):
        """Finds the five 'Familya' references; the five invented ones get no match."""

        def get(self, url, params=None):
            text = (params or {}).get("query.bibliographic", "")
            if text.startswith("Familya"):
                n = text[len("Familya")]
                item = cr(f"Real study number {n} on maize irrigation", f"Familya{n}", 2019, f"10.1/{n}")
                return Response(200, json.dumps({"message": {"items": [item]}}))
            return super().get(url, params)

    client = Answers({"query.bibliographic": (200, {"message": {"items": []}}), "title.search": (200, {"results": []}),
                      "filter=doi": (200, {"results": []})})
    results = screen_references(refs, client)
    assert sum(r.status == "not_found" for r in results) == 5
    findings, _, _ = reference_findings(results)
    assert findings[0].strength.value == "strong"


def test_long_retry_after_blocks_host_instead_of_sleeping(tmp_path):
    import threading
    import time
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from integrity.references.http import HttpClient

    class Limited(BaseHTTPRequestHandler):
        def do_GET(self):
            body = b'{"error": "Rate limit exceeded"}'
            self.send_response(429)
            self.send_header("Retry-After", "24085")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Limited)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    client = HttpClient(cache_dir=tmp_path / "cache")
    try:
        start = time.monotonic()
        first = client.get(f"http://127.0.0.1:{httpd.server_address[1]}/works?q=a")
        second = client.get(f"http://127.0.0.1:{httpd.server_address[1]}/works?q=b")
        assert first.status == 429 and second.status == 429
        assert "127.0.0.1" in client.blocked and client.requests == 1  # the second call never left the client
        assert time.monotonic() - start < 5
    finally:
        client.close()
        httpd.shutdown()
        httpd.server_close()


def test_search_falls_back_when_openalex_refuses():
    refs = _refs("Familyf, E. (2019). Model-B: Pre-training of bidirectional sequence encoders for text classification. NAACL.")
    client = FakeClient({
        "query.bibliographic": (200, {"message": {"items": []}}),
        "api.openalex.org": (429, {"error": "Rate limit exceeded"}),
        "export.arxiv.org": (200, ARXIV_FOUND),
    })
    (result,) = screen_references(refs, client)
    assert result.status == "found" and result.candidate.source == "arxiv"


ASTRO_BBL = r"""
\begin{thebibliography}{}
\bibitem[\protect\citeauthoryear{Familyz et al.}{1998}]{familyz98}
Familyz P. J., Familyd P., Familye P. C., 1998, ApJ, 506, 743
\bibitem[\protect\citeauthoryear{Familyh et al.}{2015}]{familyh15}
Familyh J. V., Familyi J. S., 2015, MNRAS, 453, 2006 %SCUBA
\bibitem[\protect\citeauthoryear{Familyf et al.}{2007}]{familyf07}
Familyf H. G., Familyc D., Familyg F., 2007, prpl.conf, 245, prpl.conf
\end{thebibliography}
"""


def test_title_less_references_match_on_volume_and_page():
    refs = extract_references(_doc_from_bbl(ASTRO_BBL))
    assert [r.title for r in refs] == [None, None, None]
    assert "%SCUBA" not in refs[1].raw
    familyz = {"title": ["Thermal Profiles in Soil Columns. II."], "author": [{"family": "Familyz"}],
             "issued": {"date-parts": [[1998]]}, "DOI": "10.1000/306274", "type": "journal-article",
             "volume": "506", "page": "743-753"}
    client = FakeClient({
        "query.bibliographic=Familyz": (200, {"message": {"items": [familyz]}}),
        "query.bibliographic": (200, {"message": {"items": []}}),
        "filter=doi": (200, {"results": []}),
    })
    results = screen_references(refs, client)
    assert [r.status for r in results] == ["found", "unverifiable", "unverifiable"]
    assert results[0].score.numbers


def test_identifier_only_fragment_joins_previous_entry():
    texts = [
        "Givenh Familyc, Giveni Familyd, Givenk Familyf, Givenl Familyg, Givenm Familyh, and Givenn Familyi. 2023. Majority voting improves "
        "multi-step forecasting in soil models.",
        "arXiv preprint arXiv:2201.00071.",
        "Books and datasets: Familyq J. P., Familyr J. Principles of Soil Hydrology. Example Press, second edition, 1982.",
    ]
    refs = extract_references(_pdf_like(texts))
    assert len(refs) == 2 and refs[0].arxiv == "2201.00071"
    assert refs[1].looks_unverifiable


def test_arxiv_title_search_leaves_out_stop_words():
    from integrity.references.sources import arxiv_search

    client = FakeClient({"export.arxiv.org": (200, ARXIV_EMPTY)})
    arxiv_search(client, "Efficient streaming soil models with sensor nodes")
    query = client.urls[0]
    assert "ti%3Awith" not in query and "ti%3AEfficient" in query


def test_temporary_failure_of_a_fallback_is_error_not_not_found():
    refs = _refs("Familyz, D.P., Familyh, J.: Adaptive step sizes for stochastic optimization. In: ICLR (2015)")
    client = FakeClient({
        "query.bibliographic": (200, {"message": {"items": []}}),
        "title.search": (200, {"results": []}),
        "export.arxiv.org": (503, "Service Unavailable"),
    })
    (result,) = screen_references(refs, client)
    assert result.status == "error"


def test_bot_check_page_is_not_a_search_result():
    """A service that answers with a challenge page (202) is unavailable, not 'no results'."""
    refs = _refs('A. Familya, B. Familyb, and C. Familyc, "A kernel statistical test for field plots," in Proc. Conf., 2017.')
    client = FakeClient({"": (202, "<!doctype html><title>Making sure you're not a bot!</title>")})
    (result,) = screen_references(refs, client)
    assert result.status == "error"


def test_bbl_in_windows_1252_is_decoded(tmp_path):
    from integrity.parse import load_document

    path = tmp_path / "main.bbl"
    path.write_bytes(b"\\begin{thebibliography}{1}\n\\bibitem{p}\nJ. Familya and B. Familyb. Pr\xfcfung der B\xf6den. 2013.\n\\end{thebibliography}\n")
    (ref,) = extract_references(load_document(path))
    assert "Böden" in ref.raw


def test_check_file_offline_counts_references(tmp_path):
    path = tmp_path / "main.bbl"
    path.write_text(BBL, encoding="utf-8")
    report = check_file(path)
    assert report["references"] == {"checked": False, "total": 3, "entries": []}


# Batched and parallel lookups ---------------------------------------------------------------

def test_dois_are_looked_up_in_batches():
    refs = _refs(
        "Familyc, P. (2015). Deep learning. J. Agron., 521, 436-444. doi:10.1000/jex.14539",
        "Familya, J. (2019). Irrigation scheduling in maize under variable rainfall. Agric. Water Manag., 212, 1-10. doi:10.1000/agwat.2019.01.001",
        "Familyd, A. (2017). Image classification with deep convolutional neural networks. J. Comp., 60, 84-90. doi:10.1000/3065386",
    )
    client = FakeClient({"filter=doi:": (200, {"message": {"items": [
        cr("Deep learning", "Familyc", 2015, "10.1000/jex.14539"),
        cr("Irrigation scheduling in maize under variable rainfall", "Familya", 2019, "10.1000/AGWAT.2019.01.001"),
        cr("Image classification with deep convolutional neural networks", "Familyd", 2017, "10.1000/3065386"),
    ]}})})
    results = screen_references(refs, client)
    assert [r.status for r in results] == ["found", "found", "found"]
    crossref = [urllib.parse.unquote_plus(u) for u in client.urls if "api.crossref.org" in u]
    assert len(crossref) == 1 and "filter=doi:" in crossref[0]


def test_titles_are_searched_on_arxiv_in_batches_before_crossref():
    refs = _refs(
        "Familyf, E. et al. (2019). Model-B: Pre-training of bidirectional sequence encoders for text classification. NAACL.",
        "Familyv, Q. (2022). Hyperdimensional maize phenotyping with quantum sensors. Preprint.",
    )
    client = FakeClient({
        'ti:"': (200, ARXIV_FOUND),
        "query.bibliographic": (200, {"message": {"items": []}}),
        "title.search": (200, {"results": []}),
        "export.arxiv.org": (200, ARXIV_EMPTY),
    })
    results = screen_references(refs, client)
    assert [r.status for r in results] == ["found", "not_found"]
    urls = [urllib.parse.unquote_plus(u) for u in client.urls]
    batch = [u for u in urls if 'ti:"' in u]
    assert len(batch) == 1 and " OR " in batch[0]  # both titles in one request
    assert not any("query.bibliographic" in u and "Model-B" in u for u in urls)  # found without Crossref
    assert any("query.bibliographic" in u and "Hyperdimensional" in u for u in urls)
    words = [u for u in urls if "ti:Hyperdimensional AND" in u]
    assert len(words) == 1 and "(ti:Hyperdimensional AND" in words[0]  # the batched word search, once


def test_word_searches_for_unfound_titles_share_requests():
    refs = _refs(
        "Familyv, Q. (2022). Hyperdimensional maize phenotyping with quantum sensors. Preprint.",
        "Familyl, L. (2023). Telepathic irrigation control for sorghum fields. Preprint.",
        "Familyaa, M. (2021). Gravitational yield forecasting in barley canopies. Preprint.",
    )
    client = FakeClient({"query.bibliographic": (200, {"message": {"items": []}}),
                         "title.search": (200, {"results": []}), "export.arxiv.org": (200, ARXIV_EMPTY)})
    results = screen_references(refs, client)
    assert [r.status for r in results] == ["not_found"] * 3
    urls = [urllib.parse.unquote_plus(u) for u in client.urls if "export.arxiv.org" in u]
    assert len(urls) == 2  # one exact-title batch and one word batch for all three


def test_journal_articles_are_not_searched_on_arxiv_so_its_refusal_leaves_them_not_found():
    refs = _refs(
        "Familyv, Q. (2022). Hyperdimensional maize phenotyping with quantum sensors. J. Crop Inform., 4, 1-9.",
        "Familyk H., Familyab S. (2019). Field telemetry: An overview. Int. J. Agric. Sens. Technol.. 6. 1189",
        "Familyl, L. (2023). Telepathic irrigation control for sorghum fields. Preprint.",
    )
    client = FakeClient({"query.bibliographic": (200, {"message": {"items": []}}),
                         "title.search": (200, {"results": []}), "export.arxiv.org": (429, "Rate exceeded.")})
    results = screen_references(refs, client)
    assert [r.status for r in results] == ["not_found", "not_found", "error"]
    asked = [urllib.parse.unquote_plus(u) for u in client.urls if "export.arxiv.org" in u]
    assert not any("Hyperdimensional" in u or "Field telemetry" in u for u in asked)


def test_invented_reference_with_a_real_doi_and_its_numbers_is_a_mismatch():
    refs = _refs("Familyac D., Familyad Y., Familyae Y.. (2020). Greenhouse irrigation control: A review. J. Agric. "
                 "Eng.. 123. 109761. doi:10.1000/rser.2020.109761")
    other = {"DOI": "10.1000/rser.2020.109761", "title": ["Thermal decomposition of forestry residues "
             "for solid fuel pellets"], "author": [{"family": "Familyaf"}], "issued": {"date-parts": [[2020]]},
             "volume": "123", "page": "109761", "type": "journal-article"}
    client = FakeClient({"api.crossref.org/works?filter=doi": (200, {"message": {"items": [other]}}),
                         "api.crossref.org/works/": (200, {"message": other}),
                         "query.bibliographic": (200, {"message": {"items": []}}),
                         "title.search": (200, {"results": []})})
    (result,) = screen_references(refs, client)
    assert result.status == "mismatch" and "different work" in result.note


def test_gate_follows_announced_limits_and_caps_parallel_requests():
    import threading
    import time

    from integrity.references.http import _Gate

    gate = _Gate(rate=100.0, concurrency=2)
    gate.adopt({"X-Rate-Limit-Limit": "5", "X-Rate-Limit-Interval": "1s", "X-Concurrency-Limit": "1"})
    assert gate.interval == 0.2 and gate.limit == 1
    gate = _Gate(rate=1000.0, concurrency=2)
    active, peak = 0, 0
    lock = threading.Lock()

    def work():
        nonlocal active, peak
        with gate:
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.05)
            with lock:
                active -= 1

    threads = [threading.Thread(target=work) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak == 2
