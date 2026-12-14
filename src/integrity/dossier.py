# SPDX-License-Identifier: AGPL-3.0-or-later
"""Curate confirmed/triaged findings into a separate, self-contained issues database with
cross-PubPeer validation, archived source files, evidence bundles, crops, and catalog files.

Standard deliverable layout produced by `curate_issues()` / `integrity curate`:
    <out_dir>/
        issues.sqlite          Standalone review Store + normalized `curated_papers` & `curated_findings` tables
        REPORT.html            Self-contained offline verification dashboard (zero extra clicks)
        issues_papers.csv      Spreadsheet-ready per-paper bibliographic & summary export
        issues_findings.csv    Spreadsheet-ready per-finding export (all categories, operators, locations)
        issues_index.json      Machine-readable catalog with full metadata, DOIs, SHA-256s, PubPeer, all findings
        CATALOG.md             Human-readable summary tables and detailed case records with comparison plates
        papers/<slug>/         Archived source PDF/XML copies (when `copy_files=True`)
        bundles/<slug>.md      Confirmed-finding Markdown reports
        bundles/<slug>.zip     Self-contained ZIP evidence bundles with rendered crops
        crops/<slug>_*.png     High-resolution context, zoomed crops, and annotated comparison plates
"""
from __future__ import annotations

import copy
import csv
import hashlib
import html as _html
import json
import re
import shutil
import sqlite3
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pymupdf

from . import __version__
from .dossier_html import _noted_pairs_first, format_report_html
from .images.captions import figure_of
from .images.ops import TRANSFORMS, variants
from .references.metrics import lookup_bibliometrics, normalize_doi, normalize_issn
from .references.pubpeer import PubPeerUnavailable, lookup_dois
from .review.export import export_bundle, export_markdown
from .review.summary import _where
from .store import PRIORITY_RANK, STRENGTH_RANK, Store, finding_key


def _safe_slug(text: str, fallback: str = "paper") -> str:
    cleaned = re.sub(r"[^\w.\-]+", "_", str(text or "")).strip("._ ")
    return cleaned[:80] if cleaned else fallback


def _paper_slug(paper: dict[str, Any]) -> str:
    report = paper["report"]
    work = report.get("work") or {}
    ident = work.get("ident") or ""
    if ident:
        return _safe_slug(re.sub(r"\.\d+$", "", str(ident)))
    doi = (report.get("paper") or {}).get("doi") or work.get("doi") or ""
    if doi:
        return _safe_slug(doi.replace("/", "_"))
    p = Path(paper.get("path") or "")
    if p.name.lower() in ("paper.pdf", "article.xml", "page.json") and p.parent.name:
        return _safe_slug(re.sub(r"\.\d+$", "", p.parent.name))
    return _safe_slug(p.stem or f"paper_{paper['id']}", f"paper_{paper['id']}")


def _paper_doi(report: dict[str, Any]) -> str | None:
    doi = (report.get("paper") or {}).get("doi") or (report.get("work") or {}).get("doi")
    if not doi:
        return None
    s = str(doi).strip()
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", s, flags=re.I) or None


def _clean_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


_COUNTRY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("China", re.compile(r"\b(?:P\.?\s*R\.?\s*China|People['’]s\s+Republic\s+of\s+China|China)\b", re.I)),
    ("United States", re.compile(r"\b(?:United\s+States(?:\s+of\s+America)?|U\.?S\.?A\.?)\b", re.I)),
    ("United Kingdom", re.compile(r"\b(?:United\s+Kingdom|U\.?K\.?|England|Scotland|Wales)\b", re.I)),
    ("Germany", re.compile(r"\bGermany\b", re.I)),
    ("Italy", re.compile(r"\bItaly\b", re.I)),
    ("France", re.compile(r"\bFrance\b", re.I)),
    ("Japan", re.compile(r"\bJapan\b", re.I)),
    ("South Korea", re.compile(r"\b(?:South\s+Korea|Republic\s+of\s+Korea|Korea)\b", re.I)),
    ("Canada", re.compile(r"\bCanada\b", re.I)),
    ("Australia", re.compile(r"\bAustralia\b", re.I)),
    ("Spain", re.compile(r"\bSpain\b", re.I)),
    ("Netherlands", re.compile(r"\b(?:The\s+)?Netherlands\b", re.I)),
    ("Switzerland", re.compile(r"\bSwitzerland\b", re.I)),
    ("Sweden", re.compile(r"\bSweden\b", re.I)),
    ("India", re.compile(r"\bIndia\b", re.I)),
    ("Brazil", re.compile(r"\bBrazil\b", re.I)),
    ("Iran", re.compile(r"\bIran\b", re.I)),
    ("Turkey", re.compile(r"\b(?:Turkey|Türkiye)\b", re.I)),
    ("Egypt", re.compile(r"\bEgypt\b", re.I)),
    ("Saudi Arabia", re.compile(r"\bSaudi\s+Arabia\b", re.I)),
    ("Taiwan", re.compile(r"\bTaiwan\b", re.I)),
    ("Singapore", re.compile(r"\bSingapore\b", re.I)),
    ("Poland", re.compile(r"\bPoland\b", re.I)),
    ("Russia", re.compile(r"\b(?:Russia|Russian\s+Federation)\b", re.I)),
    ("Israel", re.compile(r"\bIsrael\b", re.I)),
    ("Austria", re.compile(r"\bAustria\b", re.I)),
    ("Belgium", re.compile(r"\bBelgium\b", re.I)),
    ("Denmark", re.compile(r"\bDenmark\b", re.I)),
    ("Norway", re.compile(r"\bNorway\b", re.I)),
    ("Finland", re.compile(r"\bFinland\b", re.I)),
    ("Portugal", re.compile(r"\bPortugal\b", re.I)),
    ("Greece", re.compile(r"\bGreece\b", re.I)),
    ("Czech Republic", re.compile(r"\b(?:Czech\s+Republic|Czechia)\b", re.I)),
    ("Mexico", re.compile(r"\bMexico\b", re.I)),
    ("Pakistan", re.compile(r"\bPakistan\b", re.I)),
    ("Malaysia", re.compile(r"\bMalaysia\b", re.I)),
    ("Thailand", re.compile(r"\bThailand\b", re.I)),
    ("South Africa", re.compile(r"\bSouth\s+Africa\b", re.I)),
    ("New Zealand", re.compile(r"\bNew\s+Zealand\b", re.I)),
    ("Ireland", re.compile(r"\bIreland\b", re.I)),
)

_FIELD_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Oncology", re.compile(
        r"\b(?:cancers?|oncol\w*|tumors?|tumours?|carcinomas?|melanomas?|leukemias?|leukaemias?|lymphomas?|gliomas?|glioblastomas?|"
        r"sarcomas?|myelomas?|metastas\w*|oncogenes?|hepatocellular|colorectal|adenocarcinomas?|chemoresistance)\b", re.I,
    )),
    ("Immunology", re.compile(r"\b(?:immunol\w*|immunotherap\w*|cytokine|macrophage|t-cell|autoimmune|inflammat\w*)\b", re.I)),
    ("Neuroscience", re.compile(r"\b(?:neuro\w*|alzheimer|parkinson|brain|synap\w*|stroke|cortex|hippocamp\w*)\b", re.I)),
    ("Cardiovascular & Metabolic", re.compile(
        r"\b(?:cardio\w*|myocard\w*|atherosclero\w*|hypertension|diabet\w*|obesity|metabolic|vascular|heart)\b", re.I,
    )),
    ("Gastroenterology & Hepatology", re.compile(r"\b(?:gastro\w*|hepat\w*|liver|intestinal|colitis|pancrea\w*)\b", re.I)),
    ("Aging & Gerontology", re.compile(r"\b(?:aging|ageing|senescen\w*|gerontol\w*|longevity)\b", re.I)),
    ("Genetics & Genomics", re.compile(r"\b(?:genomic\w*|epigenet\w*|transcriptom\w*|crispr|methylation|lncrna|microrna|circrna)\b", re.I)),
    ("Microbiology & Infectious Disease", re.compile(
        r"\b(?:microbiol\w*|virol\w*|bacteri\w*|covid|sars-cov|infection|pathogen|antimicrobial)\b", re.I,
    )),
    ("Bioengineering & Biotechnology", re.compile(r"\b(?:bioengineer\w*|biotechnol\w*|biomaterial|nanoparticle|hydrogel|biosensor)\b", re.I)),
    ("Pharmacology & Toxicology", re.compile(r"\b(?:pharmacol\w*|toxicol\w*|drug\s+delivery|therapeutic\s+target)\b", re.I)),
    ("Cell & Molecular Biology", re.compile(r"\b(?:cell\s+death|cell\s+biol|molecular\s+biosci|ubiquitin|autophagy|apoptosis|ferroptosis)\b", re.I)),
    ("Clinical & Translational Medicine", re.compile(
        r"\b(?:clinical|translational|randomized\s+controlled|retrospective|cohort\s+study|patients|prognos\w*|hospital)\b", re.I,
    )),
)


def _parse_jats_date(el: ET.Element) -> tuple[str | None, date | None]:
    """Parse a JATS `<date>` or `<pub-date>` element into `(iso_str, exact_date_or_None)`."""
    yr = mo = dy = ""
    for child in el:
        ctag = _local_tag(child.tag)
        val = _clean_ws("".join(child.itertext()))
        if ctag == "year" and re.fullmatch(r"(?:19|20)\d{2}", val):
            yr = val
        elif ctag == "month" and re.fullmatch(r"\d{1,2}", val):
            mo = val
        elif ctag == "day" and re.fullmatch(r"\d{1,2}", val):
            dy = val
    if not yr:
        return None, None
    if mo and dy:
        try:
            d = date(int(yr), int(mo), int(dy))
            return d.isoformat(), d
        except ValueError:
            pass
    if mo:
        try:
            m_i = int(mo)
            if 1 <= m_i <= 12:
                return f"{yr}-{m_i:02d}", None
        except ValueError:
            pass
    return yr, None


def _normalize_license(raw: str) -> str | None:
    s = _clean_ws(raw)
    if not s:
        return None
    low = s.lower()
    if "creativecommons.org/licenses/" in low:
        m = re.search(r"licenses/([a-z\-]+)/([\d.]+)", low)
        if m:
            return f"CC {m.group(1).upper()} {m.group(2)}"
    if "creativecommons.org/publicdomain/zero" in low:
        return "CC0"
    return s[:60]


def _infer_field(journal: str | None, subjects: list[str], title: str | None) -> str:
    """Deterministic broad research-field classification for longitudinal stratification."""
    blob = " | ".join(filter(None, [journal or "", " ".join(subjects), title or ""]))
    for field_name, pat in _FIELD_RULES:
        if pat.search(blob):
            return field_name
    return "General Biomedical"


def _error_type_and_subtype(finding: dict[str, Any]) -> tuple[str, str]:
    """Standardized longitudinal `(error_type, error_subtype)` taxonomy for any finding."""
    cat = str(finding.get("category") or "")
    d = finding.get("details") or {}
    if cat == "image_duplication":
        pairs = d.get("pairs") or []
        if pairs:
            tf = str(pairs[0].get("transform") or "identical").lower()
            changes = " ".join(str(c).lower() for c in (pairs[0].get("changes") or []))
            if "180°" in tf and "mirror" in tf or "upside down" in tf:
                sub = "vertical_flip"
            elif "mirror" in tf and ("90" in tf or "270" in tf):
                sub = "mirrored_and_rotated"
            elif "mirror" in tf:
                sub = "horizontal_mirror"
            elif "rotated 90" in tf or "rotated 180" in tf or "rotated 270" in tf:
                sub = "orthogonal_rotation"
            elif "turned by" in tf:
                sub = "arbitrary_rotation"
            elif "rescaled" in changes:
                sub = "rescaled_copy"
            elif "overlap" in changes:
                sub = "partial_overlap"
            else:
                sub = "unturned_duplicate"
        else:
            sub = "image_duplication"
        return "image_integrity", sub
    if cat == "background_edit":
        return "image_integrity", "background_splice_or_patch"
    if cat in ("blot_background_painted", "blot_background_cloned", "blot_background_reuse"):
        return "image_integrity", cat
    if cat == "image_reuse_across_papers":
        return "cross_paper_reuse", "cross_paper_image_reuse"
    if cat == "ai_image_metadata":
        return "image_integrity", "ai_generated_image_metadata"
    if cat == "numerical_inconsistency":
        chk = str(d.get("check") or "numerical_inconsistency")
        mapping = {
            "ratio_percentage": "ratio_percentage_mismatch",
            "grim": "grim_impossible_mean",
            "repeated_numeric_row": "repeated_numeric_table_row",
        }
        return "statistical_numerical", mapping.get(chk, chk)
    if cat == "statistical_inconsistency":
        return "statistical_numerical", "statcheck_pvalue_mismatch"
    if cat == "misidentified_cell_line":
        auth = str(d.get("authentic_origin") or "").lower()
        if "hela" in auth:
            return "reagent_cell_line", "iclac_hela_contaminated"
        return "reagent_cell_line", "iclac_misidentified_cell_line"
    if cat == "reagent_sequence_error":
        return "reagent_cell_line", str(d.get("kind") or "primer_sequence_error")
    if cat == "publication_notice":
        return "publication_record", str(d.get("notice") or "notice")
    if cat == "approval_number_reuse":
        return "study_approval", "reused_approval_number"
    if cat == "trial_registration_mismatch":
        return "study_approval", "trial_registration_" + str(d.get("registry") or "mismatch")
    if cat == "reference_retracted":
        return "reference_integrity", "retracted_citation"
    if cat == "reference_expression_of_concern":
        return "reference_integrity", "expression_of_concern_citation"
    if cat == "reference_mismatch":
        return "reference_integrity", "identifier_work_mismatch"
    if cat == "reference_identifier_error":
        return "reference_integrity", "broken_or_wrong_identifier"
    if cat == "reference_not_found":
        return "reference_integrity", "unverified_reference"
    if cat == "reference_citation_concentration":
        return "reference_integrity", "citation_concentration"
    if cat == "provenance_cluster":
        return "provenance_metadata", "shared_hidden_metadata_author"
    if cat == "provenance_anomaly":
        return "provenance_metadata", str(d.get("kind") or "metadata_anomaly")
    if cat == "text_reuse_across_papers" or cat == "text_reuse":
        return "cross_paper_reuse", "cross_paper_text_reuse"
    if cat == "values_reused_across_papers":
        return "cross_paper_reuse", "cross_paper_value_reuse"
    if cat in ("tortured_phrase", "ai_text", "chatbot_leftover", "leftover_chatbot_text"):
        return "text_ai_integrity", cat
    if cat in ("prompt_injection", "hidden_text", "visible_instruction"):
        return "hidden_or_adversarial_text", cat
    if cat in ("pubpeer_comment_on_paper", "pubpeer_comment_on_reference"):
        return "post_publication_review", cat
    return "other", cat or "unknown"


_FUNDER_ID = re.compile(r"(?:https?://(?:dx\.)?doi\.org/|doi:\s*)?10\.13039/\d*", re.I)


def _text_without_ids(el: Any) -> str:
    """Text of an affiliation or funder without its register numbers (ROR, GRID, ISNI, Crossref)."""
    if _local_tag(el.tag) == "institution-id":
        return " "
    return "".join([el.text or "", *(f"{_text_without_ids(child)}{child.tail or ''}" for child in el)])


def _extract_jats_metadata(xml_path: Path) -> dict[str, Any]:
    """Rich bibliographic & longitudinal metadata extraction from companion JATS XML (stdlib ElementTree)."""
    if not xml_path.is_file():
        return {}
    try:
        root = ET.parse(xml_path).getroot()
    except Exception:
        return {}

    meta: dict[str, Any] = {}
    art_type = _clean_ws(root.attrib.get("article-type") or "")
    if art_type:
        meta["article_type"] = art_type

    authors: list[str] = []
    aff_texts: list[str] = []
    institutions: list[str] = []
    explicit_countries: list[str] = []
    email_domains: list[str] = []
    subjects: list[str] = []
    funders: list[str] = []
    pub_year: str | None = None
    pub_date_str: str | None = None
    received_str: str | None = None
    received_dt: date | None = None
    accepted_str: str | None = None
    accepted_dt: date | None = None
    oa_prop: str | None = None
    manuscript_prop: str | None = None
    license_ref: str | None = None
    has_supp: bool | None = None

    for el in root.iter():
        tag = _local_tag(el.tag)
        if tag == "article-title" and "title" not in meta:
            txt = _clean_ws("".join(el.itertext()))
            if txt:
                meta["title"] = txt
        elif tag == "journal-title" and "journal" not in meta:
            txt = _clean_ws("".join(el.itertext()))
            if txt:
                meta["journal"] = txt
        elif tag == "journal-id" and (el.attrib.get("journal-id-type") or "").lower() == "nlm-ta" and "journal_abbrev" not in meta:
            txt = _clean_ws("".join(el.itertext()))
            if txt:
                meta["journal_abbrev"] = txt
        elif tag == "issn":
            txt = _clean_ws("".join(el.itertext()))
            if txt and ("issn" not in meta or (el.attrib.get("pub-type") or "").lower() == "epub"):
                meta["issn"] = txt
        elif tag == "publisher-name" and "publisher" not in meta:
            txt = _clean_ws("".join(el.itertext()))
            if txt:
                meta["publisher"] = txt
        elif tag == "article-id":
            id_type = (el.attrib.get("pub-id-type") or "").lower()
            val = _clean_ws("".join(el.itertext()))
            if not val:
                continue
            if id_type == "doi" and "doi" not in meta:
                meta["doi"] = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", val, flags=re.I)
            elif id_type in ("pmc", "pmcid") and "pmcid" not in meta:
                meta["pmcid"] = val if val.upper().startswith("PMC") else f"PMC{val}"
            elif id_type == "pmid" and "pmid" not in meta:
                meta["pmid"] = val
        elif tag == "contrib" and (el.attrib.get("contrib-type") or "").lower() == "author":
            surname = ""
            given = ""
            collab = ""
            for child in el.iter():
                ctag = _local_tag(child.tag)
                if ctag == "surname" and not surname:
                    surname = _clean_ws("".join(child.itertext()))
                elif ctag == "given-names" and not given:
                    given = _clean_ws("".join(child.itertext()))
                elif ctag == "collab" and not collab:
                    collab = _clean_ws("".join(child.itertext()))
                elif ctag == "email":
                    em = _clean_ws("".join(child.itertext())).lower()
                    if "@" in em:
                        dom = em.split("@", 1)[1].strip(".,;)> ")
                        if dom and dom not in email_domains:
                            email_domains.append(dom)
            full = f"{given} {surname}".strip() if (surname or given) else collab
            if full:
                authors.append(full)
        elif tag == "aff":
            txt = _clean_ws("".join(el.itertext()))
            if txt:
                aff_texts.append(txt)
            aff_insts_before = len(institutions)
            aff_label = ""
            for child in el:
                if _local_tag(child.tag) == "label":
                    aff_label = _clean_ws("".join(child.itertext()))
            for child in el.iter():
                ctag = _local_tag(child.tag)
                if ctag == "institution":
                    inst = _clean_ws("".join(child.itertext())).strip(",; ")
                    if inst and len(inst) >= 3 and inst not in institutions:
                        institutions.append(inst)
                elif ctag == "country":
                    c_txt = _clean_ws("".join(child.itertext()))
                    if c_txt and c_txt not in explicit_countries:
                        explicit_countries.append(c_txt)
            # Fallback when JATS <aff> lacks <institution> child tags (common in Frontiers/Wiley/MDPI/BMC)
            if len(institutions) == aff_insts_before and txt:
                cleaned_aff = _clean_ws(_text_without_ids(el))
                if aff_label and cleaned_aff.startswith(aff_label):
                    cleaned_aff = cleaned_aff[len(aff_label):].strip()
                cleaned_aff = re.sub(r"^(?:\d{1,2}|[a-z])[\s.)]+", "", cleaned_aff)
                cleaned_aff = re.sub(r"\S+@\S+", "", cleaned_aff)
                cleaned_aff = _clean_ws(cleaned_aff).strip(",; ")
                if cleaned_aff and len(cleaned_aff) >= 4:
                    inst_cand = cleaned_aff[:180]
                    if inst_cand not in institutions:
                        institutions.append(inst_cand)
        elif tag == "pub-date":
            d_str, _d_obj = _parse_jats_date(el)
            ptype = (el.attrib.get("pub-type") or el.attrib.get("date-type") or "").lower()
            if d_str:
                if pub_year is None or ptype == "epub":
                    pub_year = d_str[:4]
                if pub_date_str is None or (ptype == "epub" and len(d_str) >= len(pub_date_str)):
                    pub_date_str = d_str
        elif tag == "date":
            dtype = (el.attrib.get("date-type") or "").lower()
            if dtype == "received" and received_str is None:
                received_str, received_dt = _parse_jats_date(el)
            elif dtype == "accepted" and accepted_str is None:
                accepted_str, accepted_dt = _parse_jats_date(el)
        elif tag in ("subject", "kwd"):
            txt = _clean_ws("".join(el.itertext()))
            if txt and txt.lower() not in ("article", "research article", "original article", "original research", "research"):
                if txt not in subjects:
                    subjects.append(txt)
        elif tag == "funding-source":
            # the Crossref register number ("10.13039/501100001809") is often set against the funder's name
            txt = _clean_ws(_FUNDER_ID.sub(" ", _text_without_ids(el))).strip(" ,;")
            if txt and txt not in funders:
                funders.append(txt)
        elif tag == "license_ref" and license_ref is None:
            lic = _normalize_license("".join(el.itertext()))
            if lic:
                license_ref = lic
        elif tag == "custom-meta":
            m_name = m_val = ""
            for child in el:
                ctag = _local_tag(child.tag)
                if ctag == "meta-name":
                    m_name = _clean_ws("".join(child.itertext())).lower()
                elif ctag == "meta-value":
                    m_val = _clean_ws("".join(child.itertext()))
            if m_name == "pmc-prop-open-access":
                oa_prop = m_val.lower()
            elif m_name == "pmc-prop-manuscript":
                manuscript_prop = m_val.lower()
            elif m_name == "pmc-license-ref" and m_val:
                license_ref = _normalize_license(m_val) or license_ref
            elif m_name == "pmc-prop-has-supplement":
                has_supp = m_val.lower() == "yes"

    # Resolve countries from explicit <country> tags + normalized affiliation text
    countries: list[str] = []
    aff_blob = " ; ".join(explicit_countries + aff_texts)
    for cname, pat in _COUNTRY_PATTERNS:
        if pat.search(aff_blob) and cname not in countries:
            countries.append(cname)
    for ec in explicit_countries:
        if not any(pat.search(ec) for _, pat in _COUNTRY_PATTERNS) and ec not in countries:
            countries.append(ec)

    if authors:
        meta["authors"] = ", ".join(authors[:8]) + (f" et al. ({len(authors)} authors)" if len(authors) > 8 else "")
        meta["authors_list"] = authors
        meta["author_count"] = len(authors)
    if pub_year:
        meta["published_year"] = pub_year
    if pub_date_str:
        meta["published_date"] = pub_date_str
    if received_str:
        meta["received_date"] = received_str
    if accepted_str:
        meta["accepted_date"] = accepted_str
    if received_dt and accepted_dt and accepted_dt >= received_dt:
        meta["review_days"] = (accepted_dt - received_dt).days
    if oa_prop == "yes":
        meta["open_access_status"] = "open_access"
    elif manuscript_prop == "yes":
        meta["open_access_status"] = "author_manuscript"
    elif license_ref and license_ref.upper().startswith("CC"):
        meta["open_access_status"] = "open_access"
    if license_ref:
        meta["license"] = license_ref
    if has_supp is not None:
        meta["has_supplement"] = has_supp
    if subjects:
        meta["subjects_keywords"] = "; ".join(subjects[:12])
        meta["_subjects_list"] = subjects
    if countries:
        meta["countries"] = "; ".join(countries[:6])
    if institutions:
        meta["institutions"] = "; ".join(institutions[:6])
    if email_domains:
        meta["corresponding_email_domains"] = "; ".join(email_domains[:4])
    if funders:
        meta["funders"] = "; ".join(funders[:6])
        meta["funder_count"] = len(funders)
    return meta


def _extract_paper_metadata(
    report: dict[str, Any],
    active_path: Path,
    orig_path: Path,
    slug: str,
) -> dict[str, Any]:
    """Assemble rich published-paper bibliographic & longitudinal metadata from report, work info, and JATS XML."""
    pinfo = report.get("paper") or {}
    work = report.get("work") or {}

    jats: dict[str, Any] = {}
    for candidate in (
        active_path if active_path.suffix.lower() == ".xml" else active_path.parent / "article.xml",
        orig_path if orig_path.suffix.lower() == ".xml" else orig_path.parent / "article.xml",
    ):
        if candidate.is_file():
            jats = _extract_jats_metadata(candidate)
            if jats:
                break

    doi = _paper_doi(report) or jats.get("doi")
    pmcid = pinfo.get("pmcid") or jats.get("pmcid")
    if not pmcid:
        ident = str(work.get("ident") or slug or "")
        m_pmc = re.search(r"\b(PMC\d+)\b", ident, re.I)
        if m_pmc:
            pmcid = m_pmc.group(1).upper()
    pmid = pinfo.get("pmid") or jats.get("pmid")

    raw_title = _clean_ws(str(pinfo.get("title") or ""))
    jats_title = _clean_ws(str(jats.get("title") or ""))
    work_title = _clean_ws(str(work.get("title") or ""))
    title = jats_title or work_title or raw_title or active_path.name
    if raw_title and len(raw_title) > len(title) and not raw_title.lower().endswith(".pdf"):
        title = raw_title

    raw_authors = work.get("authors") or pinfo.get("authors")
    author_count: int | None = jats.get("author_count")
    authors_list: list[str] = list(jats.get("authors_list") or [])
    if isinstance(raw_authors, list):
        clean_a = [str(a).strip() for a in raw_authors if str(a).strip()]
        authors = ", ".join(clean_a[:8]) + (f" et al. ({len(clean_a)} authors)" if len(clean_a) > 8 else "")
        if not authors_list and clean_a:
            authors_list = clean_a
        if author_count is None and clean_a:
            author_count = len(clean_a)
    else:
        authors = _clean_ws(str(raw_authors or ""))
    if not authors:
        authors = str(jats.get("authors") or "")
    if not authors_list and authors:
        base_a = re.sub(r"\s+et\s+al\..*$", "", authors, flags=re.I)
        authors_list = [x.strip() for x in base_a.split(",") if x.strip()]

    journal = _clean_ws(str(jats.get("journal") or work.get("journal") or pinfo.get("journal") or ""))
    pub_year = str(jats.get("published_year") or work.get("year") or pinfo.get("year") or "").strip()
    if not pub_year and work.get("published"):
        m_yr = re.search(r"\b((?:19|20)\d{2})\b", str(work["published"]))
        if m_yr:
            pub_year = m_yr.group(1)

    oa_status = jats.get("open_access_status") or work.get("open_access_status")
    if not oa_status:
        src = str(work.get("source") or "").lower()
        if src in ("pmc", "biorxiv", "medrxiv", "arxiv") or pmcid:
            oa_status = "open_access"
        else:
            oa_status = "unknown"

    subjects_list = list(jats.get("_subjects_list") or [])
    field = str(work.get("field") or "") or _infer_field(journal, subjects_list, title)

    raw_cites = work.get("citation_count")
    if raw_cites is None:
        raw_cites = pinfo.get("citation_count")
    citation_count: int | None = None
    if raw_cites is not None and not isinstance(raw_cites, bool):
        try:
            citation_count = int(raw_cites)
        except (TypeError, ValueError):
            citation_count = None

    raw_jif = work.get("journal_impact_2yr")
    if raw_jif is None:
        raw_jif = pinfo.get("journal_impact_2yr")
    journal_impact_2yr: float | None = None
    if raw_jif is not None and not isinstance(raw_jif, bool):
        try:
            journal_impact_2yr = round(float(raw_jif), 3)
        except (TypeError, ValueError):
            journal_impact_2yr = None

    raw_h = work.get("journal_h_index")
    if raw_h is None:
        raw_h = pinfo.get("journal_h_index")
    journal_h_index: int | None = None
    if raw_h is not None and not isinstance(raw_h, bool):
        try:
            journal_h_index = int(raw_h)
        except (TypeError, ValueError):
            journal_h_index = None

    metrics_source = work.get("metrics_source") or pinfo.get("metrics_source")

    institutions = jats.get("institutions")
    if not institutions and work.get("institutions"):
        raw_inst = work["institutions"]
        if isinstance(raw_inst, list):
            institutions = "; ".join(str(x).strip() for x in raw_inst if str(x or "").strip())[:600] or None
        elif isinstance(raw_inst, str) and raw_inst.strip():
            institutions = raw_inst.strip()[:600]

    return {
        "title": title,
        "authors": authors or None,
        "authors_list": authors_list,
        "author_count": author_count,
        "journal": journal or None,
        "journal_abbrev": jats.get("journal_abbrev"),
        "issn": jats.get("issn"),
        "publisher": jats.get("publisher") or work.get("publisher"),
        "published_year": pub_year or None,
        "published_date": jats.get("published_date"),
        "received_date": jats.get("received_date"),
        "accepted_date": jats.get("accepted_date"),
        "review_days": jats.get("review_days"),
        "open_access_status": oa_status,
        "license": jats.get("license"),
        "article_type": jats.get("article_type"),
        "has_supplement": jats.get("has_supplement"),
        "field": field,
        "subjects_keywords": jats.get("subjects_keywords"),
        "countries": jats.get("countries"),
        "institutions": institutions,
        "corresponding_email_domains": jats.get("corresponding_email_domains"),
        "funders": jats.get("funders"),
        "funder_count": jats.get("funder_count"),
        "pmcid": str(pmcid) if pmcid else None,
        "pmid": str(pmid) if pmid else None,
        "doi": doi,
        "doi_url": f"https://doi.org/{doi}" if doi else None,
        "pmc_url": f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/" if pmcid else None,
        "pubpeer_search_url": f"https://pubpeer.com/search?q={doi}" if doi else None,
        "citation_count": citation_count,
        "journal_impact_2yr": journal_impact_2yr,
        "journal_h_index": journal_h_index,
        "metrics_source": str(metrics_source) if metrics_source else None,
    }


def _finding_location_text(finding: dict[str, Any]) -> str:
    """Human-readable exact location string for a finding (page, figure, section, or paired locations)."""
    cat = str(finding.get("category") or "")
    d = finding.get("details") or {}
    if cat == "image_duplication" and d.get("pairs"):
        pair_locs: list[str] = []
        for pr in (d.get("pairs") or [])[:3]:
            pa, pb = pr.get("first") or {}, pr.get("second") or {}
            wa, wb = _where_short(pa), _where_short(pb)
            pair_locs.append(f"{wa} vs. {wb}")
        if pair_locs:
            extra = f" (+{len(d['pairs']) - 3} more)" if len(d["pairs"]) > 3 else ""
            return "; ".join(pair_locs) + extra
    if cat == "numerical_inconsistency" and d.get("check") == "repeated_numeric_row":
        pages = [str(o.get("page")) for o in (d.get("occurrences") or []) if o.get("page")]
        if pages:
            uniq = list(dict.fromkeys(pages))
            return "pp. " + ", ".join(uniq) if len(uniq) > 1 else f"p. {uniq[0]}"
    loc = finding.get("location") or {}
    text = _where(loc) if isinstance(loc, dict) else ""
    return text or "paper"


def _finding_operator(finding: dict[str, Any]) -> str:
    """Concise operator / specific calculation / issue summary for immediate triage."""
    cat = str(finding.get("category") or "")
    d = finding.get("details") or {}
    if cat == "image_duplication":
        pairs = d.get("pairs") or []
        if pairs:
            labels = list(dict.fromkeys(_transform_label(p) for p in pairs[:3]))
            return " / ".join(labels)
        return "Image duplication"
    if cat == "background_edit":
        n = d.get("patches") or d.get("regions") or d.get("count")
        return f"Background patch / splice ({n} regions)" if n else "Local background patch / splice"
    if cat == "blot_background_painted":
        return "Blot background painted over"
    if cat == "blot_background_cloned":
        return "Blot background cloned"
    if cat == "blot_background_reuse":
        return f"One blot background in {d.get('pictures', 2)} images"
    if cat == "image_reuse_across_papers":
        pairs = d.get("pairs") or []
        if pairs:
            m = pairs[0]
            tf = _transform_label(m)
            return f"Cross-paper reuse: {tf} (sim {m.get('similarity', '?')})"
        return "Cross-paper image reuse"
    if cat == "numerical_inconsistency":
        chk = d.get("check")
        if chk == "ratio_percentage":
            return f"{d.get('numerator')}/{d.get('denominator')} = {d.get('expected_pct')}% (reported {d.get('reported_pct')}%)"
        if chk == "grim":
            return f"GRIM impossible: mean {d.get('mean')} with N={d.get('n')}"
        if chk == "repeated_numeric_row":
            vals = d.get("values") or []
            occ = d.get("occurrences") or []
            return f"Repeated {len(vals)}-value row ({len(occ)} occurrences)"
        return "Numerical inconsistency"
    if cat == "statistical_inconsistency":
        if d.get("reported_p") is not None and d.get("computed_p") is not None:
            return f"Reported p {d.get('operator', '=')} {d['reported_p']} vs computed p ≈ {d['computed_p']}"
        return "Statistical p-value mismatch"
    if cat == "prng_generated_data":
        gen = d.get("generator_label") or d.get("generator") or "PRNG"
        pts = d.get("points")
        corr = d.get("correlation")
        if pts is not None and corr is not None:
            return f"{gen} ({pts} pts, r={corr})"
        return f"PRNG match: {gen}"
    if cat == "misidentified_cell_line":
        lines = d.get("lines") or []
        if lines:
            names = [str(item.get("name") or item.get("cell_line") or "") for item in lines if isinstance(item, dict)]
            names = [n for n in names if n]
            if names:
                return f"Misidentified cell lines ({len(names)}): {', '.join(names[:5])}"
        name = d.get("cell_line") or d.get("name") or ""
        auth = d.get("authentic_origin") or ""
        if name and auth:
            return f"{name} -> {auth}"
        return name or "Misidentified cell line"
    if cat == "reagent_sequence_error":
        kind = str(d.get("kind") or "").replace("_", " ").strip()
        return kind.capitalize() if kind else "Nucleotide primer/reagent error"
    if cat == "reference_retracted":
        return f"{d.get('total', 1)} retracted cited work(s)"
    if cat == "reference_expression_of_concern":
        return f"{d.get('total', 1)} cited work(s) with Expression of Concern"
    if cat == "reference_mismatch":
        return f"{d.get('total', 1)} DOI/ID belongs to unrelated work"
    if cat == "reference_not_found":
        return f"{d.get('total', 1)} checkable ref(s) not found online"
    if cat == "reference_identifier_error":
        return f"{d.get('total', 1)} wrong/non-existent ref identifier(s)"
    if cat == "reference_citation_concentration":
        pct = round(float(d.get("share") or 0.0) * 100)
        return f"{d.get('count', '?')}/{d.get('resolved_total', '?')} ({pct}%) cite {d.get('author', '?')}"
    if cat == "pubpeer_comment_on_paper":
        n = d.get("total_comments", 1)
        return f"{n} PubPeer comment{'s' if n != 1 else ''} on this paper"
    if cat == "pubpeer_comment_on_reference":
        refs = d.get("references") or []
        return f"{len(refs) or d.get('total', 1)} cited ref(s) on PubPeer"
    if cat == "approval_number_reuse":
        return f"Approval {d.get('number', '?')} given by {d.get('literature_papers') or d.get('local_papers', '?')} papers"
    if cat == "trial_registration_mismatch":
        return f"Registration {d.get('number', '?')}: " + ("not in the registry" if d.get("registry") == "missing" else "another study")
    if cat == "provenance_cluster":
        return f"Hidden metadata author: {d.get('metadata_author', '?')}"
    if cat == "provenance_anomaly":
        kind = str(d.get("kind") or "").replace("_", " ").strip()
        return kind.capitalize() if kind else "Metadata/provenance anomaly"
    if cat == "tortured_phrase":
        phrases = d.get("phrases") or []
        if phrases:
            first = phrases[0]
            p_txt = first.get("phrase") if isinstance(first, dict) else str(first)
            return f"Tortured phrase: '{p_txt}'"
        if d.get("phrase"):
            return f"Tortured phrase: '{d['phrase']}'"
        return "Tortured phrase(s)"
    if cat in ("prompt_injection", "hidden_text", "visible_instruction"):
        return cat.replace("_", " ").capitalize()
    if cat == "chatbot_leftover":
        return "LLM / chatbot leftover phrase"
    if cat == "ai_image_metadata":
        return f"AI image generator metadata ({d.get('generator') or 'detected'})"
    return cat.replace("_", " ").capitalize()


def _finding_specifics(finding: dict[str, Any]) -> list[str]:
    """Structured bullet specifics for immediate verification without clicking into raw JSON."""
    cat = str(finding.get("category") or "")
    d = finding.get("details") or {}
    out: list[str] = []
    if cat == "image_duplication":
        for i, pr in enumerate((d.get("pairs") or [])[:6], 1):
            pa, pb = pr.get("first") or {}, pr.get("second") or {}
            tf = _transform_label(pr)
            sim = pr.get("similarity")
            det = pr.get("detail")
            det_s = f", fine detail {det}" if det is not None else ""
            reuse_tag = ""
            ra = pr.get("reuse_assessment")
            if ra == "allowed_reuse":
                rr = pr.get("reuse_reason") or pr.get("caption_note") or "explained by legend"
                reuse_tag = f" | [allowed reuse: {rr}]"
            elif ra == "needs_review":
                reuse_tag = " | [needs review: verify not same sample / diff. magnification]"
            out.append(f"Pair {i}: {_where_short(pa)} vs. {_where_short(pb)} | {tf} | sim {sim}{det_s}{reuse_tag}")
    elif cat == "image_reuse_across_papers":
        for m in (d.get("pairs") or [])[:6]:
            own, theirs = m.get("first") or {}, m.get("second") or {}
            other = (m.get("other") or {}).get("title") or theirs.get("title") or "another paper"
            out.append(f"Matches {other}: {_where_short(own)} here vs. {_where_short(theirs)} there | "
                       f"{_transform_label(m)} | sim {m.get('similarity', '?')}")
    elif cat == "numerical_inconsistency":
        if d.get("check") == "ratio_percentage":
            out.append(
                f"Exact calculation: {d.get('numerator')}/{d.get('denominator')} = {d.get('expected_pct')}% "
                f"(paper reports {d.get('reported_pct')}%, discrepancy {d.get('diff_pct', '?')} pp)"
            )
        elif d.get("check") == "grim":
            out.append(f"GRIM: reported mean {d.get('mean')} is mathematically impossible for N = {d.get('n')}")
        elif d.get("check") == "repeated_numeric_row":
            vals = ", ".join(str(v) for v in (d.get("values") or []))
            pages = ", ".join(f"p. {o.get('page', '?')}" for o in (d.get("occurrences") or [])[:6])
            out.append(f"Repeated numeric tuple: [{vals}] at {pages}")
    elif cat == "statistical_inconsistency":
        if d.get("reported_p") is not None and d.get("computed_p") is not None:
            out.append(
                f"Test statistic ({d.get('test', 'stat')}): reported p {d.get('operator', '=')} {d['reported_p']} "
                f"vs. recomputed p ≈ {d['computed_p']}"
            )
    elif cat == "misidentified_cell_line":
        if d.get("lines"):
            for item in d["lines"][:8]:
                if isinstance(item, dict):
                    nm = item.get("name") or item.get("cell_line") or "?"
                    cl = item.get("claimed_origin") or "?"
                    au = item.get("authentic_origin") or "?"
                    out.append(f"{nm}: claimed '{cl}' -> authentic identity '{au}'")
        else:
            if d.get("claimed_origin"):
                out.append(f"Claimed origin: {d['claimed_origin']}")
            if d.get("authentic_origin"):
                out.append(f"Authentic identity: {d['authentic_origin']}")
            if d.get("cellosaurus"):
                out.append(f"Cellosaurus: {d['cellosaurus']}")
    elif cat == "provenance_cluster":
        if d.get("metadata_author"):
            out.append(f"Hidden PDF/DOCX metadata author: {d['metadata_author']}")
        for peer in (d.get("peers") or d.get("other_papers") or [])[:5]:
            if isinstance(peer, dict):
                out.append(f"Shared with: {peer.get('title') or peer.get('path') or peer}")
            else:
                out.append(f"Shared with: {peer}")
    elif cat == "approval_number_reuse":
        from .approvals import describe_scope

        if spread := describe_scope(d.get("scope") or {}):
            out.append(f"The papers giving it cover {spread}")
        if d.get("search_url"):
            out.append(f"Papers giving {d.get('number', 'the number')}: {d['search_url']}")
    elif cat == "trial_registration_mismatch":
        if d.get("registry_title"):
            out.append(f"Registered study: {d['registry_title']}")
        if d.get("url"):
            out.append(f"Registry record: {d['url']}")
    elif cat == "pubpeer_comment_on_paper":
        if d.get("url"):
            out.append(f"PubPeer thread ({d.get('total_comments', '?')} comments): {d['url']}")
    elif cat == "pubpeer_comment_on_reference":
        for item in (d.get("references") or [])[:6]:
            if isinstance(item, dict):
                out.append(f"Cited DOI {item.get('doi', '?')}: {item.get('total_comments', '?')} comments ({item.get('url', '')})")
    elif cat in (
        "reference_retracted",
        "reference_expression_of_concern",
        "reference_mismatch",
        "reference_not_found",
        "reference_identifier_error",
    ):
        for item in (d.get("references") or d.get("entries") or [])[:6]:
            if not isinstance(item, dict):
                continue
            raw_ref = item.get("reference")
            ref_obj: dict[str, Any] = raw_ref if isinstance(raw_ref, dict) else item
            raw = _clean_ws(
                str(item.get("text") or ref_obj.get("raw") or item.get("raw") or item.get("title") or "")
            )[:180]
            raw_cand = item.get("record") or item.get("candidate")
            cand: dict[str, Any] = raw_cand if isinstance(raw_cand, dict) else {}
            note = item.get("identifier_problem") or item.get("note") or ""
            if cand.get("title") and cat in ("reference_mismatch", "reference_retracted", "reference_expression_of_concern"):
                cand_doi = f" [{cand['doi']}]" if cand.get("doi") else ""
                cand_yr = f" ({cand['year']})" if cand.get("year") else ""
                out.append(f"{raw} -> {str(cand['title'])[:120]}{cand_yr}{cand_doi}" + (f" ({note})" if note else ""))
            elif raw:
                out.append(raw + (f" ({note})" if note else ""))
    elif cat == "reagent_sequence_error":
        for key in ("sequence", "genes", "forward", "reverse"):
            if d.get(key):
                out.append(f"{key.capitalize()}: {d[key]}")
    elif cat == "prng_generated_data":
        gen = d.get("generator_label") or d.get("generator")
        if gen:
            off_s = f", offset {d['offset']}" if d.get("offset") else ""
            out.append(
                f"Matched stream: {gen} ({d.get('points', '?')} points{off_s}, "
                f"r = {d.get('correlation', '?')}, max std residual = {d.get('max_std_residual', '?')})"
            )
        if d.get("series_source"):
            out.append(f"Extracted from: {d['series_source']}")
        if d.get("sample_observed") and d.get("sample_prng"):
            out.append(f"First values: observed {d['sample_observed']} vs. PRNG {d['sample_prng']}")
    return out


def _transform_label(pair: dict[str, Any]) -> str:
    """Human-readable label describing the exact transformation applied between A and B."""
    tf = str(pair.get("transform") or "identical")
    changes = [str(c) for c in (pair.get("changes") or []) if c]
    parts: list[str] = []
    if tf == "mirrored and rotated 180°":
        parts.append("Mirrored & rotated 180° (vertical flip)")
    elif tf == "flipped upside down":
        parts.append("Flipped upside down (vertical flip)")
    elif tf != "identical":
        parts.append(tf[0].upper() + tf[1:])
    for c in changes:
        if c.lower() != tf.lower():
            parts.append(c)
    if not parts:
        return "Identical copy (unturned)"
    label = ", ".join(parts)
    return label[0].upper() + label[1:]


def _short_transform(tf: str) -> str:
    """Concise transform phrase for single-line column captions."""
    mapping = {
        "mirrored and rotated 180°": "vertical flip",
        "flipped upside down": "vertical flip",
        "mirrored and rotated 90°": "mirrored + 90°",
        "mirrored and rotated 270°": "mirrored + 270°",
    }
    return mapping.get(tf, tf)


def _align_b_to_a(b_rgb: np.ndarray, transform: str) -> np.ndarray | None:
    """Return B transformed back to align with A, or None if already unturned ('identical')."""
    if not transform or transform == "identical":
        return None
    if transform == "flipped upside down":
        return np.ascontiguousarray(b_rgb[::-1, :])
    if transform in TRANSFORMS:
        return np.ascontiguousarray(variants(b_rgb)[TRANSFORMS.index(transform)])
    return None


def _where_short(loc: dict[str, Any]) -> str:
    if loc.get("label"):
        return str(loc["label"])
    parts: list[str] = []
    if loc.get("figure"):
        parts.append(str(loc["figure"]))
    if loc.get("page"):
        parts.append(f"p. {loc['page']}")
    return ", ".join(parts) if parts else "figure"


def _arr_to_png_bytes(arr: np.ndarray) -> bytes:
    arr_c = np.ascontiguousarray(arr, dtype=np.uint8)
    return pymupdf.Pixmap(pymupdf.csRGB, arr_c.shape[1], arr_c.shape[0], arr_c.tobytes(), False).tobytes("png")


def _fit_rect(box: pymupdf.Rect, img_w: int, img_h: int) -> pymupdf.Rect:
    """Center-fit an image of (img_w, img_h) inside `box` while preserving exact aspect ratio."""
    scale = min(box.width / max(1, img_w), box.height / max(1, img_h))
    w, h = img_w * scale, img_h * scale
    x0 = box.x0 + (box.width - w) / 2.0
    y0 = box.y0 + (box.height - h) / 2.0
    return pymupdf.Rect(x0, y0, x0 + w, y0 + h)


def _draw_filled_arrow(
    pg: pymupdf.Page,
    tip: tuple[float, float],
    tail: tuple[float, float],
    *,
    color: tuple[float, float, float] = (0.86, 0.12, 0.12),
    width: float = 2.0,
    head_len: float = 8.0,
    head_half_w: float = 4.5,
) -> None:
    """Draw a crisp vector shaft + filled triangular arrowhead pointing from `tail` to `tip`."""
    import math

    tx, ty = tip
    sx, sy = tail
    dx, dy = tx - sx, ty - sy
    dist = math.hypot(dx, dy)
    if dist < 1e-3:
        return
    ux, uy = dx / dist, dy / dist
    px, py = -uy, ux
    base_x, base_y = tx - ux * head_len, ty - uy * head_len
    pg.draw_line(pymupdf.Point(sx, sy), pymupdf.Point(base_x, base_y), color=color, width=width)
    poly = [
        pymupdf.Point(tx, ty),
        pymupdf.Point(base_x + px * head_half_w, base_y + py * head_half_w),
        pymupdf.Point(base_x - px * head_half_w, base_y - py * head_half_w),
    ]
    pg.draw_polyline(poly + [poly[0]], color=color, fill=color, width=0.5)


def _draw_orientation_glyph(
    pg: pymupdf.Page,
    rect: pymupdf.Rect,
    transform: str,
    *,
    color: tuple[float, float, float] = (0.86, 0.12, 0.12),
) -> None:
    """Draw a compact asymmetric orientation arrow-L glyph inside a corner badge of `rect`
    showing how an upright reference frame in A is transformed in B (`identical`, `mirrored`,
    `flipped upside down`, `rotated 90°/180°/270°`, etc.)."""
    # Small semi-opaque corner box in top-right of the image outer box
    sz = 26.0
    box = pymupdf.Rect(rect.x1 - sz - 5.0, rect.y0 + 5.0, rect.x1 - 5.0, rect.y0 + 5.0 + sz)
    pg.draw_rect(box, color=color, fill=(1.0, 1.0, 1.0), width=1.1)
    cx, cy = (box.x0 + box.x1) / 2.0, (box.y0 + box.y1) / 2.0
    r = 7.5

    # Reference upright L-arrow in normalized coords: origin (-r, -r) -> long leg (+r, -r) [with arrow], short leg (-r, +0.4*r)
    pts = [(-r, -r), (r, -r), (-r, r * 0.55)]
    tf = (transform or "identical").lower()

    def _xform(x: float, y: float) -> tuple[float, float]:
        if tf == "mirrored":
            return (-x, y)
        if tf in ("flipped upside down", "mirrored and rotated 180°"):
            return (x, -y)
        if "rotated 180" in tf:
            return (-x, -y)
        if "mirrored" in tf and "90" in tf:
            return (y, x)
        if "mirrored" in tf and "270" in tf:
            return (-y, -x)
        if "rotated 90" in tf:
            return (-y, x)
        if "rotated 270" in tf:
            return (y, -x)
        return (x, y)

    o = _xform(*pts[0])
    long_end = _xform(*pts[1])
    short_end = _xform(*pts[2])
    ox, oy = cx + o[0], cy + o[1]
    lx, ly = cx + long_end[0], cy + long_end[1]
    shx, shy = cx + short_end[0], cy + short_end[1]
    pg.draw_line(pymupdf.Point(ox, oy), pymupdf.Point(shx, shy), color=color, width=1.8)
    _draw_filled_arrow(pg, (lx, ly), (ox, oy), color=color, width=1.8, head_len=5.5, head_half_w=3.2)


def _draw_symmetry_badge(
    pg: pymupdf.Page,
    cx: float,
    cy: float,
    transform: str,
) -> None:
    """Draw a vector symmetry-operator medallion (mirror axis + flip arrows, rotation arc, or `=`)
    at `(cx, cy)` between Panel A and Panel B."""
    import math

    tf = (transform or "identical").lower()
    is_turned = tf != "identical"
    bg = (0.76, 0.18, 0.14) if is_turned else (0.14, 0.40, 0.72)
    white = (1.0, 1.0, 1.0)
    yellow = (1.0, 0.92, 0.45)

    rad = 17.0
    pg.draw_circle(pymupdf.Point(cx, cy), rad, color=(1, 1, 1), fill=bg, width=1.6)

    if tf == "mirrored":
        # Vertical dashed mirror line + double horizontal flip arrows
        pg.draw_line(pymupdf.Point(cx, cy - 11), pymupdf.Point(cx, cy + 11), color=yellow, width=1.4, dashes="[2 2]")
        _draw_filled_arrow(pg, (cx - 11.5, cy), (cx - 2.5, cy), color=white, width=1.6, head_len=4.5, head_half_w=2.8)
        _draw_filled_arrow(pg, (cx + 11.5, cy), (cx + 2.5, cy), color=white, width=1.6, head_len=4.5, head_half_w=2.8)
    elif tf in ("flipped upside down", "mirrored and rotated 180°"):
        # Horizontal dashed mirror line + double vertical flip arrows
        pg.draw_line(pymupdf.Point(cx - 11, cy), pymupdf.Point(cx + 11, cy), color=yellow, width=1.4, dashes="[2 2]")
        _draw_filled_arrow(pg, (cx, cy - 11.5), (cx, cy - 2.5), color=white, width=1.6, head_len=4.5, head_half_w=2.8)
        _draw_filled_arrow(pg, (cx, cy + 11.5), (cx, cy + 2.5), color=white, width=1.6, head_len=4.5, head_half_w=2.8)
    elif "mirrored" in tf and ("90" in tf or "270" in tf):
        # Diagonal mirror axis + perpendicular flip arrows
        d = 9.0
        s = 1.0 if "90" in tf else -1.0
        pg.draw_line(pymupdf.Point(cx - d, cy - s * d), pymupdf.Point(cx + d, cy + s * d), color=yellow, width=1.4, dashes="[2 2]")
        _draw_filled_arrow(pg, (cx + s * 8.5, cy - 8.5), (cx + s * 2.0, cy - 2.0), color=white, width=1.5, head_len=4.2, head_half_w=2.5)
        _draw_filled_arrow(pg, (cx - s * 8.5, cy + 8.5), (cx - s * 2.0, cy + 2.0), color=white, width=1.5, head_len=4.2, head_half_w=2.5)
    elif "rotated" in tf or "turned" in tf:
        # Circular rotation arc + arrowhead + angle label
        arc_r = 10.5
        pts = [
            pymupdf.Point(cx + arc_r * math.cos(math.radians(a)), cy + arc_r * math.sin(math.radians(a)))
            for a in range(-140, 125, 15)
        ]
        pg.draw_polyline(pts, color=white, width=1.8)
        _draw_filled_arrow(
            pg,
            (pts[-1].x, pts[-1].y),
            (pts[-2].x, pts[-2].y),
            color=yellow,
            width=1.8,
            head_len=5.0,
            head_half_w=3.0,
        )
        m_deg = re.search(r"(\d+)", tf)
        deg_s = f"{m_deg.group(1)}" if m_deg else "R"
        tw = pymupdf.get_text_length(deg_s, fontname="hebo", fontsize=7.0)
        pg.insert_text((cx - tw / 2.0, cy + 2.5), deg_s, fontsize=7.0, fontname="hebo", color=white)
    else:
        # Identical "=" symbol
        pg.draw_line(pymupdf.Point(cx - 7.5, cy - 3.0), pymupdf.Point(cx + 7.5, cy - 3.0), color=white, width=2.2)
        pg.draw_line(pymupdf.Point(cx - 7.5, cy + 3.0), pymupdf.Point(cx + 7.5, cy + 3.0), color=white, width=2.2)


def _render_comparison_plate(
    pdf_path: Path,
    pair: dict[str, Any],
    crops_dir: Path,
    slug: str,
    *,
    doi: str | None = None,
    pubpeer_status: str = "not_checked",
    src_doc: pymupdf.Document | None = None,
) -> str | None:
    """Render a single self-contained, annotated comparison plate PNG showing:
      - Header banner with paper ID, locations, exact transformation name, similarity & detail
      - Row 1: Full figure context with RED (A) and BLUE (B) boxes and corner A/B labels
      - Row 2: Direct side-by-side crops (A as printed | B as printed | B aligned to match A if turned)
    """
    pa, pb = pair.get("first") or {}, pair.get("second") or {}
    if not (pa.get("page") and pa.get("bbox") and pb.get("page") and pb.get("bbox")):
        return None
    if src_doc is None:
        if not pdf_path.is_file():
            return None
        try:
            src_doc = pymupdf.open(pdf_path)
        except Exception:
            return None
    try:
        # 1. Build context image(s)
        dpi = 220
        sc = dpi / 72.0
        same_page = int(pa["page"]) == int(pb["page"])
        if same_page:
            page = src_doc[int(pa["page"]) - 1]
            ba, bb = pa["bbox"], pb["bbox"]
            ux0 = max(0.0, min(ba[0], bb[0]) - 65.0)
            uy0 = max(0.0, min(ba[1], bb[1]) - 55.0)
            ux1 = min(float(page.rect.width), max(ba[2], bb[2]) + 65.0)
            uy1 = min(float(page.rect.height), max(ba[3], bb[3]) + 55.0)
            pix = page.get_pixmap(dpi=dpi, clip=pymupdf.Rect(ux0, uy0, ux1, uy1), alpha=False)
            ctx_arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
            rect_a_ctx = ((ba[0] - ux0) * sc, (ba[1] - uy0) * sc, (ba[2] - ux0) * sc, (ba[3] - uy0) * sc)
            rect_b_ctx = ((bb[0] - ux0) * sc, (bb[1] - uy0) * sc, (bb[2] - ux0) * sc, (bb[3] - uy0) * sc)
            _draw_box(ctx_arr, *rect_a_ctx, [220, 30, 30], 5)
            _draw_box(ctx_arr, *rect_b_ctx, [30, 90, 220], 5)
            ctx_boxes = [("A", rect_a_ctx, (0.86, 0.12, 0.12)), ("B", rect_b_ctx, (0.12, 0.35, 0.86))]
        else:
            def _one(loc: dict[str, Any], col: list[int]) -> tuple[np.ndarray, tuple[float, float, float, float]]:
                pg = src_doc[int(loc["page"]) - 1]
                bx = loc["bbox"]
                c = pymupdf.Rect(
                    max(0.0, bx[0] - 50.0), max(0.0, bx[1] - 45.0),
                    min(float(pg.rect.width), bx[2] + 50.0), min(float(pg.rect.height), bx[3] + 45.0),
                )
                px = pg.get_pixmap(dpi=dpi, clip=c, alpha=False)
                a = np.frombuffer(px.samples, dtype=np.uint8).reshape(px.height, px.width, 3).copy()
                r = ((bx[0] - c.x0) * sc, (bx[1] - c.y0) * sc, (bx[2] - c.x0) * sc, (bx[3] - c.y0) * sc)
                _draw_box(a, *r, col, 5)
                return a, r

            arr_a, ra = _one(pa, [220, 30, 30])
            arr_b, rb = _one(pb, [30, 90, 220])
            ch = max(arr_a.shape[0], arr_b.shape[0])
            gap_px = 28
            ctx_arr = np.full((ch, arr_a.shape[1] + arr_b.shape[1] + gap_px, 3), 245, dtype=np.uint8)
            ctx_arr[: arr_a.shape[0], : arr_a.shape[1]] = arr_a
            ctx_arr[: arr_b.shape[0], arr_a.shape[1] + gap_px :] = arr_b
            off = float(arr_a.shape[1] + gap_px)
            rb_shifted = (rb[0] + off, rb[1], rb[2] + off, rb[3])
            ctx_boxes = [("A", ra, (0.86, 0.12, 0.12)), ("B", rb_shifted, (0.12, 0.35, 0.86))]

        # 2. Extract high-resolution A, B, and (if turned) B-aligned crops
        def _crop_rgb(loc: dict[str, Any], target_px: int = 560) -> np.ndarray:
            pg = src_doc[int(loc["page"]) - 1]
            bx = loc["bbox"]
            pts = max(float(bx[2] - bx[0]), float(bx[3] - bx[1]), 1.0)
            res = max(180, min(900, int(round(target_px * 72.0 / pts))))
            px = pg.get_pixmap(dpi=res, clip=pymupdf.Rect(*bx), alpha=False)
            return np.frombuffer(px.samples, dtype=np.uint8).reshape(px.height, px.width, 3).copy()

        za = _crop_rgb(pa)
        zb = _crop_rgb(pb)
        tf = str(pair.get("transform") or "identical")
        tf_label = _transform_label(pair)
        zb_aligned = _align_b_to_a(zb, tf)

        # 3. Compose crisp vector-annotated comparison plate via PyMuPDF
        W = 920.0
        pad = 20.0
        header_h = 62.0
        ctx_label_h = 22.0
        ctx_max_h = 300.0
        ctx_h = min(ctx_max_h, (W - 2 * pad) * ctx_arr.shape[0] / max(1, ctx_arr.shape[1]))
        ctx_h = max(140.0, ctx_h)
        sbs_label_h = 26.0
        col_cap_h = 24.0
        sbs_img_h = 240.0
        H = header_h + 14.0 + ctx_label_h + ctx_h + 18.0 + sbs_label_h + col_cap_h + sbs_img_h + pad

        plate_doc = pymupdf.open()
        pg_out = plate_doc.new_page(width=W, height=H)
        pg_out.draw_rect(pymupdf.Rect(0, 0, W, H), color=None, fill=(0.98, 0.985, 0.99))

        # Top header bar
        pg_out.draw_rect(pymupdf.Rect(0, 0, W, header_h), color=None, fill=(0.11, 0.14, 0.20))
        where_a, where_b = _where_short(pa), _where_short(pb)
        head_txt = f"{slug}  |  {where_a}  vs.  {where_b}"
        head_space = W - 2 * pad - 12.0
        sim = pair.get("similarity")
        det = pair.get("detail")
        by = pair.get("matched_by") or "panel"
        meta_parts = [f"Similarity: {sim}"]
        if det is not None:
            meta_parts.append(f"Fine detail: {det}")
        meta_parts.append(f"Method: {by}")
        if doi:
            meta_parts.append(f"DOI: {doi}")
        if pubpeer_status and pubpeer_status != "not_checked":
            meta_parts.append(f"PubPeer: {pubpeer_status}")
        pg_out.insert_text((pad, 46), "   ·   ".join(meta_parts), fontsize=9.5, fontname="helv", color=(0.82, 0.86, 0.93))

        # Transformation badge (top-right)
        badge_txt = f"TRANSFORM: {tf_label.upper()}"
        badge_fs = 9.0
        txt_w = pymupdf.get_text_length(badge_txt, fontname="hebo", fontsize=badge_fs)
        max_badge_w = 460.0
        if txt_w + 20.0 > max_badge_w:
            badge_fs = max(7.0, badge_fs * (max_badge_w - 20.0) / max(1.0, txt_w))
            txt_w = pymupdf.get_text_length(badge_txt, fontname="hebo", fontsize=badge_fs)
        badge_w = max(180.0, txt_w + 22.0)
        badge_fill = (0.76, 0.22, 0.14) if tf != "identical" else (0.16, 0.42, 0.72)
        badge_rect = pymupdf.Rect(W - pad - badge_w, 12, W - pad, 36)
        pg_out.draw_rect(badge_rect, color=None, fill=badge_fill)
        head_w = pymupdf.get_text_length(head_txt, fontname="hebo", fontsize=14.5)
        pg_out.insert_text(
            (pad, 24), head_txt, fontsize=14.5 * min(1.0, (head_space - badge_w) / max(1.0, head_w)),
            fontname="hebo", color=(1, 1, 1),
        )
        pg_out.insert_text(
            (badge_rect.x0 + (badge_w - txt_w) / 2.0, badge_rect.y0 + 15.5),
            badge_txt, fontsize=badge_fs, fontname="hebo", color=(1, 1, 1),
        )

        # Row 1: Annotated figure context
        y = header_h + 14.0
        pg_out.insert_text(
            (pad, y + 13),
            "1. ANNOTATED FIGURE CONTEXT   (Red box = Region A, Blue box = Region B)",
            fontsize=10.5, fontname="hebo", color=(0.18, 0.22, 0.30),
        )
        y += ctx_label_h
        ctx_outer = pymupdf.Rect(pad, y, W - pad, y + ctx_h)
        pg_out.draw_rect(ctx_outer, color=(0.84, 0.87, 0.91), fill=(1, 1, 1), width=1.0)
        ctx_fit = _fit_rect(pymupdf.Rect(ctx_outer.x0 + 4, ctx_outer.y0 + 4, ctx_outer.x1 - 4, ctx_outer.y1 - 4),
                            ctx_arr.shape[1], ctx_arr.shape[0])
        pg_out.insert_image(ctx_fit, stream=_arr_to_png_bytes(ctx_arr))
        # Draw crisp vector A / B corner tags onto the placed context image
        sx = ctx_fit.width / max(1, ctx_arr.shape[1])
        sy = ctx_fit.height / max(1, ctx_arr.shape[0])
        for tag, (bx0, by0, _bx1, _by1), col in ctx_boxes:
            tx = ctx_fit.x0 + bx0 * sx
            ty = max(ctx_fit.y0, ctx_fit.y0 + by0 * sy - 16.0)
            pill = pymupdf.Rect(tx, ty, tx + 18.0, ty + 16.0)
            pg_out.draw_rect(pill, color=None, fill=col)
            tw = pymupdf.get_text_length(tag, fontname="hebo", fontsize=10.0)
            pg_out.insert_text(
                (pill.x0 + (pill.width - tw) / 2.0, pill.y0 + 11.8),
                tag, fontsize=10.0, fontname="hebo", color=(1, 1, 1),
            )

        # Row 2: Side-by-side (and transform-aligned) comparison
        y = ctx_outer.y1 + 18.0
        sbs_title = (
            f"2. SIDE-BY-SIDE & TRANSFORM-ALIGNED COMPARISON   ({tf_label})"
            if zb_aligned is not None
            else f"2. DIRECT SIDE-BY-SIDE COMPARISON   ({tf_label})"
        )
        pg_out.insert_text((pad, y + 14), sbs_title, fontsize=10.5, fontname="hebo", color=(0.18, 0.22, 0.30))
        y += sbs_label_h

        cols: list[tuple[str, np.ndarray, tuple[float, float, float]]] = [
            (f"A: As printed ({where_a})", za, (0.84, 0.14, 0.14)),
            (f"B: As printed ({where_b})", zb, (0.14, 0.36, 0.84)),
        ]
        if zb_aligned is not None:
            cols.append((f"B: Aligned to match A ({_short_transform(tf)})", zb_aligned, (0.10, 0.56, 0.34)))

        gap = 24.0
        col_w = (W - 2 * pad - gap * (len(cols) - 1)) / len(cols)
        col_rects: list[pymupdf.Rect] = []
        for ci, (cap, arr_img, col_rgb) in enumerate(cols):
            cx0 = pad + ci * (col_w + gap)
            cap_rect = pymupdf.Rect(cx0, y, cx0 + col_w, y + col_cap_h)
            img_outer = pymupdf.Rect(cx0, y + col_cap_h, cx0 + col_w, y + col_cap_h + sbs_img_h)
            col_rects.append(img_outer)
            pg_out.draw_rect(cap_rect, color=col_rgb, fill=col_rgb, width=1.5)
            cap_fs = 9.0
            cap_tw = pymupdf.get_text_length(cap, fontname="hebo", fontsize=cap_fs)
            if cap_tw > col_w - 14.0:
                cap_fs = max(7.0, cap_fs * (col_w - 14.0) / max(1.0, cap_tw))
            pg_out.insert_text(
                (cap_rect.x0 + 7.0, cap_rect.y0 + 15.5),
                cap, fontsize=cap_fs, fontname="hebo", color=(1, 1, 1),
            )
            pg_out.draw_rect(img_outer, color=col_rgb, fill=(1, 1, 1), width=1.8)
            fit = _fit_rect(
                pymupdf.Rect(img_outer.x0 + 5, img_outer.y0 + 5, img_outer.x1 - 5, img_outer.y1 - 5),
                arr_img.shape[1], arr_img.shape[0],
            )
            pg_out.insert_image(fit, stream=_arr_to_png_bytes(arr_img))
            # Draw corner orientation glyph showing exact symmetry frame on A, B, and B-aligned
            if tf != "identical":
                glyph_tf = "identical" if ci in (0, 2) else tf
                _draw_orientation_glyph(pg_out, img_outer, glyph_tf, color=col_rgb)

        # Draw vector symmetry-operator medallion between Panel A and Panel B (and "=" between B and B-aligned)
        if len(col_rects) >= 2:
            mid_ab_x = (col_rects[0].x1 + col_rects[1].x0) / 2.0
            mid_y = (col_rects[0].y0 + col_rects[0].y1) / 2.0
            _draw_symmetry_badge(pg_out, mid_ab_x, mid_y, tf)
        if len(col_rects) >= 3:
            mid_bc_x = (col_rects[1].x1 + col_rects[2].x0) / 2.0
            mid_y = (col_rects[1].y0 + col_rects[1].y1) / 2.0
            _draw_symmetry_badge(pg_out, mid_bc_x, mid_y, "identical")

        out_name = f"{slug}_comparison.png"
        pg_out.get_pixmap(dpi=150, alpha=False).save(str(crops_dir / out_name))
        plate_doc.close()
        return out_name
    except Exception:
        return None
    finally:
        src_doc.close()
def _draw_box(arr: np.ndarray, x0: float, y0: float, x1: float, y1: float, color: list[int], bw: int = 4) -> None:
    h, w, _ = arr.shape
    ix0, iy0 = max(0, int(x0)), max(0, int(y0))
    ix1, iy1 = min(w - 1, int(x1)), min(h - 1, int(y1))
    arr[iy0 : min(h, iy0 + bw), ix0:ix1] = color
    arr[max(0, iy1 - bw) : iy1, ix0:ix1] = color
    arr[iy0:iy1, ix0 : min(w, ix0 + bw)] = color
    arr[iy0:iy1, max(0, ix1 - bw) : ix1] = color


def _render_top_image_crops(pdf_path: Path, pair: dict[str, Any], crops_dir: Path, slug: str) -> tuple[str, str] | None:
    """Render untruncated context and high-resolution zoomed side-by-side crops for an image pair."""
    pa, pb = pair.get("first") or {}, pair.get("second") or {}
    if not (pa.get("page") and pa.get("bbox") and pb.get("page") and pb.get("bbox")):
        return None
    if not pdf_path.is_file():
        return None
    try:
        doc = pymupdf.open(pdf_path)
    except Exception:
        return None
    try:
        dpi = 240
        sc = dpi / 72.0
        ctx_name = f"{slug}_context.png"
        zoom_name = f"{slug}_zoom_sbs.png"

        if pa["page"] == pb["page"]:
            page = doc[int(pa["page"]) - 1]
            ba, bb = pa["bbox"], pb["bbox"]
            ux0 = max(0.0, min(ba[0], bb[0]) - 60.0)
            uy0 = max(0.0, min(ba[1], bb[1]) - 50.0)
            ux1 = min(float(page.rect.width), max(ba[2], bb[2]) + 60.0)
            uy1 = min(float(page.rect.height), max(ba[3], bb[3]) + 50.0)
            pix = page.get_pixmap(dpi=dpi, clip=pymupdf.Rect(ux0, uy0, ux1, uy1), alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
            _draw_box(arr, (ba[0] - ux0) * sc, (ba[1] - uy0) * sc, (ba[2] - ux0) * sc, (ba[3] - uy0) * sc, [220, 30, 30], 4)
            _draw_box(arr, (bb[0] - ux0) * sc, (bb[1] - uy0) * sc, (bb[2] - ux0) * sc, (bb[3] - uy0) * sc, [30, 90, 220], 4)
            pymupdf.Pixmap(pymupdf.csRGB, arr.shape[1], arr.shape[0], arr.tobytes(), False).save(str(crops_dir / ctx_name))
        else:
            def _one(loc: dict[str, Any], col: list[int]) -> np.ndarray:
                pg = doc[int(loc["page"]) - 1]
                bx = loc["bbox"]
                c = pymupdf.Rect(
                    max(0.0, bx[0] - 45.0), max(0.0, bx[1] - 45.0),
                    min(float(pg.rect.width), bx[2] + 45.0), min(float(pg.rect.height), bx[3] + 45.0),
                )
                px = pg.get_pixmap(dpi=dpi, clip=c, alpha=False)
                a = np.frombuffer(px.samples, dtype=np.uint8).reshape(px.height, px.width, 3).copy()
                _draw_box(a, (bx[0] - c.x0) * sc, (bx[1] - c.y0) * sc, (bx[2] - c.x0) * sc, (bx[3] - c.y0) * sc, col, 4)
                return a

            a, b = _one(pa, [220, 30, 30]), _one(pb, [30, 90, 220])
            h = max(a.shape[0], b.shape[0])
            canvas = np.full((h, a.shape[1] + b.shape[1] + 24, 3), 255, dtype=np.uint8)
            canvas[: a.shape[0], : a.shape[1]] = a
            canvas[: b.shape[0], a.shape[1] + 24 :] = b
            pymupdf.Pixmap(pymupdf.csRGB, canvas.shape[1], canvas.shape[0], canvas.tobytes(), False).save(str(crops_dir / ctx_name))

        zdpi = 600

        def _zcrop(loc: dict[str, Any], res: int) -> np.ndarray:
            pg = doc[int(loc["page"]) - 1]
            px = pg.get_pixmap(dpi=res, clip=pymupdf.Rect(*loc["bbox"]), alpha=False)
            return np.frombuffer(px.samples, dtype=np.uint8).reshape(px.height, px.width, 3).copy()

        za, zb = _zcrop(pa, zdpi), _zcrop(pb, zdpi)
        max_side = max(za.shape[0], za.shape[1], zb.shape[0], zb.shape[1], 1)
        if max_side > 550:
            zdpi = max(180, int(zdpi * 550 / max_side))
            za, zb = _zcrop(pa, zdpi), _zcrop(pb, zdpi)
        h = max(za.shape[0], zb.shape[0])
        pad, gap, bw = 20, 28, 6
        zcanvas = np.full((h + pad * 2, za.shape[1] + zb.shape[1] + gap + pad * 2, 3), 255, dtype=np.uint8)
        zcanvas[pad - bw : pad + za.shape[0] + bw, pad - bw : pad + za.shape[1] + bw] = [220, 30, 30]
        zcanvas[pad : pad + za.shape[0], pad : pad + za.shape[1]] = za
        bx0 = pad + za.shape[1] + gap
        zcanvas[pad - bw : pad + zb.shape[0] + bw, bx0 - bw : bx0 + zb.shape[1] + bw] = [30, 90, 220]
        zcanvas[pad : pad + zb.shape[0], bx0 : bx0 + zb.shape[1]] = zb
        pymupdf.Pixmap(pymupdf.csRGB, zcanvas.shape[1], zcanvas.shape[0], zcanvas.tobytes(), False).save(str(crops_dir / zoom_name))
        return ctx_name, zoom_name
    except Exception:
        return None
    finally:
        doc.close()


def _select_papers(
    store: Store,
    *,
    include: tuple[str, ...],
    min_priority: str | None,
    paper_ids: list[int] | None,
) -> list[dict[str, Any]]:
    wanted = set(paper_ids) if paper_ids else None
    min_rank = PRIORITY_RANK[min_priority] if min_priority else None
    selected: list[dict[str, Any]] = []
    for row in store.papers():
        if wanted is not None and row["id"] not in wanted:
            continue
        paper = store.paper(row["id"])
        if paper is None:
            continue
        findings = paper["report"].get("findings") or []
        has_verdict = any(((f.get("verdict") or {}).get("verdict") or "") in include for f in findings)
        prio = str(paper["report"].get("priority") or "none")
        meets_prio = min_rank is not None and PRIORITY_RANK.get(prio, 0) >= min_rank and bool(findings)
        if wanted is not None or has_verdict or meets_prio:
            selected.append(paper)
    return selected


def _export_include_for(paper: dict[str, Any], include: tuple[str, ...]) -> tuple[str, ...]:
    findings = paper["report"].get("findings") or []
    if any(((f.get("verdict") or {}).get("verdict") or "") in include for f in findings):
        return include
    return ("all",)


_FIG_NUM_RE = re.compile(r"\b(?:fig(?:ure)?\.?)\s*(s?\d+[a-z]?)\b", re.I)
_SCHEME_RE = re.compile(r"^\s*scheme\s*(\d+)\b", re.I)
_PDF_FIG_CAP_RE = re.compile(
    r"(?:^|\n)\s*((?:Fig(?:ure)?\.?|FIGURE)\s*(?:S?\d+[A-Za-z]?)\b[\s.:–—-]+[^\n]+(?:\n(?!\s*(?:Fig(?:ure)?\.?|FIGURE)\s*S?\d+\b)[^\n]{2,180}){0,14})",
    re.M,
)


def _norm_fig_key(raw: str) -> str:
    if scheme := _SCHEME_RE.match(raw or ""):
        return f"scheme {scheme.group(1)}"
    m = _FIG_NUM_RE.search(raw or "")
    if not m:
        return ""
    num = re.sub(r"[a-z]+$", "", m.group(1).lower())
    return f"fig {num}" if num else ""


def _extract_jats_fig_captions(xml_path: Path) -> dict[str, tuple[str, str]]:
    """Return `{norm_key: (label, full_caption_text)}` for every `<fig>` in a JATS XML file."""
    if not xml_path.is_file():
        return {}
    try:
        root = ET.parse(xml_path).getroot()
    except Exception:
        return {}
    out: dict[str, tuple[str, str]] = {}
    for el in root.iter():
        if _local_tag(el.tag) not in ("fig", "fig-group"):  # a group holds the caption of a figure split over pages
            continue
        label = ""
        cap_parts: list[str] = []
        for child in el:
            ctag = _local_tag(child.tag)
            if ctag == "label" and not label:
                label = _clean_ws("".join(child.itertext()))
            elif ctag == "caption":
                cap_txt = _clean_ws("".join(child.itertext()))
                if cap_txt:
                    cap_parts.append(cap_txt)
        full_cap = " ".join(cap_parts).strip()
        if not label and full_cap:
            m = _FIG_NUM_RE.match(full_cap)
            if m:
                label = m.group(0)
        key = _norm_fig_key(label or el.attrib.get("id") or "")
        if key and full_cap and key not in out:
            nice_label = label or key.title()
            out[key] = (nice_label, full_cap)
    return out


def _extract_pdf_page_captions(doc: pymupdf.Document, page_no: int) -> dict[str, tuple[str, str]]:
    """Extract `Figure N` captions appearing on a PDF page (and next page if '(See legend on next page)')."""
    out: dict[str, tuple[str, str]] = {}
    if page_no < 1 or page_no > len(doc):
        return out
    pages_to_scan = [page_no]
    txt0 = doc[page_no - 1].get_text("text") or ""
    if "see legend on next page" in txt0.lower() and page_no < len(doc):
        pages_to_scan.append(page_no + 1)
    for pno in pages_to_scan:
        txt = doc[pno - 1].get_text("text") or ""
        for m in _PDF_FIG_CAP_RE.finditer(txt):
            block = _clean_ws(m.group(1))
            if len(block) < 25 or "see legend on next page" in block.lower():
                continue
            key = _norm_fig_key(block[:40])
            if not key:
                continue
            label_m = re.match(r"^(?:Fig(?:ure)?\.?|FIGURE)\s*S?\d+", block)
            nice_label = label_m.group(0) if label_m else key.title()
            if key not in out or len(block) > len(out[key][1]):
                out[key] = (nice_label, block)
    return out


def _extract_figure_legends(
    active_path: Path,
    orig_path: Path,
    findings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Extract verbatim figure legends for visual findings so reviewers can directly verify allowed vs. disallowed reuse.

    A legend found from where a picture sits on its page lists that picture under `regions` (page and box),
    so the report can put it beside that picture and no other."""
    visual_cats = {
        "image_duplication",
        "background_edit",
        "image_reuse_across_papers",
        "blot_background_painted",
        "blot_background_cloned",
        "blot_background_reuse",
    }
    wanted_keys: list[tuple[str, int | None]] = []
    wanted_pages: list[int] = []
    seen_keys: set[str] = set()
    seen_pages: set[int] = set()
    regions: dict[str, list[list[Any]]] = {}  # legend key -> pictures without a figure name of their own
    placed: set[int] = set()  # pages whose pictures were looked up one by one
    pdf_path = active_path if active_path.suffix.lower() == ".pdf" and active_path.is_file() else (
        orig_path if orig_path.suffix.lower() == ".pdf" and orig_path.is_file() else None
    )

    def _add_loc(loc: dict[str, Any] | None) -> None:
        if not isinstance(loc, dict):
            return
        fig = str(loc.get("figure") or "")
        pno = loc.get("page")
        page_i = int(pno) if isinstance(pno, (int, float)) and int(pno) >= 1 else None
        k = _norm_fig_key(fig)
        box = loc.get("bbox")
        if not k and page_i is not None and box and pdf_path is not None:
            placed.add(page_i)
            k = _norm_fig_key(figure_of(str(pdf_path), page_i, tuple(box)) or "")
            if k and [page_i, list(box)] not in regions.setdefault(k, []):
                regions[k].append([page_i, list(box)])
        if k and k not in seen_keys:
            seen_keys.add(k)
            wanted_keys.append((k, page_i))
        if page_i is not None and page_i not in seen_pages:
            seen_pages.add(page_i)
            wanted_pages.append(page_i)

    for f in findings:
        if f.get("category") not in visual_cats:
            continue
        _add_loc(f.get("location"))
        d = f.get("details") or {}
        for pr in (d.get("pairs") or [])[:6]:
            if isinstance(pr, dict):
                _add_loc(pr.get("first"))
                if "paper" not in (pr.get("second") or {}):  # else a place in another paper
                    _add_loc(pr.get("second"))
        for mt in (d.get("matches") or [])[:4]:
            if isinstance(mt, dict):
                _add_loc(mt.get("here"))
        # Also parse explicit Figure N mentions from evidence/reviewer notes
        for txt_src in (f.get("evidence"), (f.get("verdict") or {}).get("note") if isinstance(f.get("verdict"), dict) else f.get("note")):
            if not txt_src:
                continue
            for m in _FIG_NUM_RE.finditer(str(txt_src)):
                k = _norm_fig_key(m.group(0))
                if k and k not in seen_keys:
                    seen_keys.add(k)
                    wanted_keys.append((k, None))

    if not wanted_keys and not wanted_pages:
        return []

    jats_caps: dict[str, tuple[str, str]] = {}
    for cand in (
        active_path if active_path.suffix.lower() == ".xml" else active_path.parent / "article.xml",
        orig_path if orig_path.suffix.lower() == ".xml" else orig_path.parent / "article.xml",
    ):
        if cand.is_file():
            jats_caps = _extract_jats_fig_captions(cand)
            if jats_caps:
                break

    pdf_caps: dict[str, tuple[str, str]] = {}
    page_to_keys: dict[int, list[str]] = {}
    if pdf_path is not None:
        try:
            doc = pymupdf.open(pdf_path)
            try:
                for pno in wanted_pages[:8]:
                    pc = _extract_pdf_page_captions(doc, pno)
                    if pc:
                        page_to_keys[pno] = list(pc.keys())
                        for k, v in pc.items():
                            if k not in pdf_caps or len(v[1]) > len(pdf_caps[k][1]):
                                pdf_caps[k] = v
                    else:
                        # Still detect bare "Fig. N" references on the page to match into JATS captions
                        if 1 <= pno <= len(doc):
                            ptxt = doc[pno - 1].get_text("text") or ""
                            found_k = list(dict.fromkeys(_norm_fig_key(m.group(0)) for m in _FIG_NUM_RE.finditer(ptxt)))
                            found_k = [fk for fk in found_k if fk]
                            if found_k:
                                page_to_keys[pno] = found_k[:2]
                # If we still have wanted_keys without JATS or page-local PDF match, scan remaining pages once
                missing_keys = [k for k, _ in wanted_keys if k not in jats_caps and k not in pdf_caps]
                if missing_keys:
                    for pno in range(1, len(doc) + 1):
                        if pno in seen_pages:
                            continue
                        pc = _extract_pdf_page_captions(doc, pno)
                        for k, v in pc.items():
                            if k in missing_keys and k not in pdf_caps:
                                pdf_caps[k] = v
            finally:
                doc.close()
        except Exception:
            pass

    # If findings had pages but no explicit figure names, promote figures found on those pages
    for pno in wanted_pages:
        if pno in placed:
            continue
        for fk in page_to_keys.get(pno, []):
            if fk not in seen_keys:
                seen_keys.add(fk)
                wanted_keys.append((fk, pno))

    legends: list[dict[str, Any]] = []
    emitted: set[str] = set()
    wanted_keys.sort(key=lambda kp: kp[0] not in regions)
    for k, page_opt in wanted_keys:
        if len(legends) >= 5 and k not in regions:  # the limit never drops the figure of a picture
            break
        if k in emitted:
            continue
        pair = jats_caps.get(k) or pdf_caps.get(k)
        if not pair:
            continue
        emitted.add(k)
        legend: dict[str, Any] = {"label": pair[0], "page": page_opt, "text": pair[1]}
        if k in regions:
            legend["regions"] = regions[k]
        legends.append(legend)
    return legends


def _render_background_edit_plate(
    pdf_path: Path,
    finding: dict[str, Any],
    crops_dir: Path,
    slug: str,
) -> str | None:
    """Render side-by-side Original | Contrast-Stretched plate for a `background_edit` finding,
    with bold red splice arrows & dashed seam indicators pointing at each detected discontinuity."""
    loc = finding.get("location") or {}
    if not (loc.get("page") and loc.get("bbox")) or not pdf_path.is_file():
        return None
    try:
        doc = pymupdf.open(pdf_path)
    except Exception:
        return None
    try:
        page = doc[max(0, min(len(doc) - 1, int(loc["page"]) - 1))]
        r = pymupdf.Rect(loc["bbox"])
        pr = page.rect
        pad = 26.0
        crop = pymupdf.Rect(
            max(pr.x0, r.x0 - pad),
            max(pr.y0, r.y0 - pad),
            min(pr.x1, r.x1 + pad),
            min(pr.y1, r.y1 + pad),
        )
        zoom = 3.2
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=crop, alpha=False)
        rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
        gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)
        lo, hi = np.percentile(gray, [2, 98])
        if hi - lo < 1e-3:
            hi = lo + 1.0
        stretched = np.clip((gray - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
        enh = np.stack([stretched, stretched, stretched], axis=-1)

        # Map detected splice lines from containing embedded image pixels -> PDF page points
        raw_lines = list((finding.get("details") or {}).get("lines") or [])
        mapped_lines: list[tuple[str, float, float, float]] = []  # (dir, pos_pt, a_pt, b_pt)
        best_img: dict[str, Any] | None = None
        best_ov = 0.0
        for info in page.get_image_info():
            ib = pymupdf.Rect(info["bbox"])
            inter = ib & r
            if not inter.is_empty and inter.get_area() > best_ov:
                best_ov = inter.get_area()
                best_img = info
        if best_img and raw_lines:
            ib = pymupdf.Rect(best_img["bbox"])
            iw = max(1.0, float(best_img.get("width") or 1.0))
            ih = max(1.0, float(best_img.get("height") or 1.0))
            # Handle downsampled gray space if retouch ran on scaled image (max side <= 1600)
            scale_px = 1.0
            max_side = max(iw, ih)
            if max_side > 1600.0:
                scale_px = 1600.0 / max_side
            gw, gh = iw * scale_px, ih * scale_px
            # Sort by longest coverage share descending, deduplicate closely spaced seams (<4pt)
            for ln in sorted(raw_lines, key=lambda x: -float(x.get("share") or 0.0)):
                bx = ln.get("box")
                if not (isinstance(bx, list) and len(bx) == 4):
                    continue
                d = str(ln.get("direction") or "vertical")
                if d == "vertical":
                    x_pt = ib.x0 + (float(bx[0]) / gw) * ib.width
                    y0_pt = ib.y0 + (float(bx[1]) / gh) * ib.height
                    y1_pt = ib.y0 + (float(bx[3]) / gh) * ib.height
                    if r.x0 - 2 <= x_pt <= r.x1 + 2 and not any(abs(m[1] - x_pt) < 4.5 for m in mapped_lines if m[0] == "vertical"):
                        mapped_lines.append(("vertical", x_pt, max(r.y0, y0_pt), min(r.y1, y1_pt)))
                else:
                    y_pt = ib.y0 + (float(bx[1]) / gh) * ib.height
                    x0_pt = ib.x0 + (float(bx[0]) / gw) * ib.width
                    x1_pt = ib.x0 + (float(bx[2]) / gw) * ib.width
                    if r.y0 - 2 <= y_pt <= r.y1 + 2 and not any(abs(m[1] - y_pt) < 4.5 for m in mapped_lines if m[0] == "horizontal"):
                        mapped_lines.append(("horizontal", y_pt, max(r.x0, x0_pt), min(r.x1, x1_pt)))
                if len(mapped_lines) >= 4:
                    break
            mapped_lines.sort(key=lambda m: m[1])

        out = pymupdf.open()
        w_pt, h_pt = 940.0, 410.0
        pg = out.new_page(width=w_pt, height=h_pt)
        pg.draw_rect(pymupdf.Rect(0, 0, w_pt, h_pt), color=None, fill=(0.98, 0.985, 0.99))
        pg.draw_rect(pymupdf.Rect(0, 0, w_pt, 56), color=None, fill=(0.11, 0.14, 0.21))
        pg.insert_text(
            pymupdf.Point(16, 23),
            f"{slug} — Background Discontinuity / Splice Inspection ({_where_short(loc)})",
            fontsize=12.0, fontname="hebo", color=(1, 1, 1),
        )
        pg.insert_text(
            pymupdf.Point(16, 42),
            f"Red arrows mark detected straight background splices ({len(mapped_lines)} marked)  ·  {str(finding.get('evidence') or '')[:92]}",
            fontsize=8.5, fontname="helv", color=(0.82, 0.88, 0.96),
        )

        # Panel boxes with room above/below for external splice arrows
        left_outer = pymupdf.Rect(18, 86, 460, 382)
        right_outer = pymupdf.Rect(480, 86, 922, 382)
        pg.insert_text(pymupdf.Point(18, 76), "A. Original (as published) + splice markers", fontsize=9.5, fontname="hebo", color=(0.15, 0.2, 0.28))
        pg.insert_text(pymupdf.Point(480, 76), "B. Contrast-stretched (2-98% luminance) + splice markers", fontsize=9.5, fontname="hebo", color=(0.76, 0.12, 0.12))
        pg.draw_rect(left_outer, color=(0.78, 0.82, 0.88), fill=(1, 1, 1), width=1.2)
        pg.draw_rect(right_outer, color=(0.82, 0.22, 0.22), fill=(1, 1, 1), width=1.5)

        left_box = _fit_rect(pymupdf.Rect(left_outer.x0 + 26, left_outer.y0 + 30, left_outer.x1 - 26, left_outer.y1 - 30), rgb.shape[1], rgb.shape[0])
        right_box = _fit_rect(pymupdf.Rect(right_outer.x0 + 26, right_outer.y0 + 30, right_outer.x1 - 26, right_outer.y1 - 30), enh.shape[1], enh.shape[0])
        pg.insert_image(left_box, stream=_arr_to_png_bytes(rgb))
        pg.insert_image(right_box, stream=_arr_to_png_bytes(enh))

        # Overlay panel bounding box + bright red splice arrows + dashed seam guides on BOTH panels
        red = (0.88, 0.10, 0.10)
        amber = (0.95, 0.55, 0.05)
        for box_rect in (left_box, right_box):
            sx = box_rect.width / max(1e-3, crop.width)
            sy = box_rect.height / max(1e-3, crop.height)
            # Subtle dashed outline around flagged blot panel
            pr_x0 = box_rect.x0 + (r.x0 - crop.x0) * sx
            pr_y0 = box_rect.y0 + (r.y0 - crop.y0) * sy
            pr_x1 = box_rect.x0 + (r.x1 - crop.x0) * sx
            pr_y1 = box_rect.y0 + (r.y1 - crop.y0) * sy
            pg.draw_rect(pymupdf.Rect(pr_x0, pr_y0, pr_x1, pr_y1), color=amber, width=1.0, dashes="[3 3]")

            for si, (d, pos_pt, a_pt, b_pt) in enumerate(mapped_lines, 1):
                if d == "vertical":
                    x = box_rect.x0 + (pos_pt - crop.x0) * sx
                    ya = box_rect.y0 + (a_pt - crop.y0) * sy
                    yb = box_rect.y0 + (b_pt - crop.y0) * sy
                    # Subtle dashed guide along the seam (thin so pixels stay readable)
                    pg.draw_line(pymupdf.Point(x, ya), pymupdf.Point(x, yb), color=red, width=0.9, dashes="[2 3]")
                    # External arrows pointing directly at top & bottom of the splice seam
                    _draw_filled_arrow(pg, (x, max(box_rect.y0 - 2.0, pr_y0 - 2.0)), (x, max(box_rect.y0 - 20.0, pr_y0 - 22.0)), color=red, width=2.0, head_len=7.0, head_half_w=4.0)
                    _draw_filled_arrow(pg, (x, min(box_rect.y1 + 2.0, pr_y1 + 2.0)), (x, min(box_rect.y1 + 20.0, pr_y1 + 22.0)), color=red, width=2.0, head_len=7.0, head_half_w=4.0)
                    pg.insert_text(pymupdf.Point(x - 5.0, max(box_rect.y0 - 22.0, pr_y0 - 24.0)), f"S{si}", fontsize=8.0, fontname="hebo", color=red)
                else:
                    y = box_rect.y0 + (pos_pt - crop.y0) * sy
                    xa = box_rect.x0 + (a_pt - crop.x0) * sx
                    xb = box_rect.x0 + (b_pt - crop.x0) * sx
                    pg.draw_line(pymupdf.Point(xa, y), pymupdf.Point(xb, y), color=red, width=0.9, dashes="[2 3]")
                    _draw_filled_arrow(pg, (max(box_rect.x0 - 2.0, pr_x0 - 2.0), y), (max(box_rect.x0 - 20.0, pr_x0 - 22.0), y), color=red, width=2.0, head_len=7.0, head_half_w=4.0)
                    _draw_filled_arrow(pg, (min(box_rect.x1 + 2.0, pr_x1 + 2.0), y), (min(box_rect.x1 + 20.0, pr_x1 + 22.0), y), color=red, width=2.0, head_len=7.0, head_half_w=4.0)

        plate_name = f"{slug}_bgedit.png"
        out[0].get_pixmap(dpi=180, alpha=False).save(str(crops_dir / plate_name))
        out.close()
        return plate_name
    except Exception:
        return None
    finally:
        doc.close()


def _render_plate_worker(task: tuple[str, dict[str, Any], str, str, str | None, str | None]) -> tuple[str, str | None]:
    """Top-level picklable worker for parallel comparison-plate rendering."""
    pdf_path_s, pair, out_dir_s, plate_slug, doi, pp_status = task
    name = _render_comparison_plate(
        Path(pdf_path_s), pair, Path(out_dir_s), plate_slug,
        doi=doi, pubpeer_status=pp_status or "not_checked",
    )
    return plate_slug, name


PICTURE_FORMATS = ("webpage", "image")
MAX_PICTURE_PLATES = 6  # plates for one saved page


def _picture(path: str, loc: dict[str, Any]) -> np.ndarray | None:
    """A picture of a saved web page (or an image file) in RGB, with the places marked that the finding names."""
    from .review.server import source_image

    png = source_image(path, str(loc.get("source") or ""))
    if png is None:
        return None
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.Pixmap(png))
    if pix.alpha:
        pix = pymupdf.Pixmap(pix, 0)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
    h, w = arr.shape[:2]
    for x0, y0, x1, y1 in loc.get("differs") or []:
        _draw_box(arr, x0 * w / 1000, y0 * h / 1000, x1 * w / 1000, y1 * h / 1000, [240, 150, 0], 2)
    for x0, y0, x1, y1 in loc.get("marks") or []:
        _draw_box(arr, x0, y0, x1, y1, [240, 150, 0], 2)
    return arr


def _stretched(arr: np.ndarray) -> np.ndarray:
    """The light part of a picture with its contrast raised: traces of painting and splicing show in the background."""
    gray = arr.astype(np.float32).mean(axis=2)
    mid = float(np.median(gray))
    return np.repeat(np.clip(128 + (gray - mid) * 8, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)


def _short_name(loc: dict[str, Any]) -> str:
    name = re.sub(r"^\d+_", "", str(loc.get("source") or "picture"))
    return name if len(name) <= 44 else f"{name[:18]}...{name[-22:]}"


def _stem(loc: dict[str, Any]) -> str:
    """Name of a picture without its number on the page and its ending, as a review note gives it."""
    return re.sub(r"^\d+_", "", Path(str(loc.get("source") or "?")).stem)


def _picture_plate_worker(task: tuple[str, str | None, dict[str, Any], str, str]) -> tuple[str, str | None]:
    """Comparison plate for two pictures of saved web pages; without a second one, the picture next to
    itself with raised contrast."""
    path, other, pair, out_dir, plate_slug = task
    first, second = pair.get("first") or {}, pair.get("second") or {}
    a = _picture(path, first)
    plain = None if other else _picture(path, {"source": first.get("source")})
    b = _picture(other, second) if other else (_stretched(plain) if plain is not None else None)
    if a is None or b is None:
        return plate_slug, None
    doc = pymupdf.open()
    sides = []
    for arr, label in ((a, _short_name(first)), (b, _short_name(second) if other else "contrast raised")):
        scale = 400.0 / max(arr.shape[:2])
        page = doc.new_page(width=arr.shape[1] * scale, height=arr.shape[0] * scale)
        page.insert_image(page.rect, stream=_arr_to_png_bytes(arr))
        sides.append({"page": len(doc), "bbox": list(page.rect), "label": label})
    return plate_slug, _render_comparison_plate(
        Path(path), {**pair, "first": sides[0], "second": sides[1]}, Path(out_dir), plate_slug, src_doc=doc)


def _picture_legend(path: str, loc: dict[str, Any]) -> str:
    """The page's title and its caption for a picture."""
    from .parse.webpage import PAGE_FILE

    folder = Path(path)
    try:
        page = json.loads((folder if folder.name == PAGE_FILE else folder / PAGE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    caption = next((str(i.get("caption") or "") for i in page.get("images") or [] if i.get("file") == loc.get("source")), "")
    return _clean_ws(f"{page.get('title') or ''}: {caption}")


def _plate_pair(task: tuple[str, str | None, dict[str, Any], str, str]) -> dict[str, Any]:
    """What the report says beside a plate of web pictures: the two names, the match and both captions."""
    path, other, pair, _out, _slug = task
    sides = [(path, pair.get("first") or {})] + ([(other, pair.get("second") or {})] if other else [])
    return {"names": [_short_name(loc) for _, loc in sides], "legends": [_picture_legend(where, loc) for where, loc in sides],
            "changes": list(pair.get("changes") or []), "similarity": pair.get("similarity")}


def _picture_plate_tasks(path: str, findings: list[dict[str, Any]], paths: dict[int, str], out_dir: Path, slug: str,
                         seen: set[Any], limit: int = MAX_PICTURE_PLATES) -> list[tuple[str, str | None, dict[str, Any], str, str]]:
    """What to draw for the findings of a saved web page: each pair of pictures once, also when both
    pages of the pair list it. When a review note names pictures, only the pairs it names."""
    from .review.server import source_image

    def digest(where: str, loc: dict[str, Any]) -> str:
        return hashlib.sha256(source_image(where, str(loc.get("source") or "")) or b"").hexdigest()

    tasks: list[tuple[str, str | None, dict[str, Any], str, str]] = []
    for f in findings:
        details = f.get("details") or {}
        pairs: list[tuple[str | None, dict[str, Any]]] = []
        for pair in details.get("pairs") or []:
            paper = (pair.get("second") or {}).get("paper")
            other = path if paper is None else paths.get(int(paper))
            if other:
                if pair.get("matched_by") == "blot background" and not pair.get("changes"):
                    pair = {**pair, "changes": ["same background, different bands"]}
                pairs.append((other, pair))
        note = str((f.get("verdict") or {}).get("note") or "")
        named = [(o, q, _stem(q.get("first") or {}), _stem(q.get("second") or {})) for o, q in pairs]
        pairs = [(o, q) for o, q, a, b in named if a != b and a in note and b in note] or pairs
        if not pairs and f.get("category") in ("blot_background_painted", "blot_background_cloned", "background_edit"):
            loc = dict(f.get("location") or {})
            loc["marks"] = details.get("boxes") or [ln["box"] for ln in details.get("lines") or [] if ln.get("box")]
            pairs = [(None, {"first": loc, "transform": "identical", "matched_by": f.get("title")})]
        for other, pair in pairs:
            if len(tasks) >= limit:
                return tasks
            key = frozenset((digest(path, pair.get("first") or {}), digest(other, pair.get("second") or {}) if other else f["category"]))
            if key in seen:
                continue
            seen.add(key)
            tasks.append((path, other, pair, str(out_dir), slug if not tasks else f"{slug}_p{len(tasks) + 1}"))
    return tasks


MAX_CROSS_PLATES = 3  # plates of figures shared with other papers, for one paper


def _cross_paper_tasks(path: str, findings: list[dict[str, Any]], paths: dict[int, str], out_dir: Path,
                       slug: str, limit: int = MAX_CROSS_PLATES) -> list[tuple[str, str, dict[str, Any], str, str]]:
    """What to draw for figures a PDF shares with other papers; findings set aside in review are left out."""
    tasks: list[tuple[str, str, dict[str, Any], str, str]] = []
    if Path(path).suffix.lower() != ".pdf":
        return tasks
    for f in findings:
        if (f.get("category") != "image_reuse_across_papers"
                or ((f.get("verdict") or {}).get("verdict") or "") in ("false_positive", "benign")):
            continue
        for pair in (f.get("details") or {}).get("pairs") or []:
            paper = (pair.get("second") or {}).get("paper")
            other = paths.get(int(paper)) if paper is not None else None
            if other and Path(other).suffix.lower() == ".pdf" and len(tasks) < limit:
                tasks.append((path, other, pair, str(out_dir), f"{slug}_cross{len(tasks) + 1}"))
    return tasks


def _cross_paper_names(task: tuple[str, str, dict[str, Any], str, str]) -> list[str]:
    _path, _other, pair, _out, _slug = task
    title = _clean_ws(str((pair.get("second") or {}).get("title") or (pair.get("other") or {}).get("title") or "other paper"))
    title = title if len(title) <= 40 else f"{title[:39].rstrip()}..."
    return [f"this paper, {_where_short(pair.get('first') or {})}", f"{title}, {_where_short(pair.get('second') or {})}"]


def _cross_paper_plate_worker(task: tuple[str, str, dict[str, Any], str, str]) -> tuple[str, str | None]:
    """Comparison plate for one image printed in two PDF papers: the page of each, then the two images."""
    path, other, pair, out_dir, plate_slug = task
    doc = pymupdf.open()
    sides: list[dict[str, Any]] = []
    try:
        for where, loc, name in zip((path, other), (pair.get("first") or {}, pair.get("second") or {}), _cross_paper_names(task)):
            with pymupdf.open(where) as src:
                number = int(loc["page"]) - 1
                doc.insert_pdf(src, from_page=number, to_page=number)
            sides.append({"page": len(doc), "bbox": loc["bbox"], "label": name})
    except (KeyError, TypeError, ValueError, OSError, RuntimeError):
        doc.close()
        return plate_slug, None
    return plate_slug, _render_comparison_plate(
        Path(path), {**pair, "first": sides[0], "second": sides[1]}, Path(out_dir), plate_slug, src_doc=doc)


def _cross_paper_pair(task: tuple[str, str, dict[str, Any], str, str]) -> dict[str, Any]:
    """What the report says beside the plate: both figures, the match and the legend of each."""
    path, other, pair, _out, _slug = task
    legends: list[str] = []
    for where, loc in ((path, pair.get("first") or {}), (other, pair.get("second") or {})):
        key = _norm_fig_key(str(loc.get("figure") or ""))
        caption = _extract_jats_fig_captions(Path(where).with_name("article.xml")).get(key)
        if caption is None and key:
            with pymupdf.open(where) as doc:
                caption = _extract_pdf_page_captions(doc, int(loc.get("page") or 0)).get(key)
        legends.append(caption[1] if caption else "")
    return {"names": _cross_paper_names(task), "legends": legends,
            "changes": list(pair.get("changes") or []), "similarity": pair.get("similarity")}


def _manuscript_status(report: dict[str, Any]) -> str:
    """The paper's status as its notices give it: retracted, concern, corrected or published."""
    kinds = {str((f.get("details") or {}).get("notice")) for f in report.get("findings") or []
             if f.get("category") == "publication_notice"}
    return next((s for k, s in (("retraction", "retracted"), ("concern", "concern"), ("correction", "corrected")) if k in kinds),
                "published")


def curate_issues(
    source_db: str | Path,
    out_dir: str | Path,
    *,
    include: tuple[str, ...] = ("confirmed",),
    min_priority: str | None = None,
    paper_ids: list[int] | None = None,
    pubpeer: bool = False,
    pubpeer_opener: Callable[..., Any] | None = None,
    metrics: bool = False,
    metrics_opener: Callable[..., Any] | None = None,
    copy_files: bool = True,
    workers: int = 1,
) -> dict[str, Any]:
    """Build or update a self-contained documented issues database from a source review Store.

    Returns the machine-readable catalog dict (also written to `<out_dir>/issues_index.json`).
    """
    src_path = Path(source_db)
    dest = Path(out_dir)
    papers_dir = dest / "papers"
    bundles_dir = dest / "bundles"
    crops_dir = dest / "crops"
    for d in (dest, papers_dir, bundles_dir, crops_dir):
        d.mkdir(parents=True, exist_ok=True)

    with Store(src_path) as src_store:
        selected = _select_papers(src_store, include=include, min_priority=min_priority, paper_ids=paper_ids)
        paths = {int(r["id"]): str(r["path"]) for r in src_store.papers()}

    checked_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    dois_set: set[str] = set()
    issns_set: set[str] = set()
    for p in selected:
        doi_val = _paper_doi(p["report"])
        if doi_val:
            dois_set.add(doi_val)
        orig_p = Path(p["path"])
        jats_cand = orig_p if orig_p.suffix.lower() == ".xml" else orig_p.parent / "article.xml"
        if jats_cand.is_file():
            jm = _extract_jats_metadata(jats_cand)
            if jm.get("doi"):
                dois_set.add(str(jm["doi"]))
            if jm.get("issn"):
                issns_set.add(str(jm["issn"]))
        w_issn = (p["report"].get("work") or {}).get("issn")
        if w_issn:
            issns_set.add(str(w_issn))
    dois = sorted(dois_set)
    issns = sorted(issns_set)
    pubpeer_hits: dict[str, dict[str, Any]] = {}
    pubpeer_unanswered: set[str] = set()
    pubpeer_warning: str | None = None
    if pubpeer and dois:
        try:
            pubpeer_hits = lookup_dois(dois, opener=pubpeer_opener)
        except PubPeerUnavailable as exc:
            pubpeer_hits, pubpeer_unanswered = exc.hits, set(exc.unanswered)
            pubpeer_warning = f"PubPeer lookup incomplete: {exc}"
        except Exception as exc:
            pubpeer_warning = f"PubPeer lookup failed: {exc}"

    metrics_hits: dict[str, dict[str, Any]] = {}
    metrics_warning: str | None = None
    if metrics and (dois or issns):
        try:
            metrics_hits = lookup_bibliometrics(dois, issns=issns, opener=metrics_opener)
        except Exception as exc:
            metrics_warning = f"Bibliometrics lookup failed: {exc}"

    used_slugs: set[str] = set()
    records: list[dict[str, Any]] = []
    out_db = dest / "issues.sqlite"

    with Store(out_db) as dst_store:
        for paper in selected:
            base_slug = _paper_slug(paper)
            slug = base_slug
            n = 2
            while slug in used_slugs:
                slug = f"{base_slug}_{n}"
                n += 1
            used_slugs.add(slug)

            rep = copy.deepcopy(paper["report"])
            orig_path = Path(paper["path"])
            archived_rel: str | None = None
            sha = (rep.get("file") or {}).get("sha256")
            active_path = orig_path

            if copy_files and orig_path.is_file():
                pdir = papers_dir / slug
                pdir.mkdir(parents=True, exist_ok=True)
                dst_file = pdir / orig_path.name
                if orig_path.resolve() != dst_file.resolve():
                    shutil.copy2(orig_path, dst_file)
                # Copy companion article.xml if sitting alongside paper.pdf
                companion = orig_path.parent / "article.xml"
                if orig_path.name != "article.xml" and companion.is_file():
                    dst_xml = pdir / "article.xml"
                    if companion.resolve() != dst_xml.resolve():
                        shutil.copy2(companion, dst_xml)
                if orig_path.name == "page.json":  # a saved web page: its pictures are beside it
                    for img in json.loads(orig_path.read_text(encoding="utf-8")).get("images") or []:
                        picture = orig_path.parent / Path(str(img.get("file") or "")).name
                        if picture.is_file():
                            shutil.copy2(picture, pdir / picture.name)
                active_path = dst_file
                archived_rel = f"papers/{slug}/{dst_file.name}"
                rep.setdefault("file", {})["path"] = str(dst_file)
                sha = hashlib.sha256(dst_file.read_bytes()).hexdigest()
                rep["file"]["sha256"] = sha

            meta = _extract_paper_metadata(rep, active_path, orig_path, slug)
            doi = meta["doi"]
            if doi and not (rep.get("paper") or {}).get("doi"):
                rep.setdefault("paper", {})["doi"] = doi
            if meta["title"] and not (rep.get("paper") or {}).get("title"):
                rep.setdefault("paper", {})["title"] = meta["title"]
            hit = pubpeer_hits.get(doi.lower()) if doi else None
            if not doi:
                pp_status = "no_doi"
                pp_comments: int | None = None
                pp_url: str | None = None
            elif not pubpeer:
                pp_status = "not_checked"
                pp_comments = None
                pp_url = None
            elif pubpeer_warning and (not pubpeer_unanswered or doi.lower() in pubpeer_unanswered):
                pp_status = "lookup_failed"
                pp_comments = None
                pp_url = None
            elif hit and int(hit.get("total_comments", 0)) > 0:
                pp_status = "already_on_pubpeer"
                pp_comments = int(hit["total_comments"])
                pp_url = hit.get("url")
            else:
                pp_status = "unreported"
                pp_comments = 0
                pp_url = None

            work = dict(rep.get("work") or {})
            work["pubpeer_validation"] = {
                "status": pp_status,
                "comments": pp_comments,
                "url": pp_url,
                "checked_at": checked_at if pubpeer else None,
            }
            m_hit = metrics_hits.get(normalize_doi(doi)) if doi else None
            if not m_hit and meta.get("issn"):
                m_hit = metrics_hits.get(f"issn:{normalize_issn(meta['issn'])}")
            citation_count = meta.get("citation_count")
            journal_impact_2yr = meta.get("journal_impact_2yr")
            journal_h_index = meta.get("journal_h_index")
            metrics_source = meta.get("metrics_source")
            if m_hit:
                if m_hit.get("citation_count") is not None:
                    citation_count = m_hit["citation_count"]
                if m_hit.get("journal_impact_2yr") is not None:
                    journal_impact_2yr = m_hit["journal_impact_2yr"]
                if m_hit.get("journal_h_index") is not None:
                    journal_h_index = m_hit["journal_h_index"]
                if m_hit.get("metrics_source"):
                    metrics_source = m_hit["metrics_source"]
                if not meta.get("institutions") and m_hit.get("institutions"):
                    meta["institutions"] = "; ".join(str(x) for x in m_hit["institutions"][:6])
            if citation_count is not None:
                work["citation_count"] = citation_count
            if journal_impact_2yr is not None:
                work["journal_impact_2yr"] = journal_impact_2yr
            if journal_h_index is not None:
                work["journal_h_index"] = journal_h_index
            if metrics_source:
                work["metrics_source"] = metrics_source
            if meta.get("institutions"):
                work["institutions"] = meta["institutions"]
            for k in ("authors", "journal", "published_year", "pmcid", "pmid"):
                if meta.get(k) and not work.get(k):
                    work[k] = meta[k]
            rep["work"] = work

            # Strip attached verdict objects before add_report, then re-apply verdicts cleanly
            saved_verdicts: list[tuple[str, str, str]] = []
            cross_paper_cats = {"provenance_cluster", "text_reuse", "image_reuse_across_papers", "blot_background_reuse"}
            preserved_cross: list[dict[str, Any]] = []
            for f in rep.get("findings") or []:
                v = f.pop("verdict", None)
                f.pop("key", None)
                if isinstance(v, dict) and v.get("verdict"):
                    saved_verdicts.append((finding_key(f), v["verdict"], v.get("note", "")))
                if f.get("category") in cross_paper_cats:
                    preserved_cross.append(copy.deepcopy(f))

            pid = dst_store.add_report(rep)
            for fkey, verdict, note in saved_verdicts:
                dst_store.set_verdict(pid, fkey, verdict, note)

            curated = dst_store.paper(pid)
            assert curated is not None
            # Re-attach cross-paper findings discovered in the larger source batch (Store.add_report
            # clears them when dst_store doesn't hold the full source batch's cross-paper indexes)
            if preserved_cross:
                cur_list = curated["report"].setdefault("findings", [])
                cur_keys = {(f.get("category"), f.get("title")) for f in cur_list}
                v_map = {fk: (vd, nt) for fk, vd, nt in saved_verdicts}
                added_cross = False
                for xf in preserved_cross:
                    if (xf.get("category"), xf.get("title")) not in cur_keys:
                        fk = finding_key(xf)
                        if fk in v_map:
                            xf["verdict"] = {"verdict": v_map[fk][0], "note": v_map[fk][1]}
                        cur_list.append(xf)
                        cur_keys.add((xf.get("category"), xf.get("title")))
                        added_cross = True
                if added_cross:
                    # Also persist the restored cross-paper finding into the stored report JSON
                    with sqlite3.connect(out_db) as fix_con:
                        clean_rep = copy.deepcopy(curated["report"])
                        for cf in clean_rep.get("findings") or []:
                            cf.pop("verdict", None)
                            cf.pop("key", None)
                        fix_con.execute(
                            "UPDATE papers SET report = ? WHERE id = ?",
                            (json.dumps(clean_rep, ensure_ascii=False), pid),
                        )
                        fix_con.commit()
            exp_include = _export_include_for(curated, include)
            md_path = bundles_dir / f"{slug}.md"
            zip_path = bundles_dir / f"{slug}.zip"
            md_path.write_text(export_markdown(curated, include=exp_include), encoding="utf-8")
            zip_path.write_bytes(export_bundle(curated, include=exp_include))

            # Render high-res context, zoomed side-by-side, and up to 3 annotated comparison plates
            ctx_rel: str | None = None
            zoom_rel: str | None = None
            plate_rel: str | None = None
            plate_rels: list[str] = []
            plate_pairs: list[dict[str, Any] | None] = []
            top_transform: str | None = None
            dup_findings = [
                f for f in (curated["report"].get("findings") or [])
                if f.get("category") == "image_duplication"
                and (exp_include == ("all",) or ((f.get("verdict") or {}).get("verdict") or "") in exp_include)
                and (f.get("details") or {}).get("pairs")
            ]
            if not dup_findings:
                # Fallback: also render plates for strong/moderate unreviewed image_duplication leads on curated papers
                dup_findings = [
                    f for f in (curated["report"].get("findings") or [])
                    if f.get("category") == "image_duplication"
                    and ((f.get("verdict") or {}).get("verdict") or "") not in ("false_positive", "benign")
                    and f.get("strength") in ("strong", "moderate")
                    and (f.get("details") or {}).get("pairs")
                ]
            if dup_findings:
                all_pairs = [
                    pr for df in dup_findings
                    for pr in _noted_pairs_first((df.get("details") or {}).get("pairs") or [], (df.get("verdict") or {}).get("note"))
                ]
                top_pair = all_pairs[0]
                top_transform = _transform_label(top_pair)
                if active_path.suffix.lower() == ".pdf":
                    rendered = _render_top_image_crops(active_path, top_pair, crops_dir, slug)
                    if rendered:
                        ctx_rel = f"crops/{rendered[0]}"
                        zoom_rel = f"crops/{rendered[1]}"
                    import zipfile
                    # Render up to 3 distinct-bbox comparison plates so multi-figure duplications are never hidden
                    seen_boxes: set[tuple[Any, ...]] = set()
                    plate_tasks: list[tuple[str, dict[str, Any], str, str, str | None, str | None]] = []
                    for pr in all_pairs:
                        if len(plate_tasks) >= 3:
                            break
                        pa0, pb0 = pr.get("first") or {}, pr.get("second") or {}
                        sig = (
                            pa0.get("page"), tuple(round(float(v), 1) for v in (pa0.get("bbox") or [])),
                            pb0.get("page"), tuple(round(float(v), 1) for v in (pb0.get("bbox") or [])),
                        )
                        if sig in seen_boxes:
                            continue
                        seen_boxes.add(sig)
                        plate_slug = slug if not plate_tasks else f"{slug}_p{len(plate_tasks) + 1}"
                        plate_tasks.append((str(active_path), pr, str(crops_dir), plate_slug, doi, pp_status))
                    if workers > 1 and len(plate_tasks) > 1:
                        with ProcessPoolExecutor(max_workers=min(workers, len(plate_tasks))) as ppool:
                            rendered_plates = list(ppool.map(_render_plate_worker, plate_tasks))
                    else:
                        rendered_plates = [_render_plate_worker(t) for t in plate_tasks]
                    for _pslug, plate_name in rendered_plates:
                        if plate_name:
                            plate_rels.append(f"crops/{plate_name}")
                            with zipfile.ZipFile(zip_path, "a", compression=zipfile.ZIP_DEFLATED) as zf:
                                zf.write(crops_dir / plate_name, f"images/{plate_name}")
                    plate_rel = plate_rels[0] if plate_rels else None

            if not plate_rels and active_path.suffix.lower() == ".pdf":
                bg_findings = [
                    f for f in (curated["report"].get("findings") or [])
                    if f.get("category") == "background_edit"
                    and (exp_include == ("all",) or ((f.get("verdict") or {}).get("verdict") or "") in exp_include)
                ]
                if bg_findings:
                    bg_plate = _render_background_edit_plate(active_path, bg_findings[0], crops_dir, slug)
                    if bg_plate:
                        plate_rels.append(f"crops/{bg_plate}")
                        plate_rel = plate_rels[0]

            if (rep.get("file") or {}).get("format") in PICTURE_FORMATS:
                wanted = [f for f in curated["report"].get("findings") or []
                          if exp_include == ("all",) or ((f.get("verdict") or {}).get("verdict") or "") in exp_include]
                for task in _picture_plate_tasks(str(active_path), wanted, paths, crops_dir, slug, set()):
                    name = _picture_plate_worker(task)[1]
                    if name:
                        plate_rels.append(f"crops/{name}")
                        plate_pairs.append(_plate_pair(task))
                plate_rel = plate_rels[0] if plate_rels else None

            cross_tasks = _cross_paper_tasks(str(orig_path), curated["report"].get("findings") or [], paths, crops_dir, slug)
            if cross_tasks:
                import zipfile

                plate_pairs += [None] * (len(plate_rels) - len(plate_pairs))
                with zipfile.ZipFile(zip_path, "a", compression=zipfile.ZIP_DEFLATED) as zf:
                    for cross_task in cross_tasks:
                        name = _cross_paper_plate_worker(cross_task)[1]
                        if name:
                            plate_rels.append(f"crops/{name}")
                            plate_pairs.append(_cross_paper_pair(cross_task))
                            zf.write(crops_dir / name, f"images/{name}")
                plate_rel = plate_rels[0] if plate_rels else None

            # Preserve any pre-attached cross-paper plate (copied into crops_dir if provided on finding details)
            if not plate_rels:
                for xf in curated["report"].get("findings") or []:
                    pre = (xf.get("details") or {}).get("comparison_plate_src")
                    if pre and Path(pre).is_file():
                        dst_pl = crops_dir / f"{slug}_cross.png"
                        shutil.copy2(pre, dst_pl)
                        plate_rels.append(f"crops/{dst_pl.name}")
                        plate_rel = plate_rels[0]
                        break

            # Extract verbatim figure legends for visual findings so reviewers can directly verify allowed reuse
            figure_legends = _extract_figure_legends(active_path, orig_path, curated["report"].get("findings") or [])

            # Preserve ALL non-dismissed findings across EVERY category (confirmed first, then automated)
            dismissed = {"false_positive", "benign"} - set(include)
            raw_findings: list[tuple[int, int, dict[str, Any], bool]] = []
            for f in curated["report"].get("findings") or []:
                v_str = str((f.get("verdict") or {}).get("verdict") or "")
                if "all" not in include and v_str in dismissed:
                    continue
                is_confirmed = bool(v_str and (v_str == "confirmed" or v_str in include))
                raw_findings.append((0 if is_confirmed else 1, -STRENGTH_RANK.get(str(f.get("strength") or ""), 0), f, is_confirmed))
            raw_findings.sort(key=lambda item: (item[0], item[1]))

            structured_findings: list[dict[str, Any]] = []
            for _ord_c, _ord_s, f, is_confirmed in raw_findings:
                v_obj = f.get("verdict") or {}
                err_type, err_subtype = _error_type_and_subtype(f)
                structured_findings.append({
                    "category": f.get("category"),
                    "error_type": err_type,
                    "error_subtype": err_subtype,
                    "strength": f.get("strength"),
                    "status": "confirmed" if is_confirmed else "automated",
                    "title": f.get("title"),
                    "location_text": _finding_location_text(f),
                    "operator": _finding_operator(f),
                    "evidence": f.get("evidence"),
                    "specifics": _finding_specifics(f),
                    "explanation": f.get("explanation"),
                    "verdict": v_obj.get("verdict"),
                    "note": v_obj.get("note", ""),
                    "comparison_plate": plate_rel if f.get("category") in ("image_duplication", "image_reuse_across_papers") else None,
                    "details": f.get("details") or {},
                })

            error_types_list = sorted({str(f["error_type"]) for f in structured_findings if f.get("error_type")})
            confirmed_error_types = sorted({
                str(f["error_type"])
                for f in structured_findings
                if f.get("status") == "confirmed" and f.get("error_type")
            })
            refs_info = curated["report"].get("references") or {}
            refs_checked = bool(refs_info.get("checked"))
            manuscript_status = str(work.get("manuscript_status") or _manuscript_status(rep))
            records.append({
                "paper_id": pid,
                "slug": slug,
                "title": meta["title"],
                "authors": meta["authors"],
                "authors_list": meta["authors_list"],
                "author_count": meta["author_count"],
                "journal": meta["journal"],
                "journal_abbrev": meta["journal_abbrev"],
                "issn": meta["issn"],
                "publisher": meta["publisher"],
                "published_year": meta["published_year"],
                "published_date": meta["published_date"],
                "received_date": meta["received_date"],
                "accepted_date": meta["accepted_date"],
                "review_days": meta["review_days"],
                "open_access_status": meta["open_access_status"],
                "license": meta["license"],
                "article_type": meta["article_type"],
                "has_supplement": meta["has_supplement"],
                "field": meta["field"],
                "subjects_keywords": meta["subjects_keywords"],
                "countries": meta["countries"],
                "institutions": meta["institutions"],
                "corresponding_email_domains": meta["corresponding_email_domains"],
                "funders": meta["funders"],
                "funder_count": meta["funder_count"],
                "pmcid": meta["pmcid"],
                "pmid": meta["pmid"],
                "doi": doi,
                "doi_url": meta["doi_url"],
                "pmc_url": meta["pmc_url"],
                "pubpeer_search_url": meta["pubpeer_search_url"],
                "pubpeer_status": pp_status,
                "pubpeer_comments": pp_comments,
                "pubpeer_url": pp_url,
                "pubpeer_checked_at": checked_at if pubpeer else None,
                "citation_count": citation_count,
                "journal_impact_2yr": journal_impact_2yr,
                "journal_h_index": journal_h_index,
                "metrics_source": metrics_source,
                "metrics_checked_at": checked_at if metrics else None,
                "cohort": str(work.get("cohort") or "baseline"),
                "seed_doi": work.get("seed_doi"),
                "seed_author": work.get("seed_author_name"),
                "manuscript_status": manuscript_status,
                "curated_at": checked_at,
                "priority": curated["report"].get("priority", "none"),
                "error_types": error_types_list,
                "confirmed_error_types": confirmed_error_types,
                "transformation": top_transform,
                "references_checked": refs_checked,
                "references_total": int(refs_info.get("total") or 0) if refs_checked else None,
                "references_found": int(refs_info.get("found") or 0) if refs_checked else None,
                "references_retracted": int(refs_info.get("retracted") or 0) if refs_checked else None,
                "references_eoc": int(refs_info.get("expression_of_concern") or 0) if refs_checked else None,
                "references_mismatch": int(refs_info.get("mismatch") or 0) if refs_checked else None,
                "references_not_found": int(refs_info.get("not_found") or 0) if refs_checked else None,
                "file_relpath": archived_rel,
                "file_sha256": sha,
                "evidence_md": f"bundles/{slug}.md",
                "evidence_zip": f"bundles/{slug}.zip",
                "comparison_plate": plate_rel,
                "comparison_plates": plate_rels,
                "plate_pairs": plate_pairs,
                "figure_legends": figure_legends,
                "context_crop": ctx_rel,
                "zoom_crop": zoom_rel,
                "findings": structured_findings,
            })

    _compute_cross_paper_links(records)

    cat_counts: Counter[str] = Counter()
    err_type_counts: Counter[str] = Counter()
    field_counts: Counter[str] = Counter()
    year_counts: Counter[str] = Counter()
    oa_counts: Counter[str] = Counter()
    total_findings = 0
    confirmed_findings = 0
    for r in records:
        field_counts[str(r.get("field") or "Unknown")] += 1
        year_counts[str(r.get("published_year") or "Unknown")] += 1
        oa_counts[str(r.get("open_access_status") or "unknown")] += 1
        for f in r["findings"]:
            total_findings += 1
            if f["status"] == "confirmed":
                confirmed_findings += 1
            if f.get("category"):
                cat_counts[str(f["category"])] += 1
            if f.get("error_type"):
                err_type_counts[str(f["error_type"])] += 1

    summary_counts = {
        "total_papers": len(records),
        "total_findings": total_findings,
        "confirmed_findings": confirmed_findings,
        "automated_findings": total_findings - confirmed_findings,
        "references_checked_papers": sum(1 for r in records if r["references_checked"]),
        "unreported_on_pubpeer": sum(1 for r in records if r["pubpeer_status"] == "unreported"),
        "already_on_pubpeer": sum(1 for r in records if r["pubpeer_status"] == "already_on_pubpeer"),
        "no_doi": sum(1 for r in records if r["pubpeer_status"] == "no_doi"),
        "not_checked": sum(1 for r in records if r["pubpeer_status"] in ("not_checked", "lookup_failed")),
        "papers_with_citations": sum(1 for r in records if r.get("citation_count") is not None),
        "papers_with_journal_impact": sum(1 for r in records if r.get("journal_impact_2yr") is not None),
    }
    catalog: dict[str, Any] = {
        "generated_at": checked_at,
        "tool_version": __version__,
        "source_db": str(src_path),
        "issues_db": str(out_db),
        "report_html": str(dest / "REPORT.html"),
        "papers_csv": str(dest / "issues_papers.csv"),
        "findings_csv": str(dest / "issues_findings.csv"),
        "pubpeer_validated": bool(pubpeer and not pubpeer_warning),
        "pubpeer_warning": pubpeer_warning,
        "metrics_enriched": bool(metrics and not metrics_warning),
        "metrics_warning": metrics_warning,
        "counts": summary_counts,
        "counts_by_category": dict(sorted(cat_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "counts_by_error_type": dict(sorted(err_type_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "counts_by_field": dict(sorted(field_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "counts_by_year": dict(sorted(year_counts.items(), key=lambda kv: kv[0])),
        "counts_by_open_access": dict(sorted(oa_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "issues": records,
    }
    _write_curated_sqlite_tables(out_db, records, checked_at)
    _write_curated_csvs(dest, records)
    (dest / "issues_index.json").write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (dest / "CATALOG.md").write_text(format_catalog_markdown(catalog), encoding="utf-8")
    (dest / "REPORT.html").write_text(format_report_html(catalog), encoding="utf-8")
    return catalog


_CURATED_SQL_SCHEMA = """
DROP TABLE IF EXISTS curated_findings;
DROP TABLE IF EXISTS curated_papers;
CREATE TABLE curated_papers (
    slug TEXT PRIMARY KEY,
    paper_id INTEGER,
    title TEXT NOT NULL,
    authors TEXT,
    author_count INTEGER,
    journal TEXT,
    journal_abbrev TEXT,
    issn TEXT,
    publisher TEXT,
    published_year TEXT,
    published_date TEXT,
    received_date TEXT,
    accepted_date TEXT,
    review_days INTEGER,
    open_access_status TEXT,
    license TEXT,
    article_type TEXT,
    has_supplement INTEGER,
    field TEXT,
    subjects_keywords TEXT,
    countries TEXT,
    institutions TEXT,
    corresponding_email_domains TEXT,
    funders TEXT,
    funder_count INTEGER,
    pmcid TEXT,
    pmid TEXT,
    doi TEXT,
    doi_url TEXT,
    pmc_url TEXT,
    priority TEXT,
    manuscript_status TEXT,
    curated_at TEXT,
    pubpeer_status TEXT,
    pubpeer_comments INTEGER,
    pubpeer_url TEXT,
    pubpeer_checked_at TEXT,
    citation_count INTEGER,
    journal_impact_2yr REAL,
    journal_h_index INTEGER,
    metrics_source TEXT,
    cohort TEXT,
    seed_doi TEXT,
    seed_author TEXT,
    references_checked INTEGER NOT NULL DEFAULT 0,
    references_total INTEGER,
    references_found INTEGER,
    references_retracted INTEGER,
    references_eoc INTEGER,
    references_mismatch INTEGER,
    references_not_found INTEGER,
    total_findings INTEGER NOT NULL DEFAULT 0,
    confirmed_findings INTEGER NOT NULL DEFAULT 0,
    error_types TEXT,
    confirmed_error_types TEXT,
    categories TEXT,
    primary_transformation TEXT,
    comparison_plate TEXT,
    comparison_plates_json TEXT,
    figure_legends_json TEXT,
    cross_paper_peers_json TEXT,
    file_relpath TEXT,
    file_sha256 TEXT,
    evidence_md TEXT,
    evidence_zip TEXT
);
CREATE TABLE curated_findings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_slug TEXT NOT NULL REFERENCES curated_papers(slug) ON DELETE CASCADE,
    paper_id INTEGER,
    doi TEXT,
    pmcid TEXT,
    journal TEXT,
    publisher TEXT,
    published_year TEXT,
    open_access_status TEXT,
    field TEXT,
    institutions TEXT,
    citation_count INTEGER,
    journal_impact_2yr REAL,
    error_type TEXT NOT NULL,
    error_subtype TEXT NOT NULL,
    category TEXT NOT NULL,
    strength TEXT NOT NULL,
    status TEXT NOT NULL,
    verdict TEXT,
    reviewer_note TEXT,
    title TEXT NOT NULL,
    location_text TEXT,
    operator TEXT,
    evidence TEXT,
    specifics_text TEXT,
    explanation TEXT,
    comparison_plate TEXT,
    details_json TEXT
);
CREATE TABLE IF NOT EXISTS longitudinal_snapshots (
    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
    observed_at TEXT NOT NULL,
    paper_slug TEXT NOT NULL,
    doi TEXT,
    journal TEXT,
    published_year TEXT,
    field TEXT,
    open_access_status TEXT,
    manuscript_status TEXT,
    pubpeer_status TEXT,
    pubpeer_comments INTEGER,
    citation_count INTEGER,
    journal_impact_2yr REAL,
    confirmed_findings INTEGER NOT NULL DEFAULT 0,
    total_findings INTEGER NOT NULL DEFAULT 0,
    confirmed_error_types TEXT
);
CREATE INDEX idx_curated_papers_field ON curated_papers(field);
CREATE INDEX idx_curated_papers_year ON curated_papers(published_year);
CREATE INDEX idx_curated_papers_journal ON curated_papers(journal);
CREATE INDEX idx_curated_findings_cat ON curated_findings(category);
CREATE INDEX idx_curated_findings_err ON curated_findings(error_type, error_subtype);
CREATE INDEX idx_curated_findings_slug ON curated_findings(paper_slug);
CREATE INDEX idx_curated_findings_status ON curated_findings(status);
CREATE INDEX IF NOT EXISTS idx_longitudinal_slug ON longitudinal_snapshots(paper_slug, observed_at);
"""


def _norm_author_keys(name: str) -> set[str]:
    """Return normalized name keys (including swapped First/Last token order) for robust author matching."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (name or "").lower())
    toks = [t for t in cleaned.split() if t]
    if not toks:
        return set()
    keys = {" ".join(toks)}
    if len(toks) == 2:
        keys.add(f"{toks[1]} {toks[0]}")
    return keys


def _compute_cross_paper_links(records: list[dict[str, Any]]) -> None:
    """Resolve peer papers for `image_reuse_across_papers` findings and compute exact author overlap."""
    by_slug: dict[str, dict[str, Any]] = {str(r["slug"]): r for r in records}
    by_pmc: dict[str, dict[str, Any]] = {
        str(r["pmcid"]).upper(): r for r in records if r.get("pmcid")
    }
    by_sha: dict[str, dict[str, Any]] = {
        str(r["file_sha256"]): r for r in records if r.get("file_sha256")
    }

    for r in records:
        xfs = [
            f for f in (r.get("findings") or [])
            if f.get("category") == "image_reuse_across_papers"
        ]
        if not xfs:
            r["cross_paper_peers"] = []
            continue

        self_slug = str(r["slug"])
        self_pmc = str(r.get("pmcid") or "").upper()
        peer_recs: list[dict[str, Any]] = []
        seen_peers: set[str] = {self_slug}

        def _add_peer(cand: dict[str, Any] | None) -> None:
            if not cand:
                return
            pslug = str(cand["slug"])
            if pslug not in seen_peers:
                seen_peers.add(pslug)
                peer_recs.append(cand)

        for xf in xfs:
            d = xf.get("details") or {}
            # 1. Check explicit PMC IDs mentioned in reviewer note / evidence first (confirmed peer!)
            for txt_src in (xf.get("note"), xf.get("evidence")):
                if not txt_src:
                    continue
                for m in re.finditer(r"\b(PMC\d+)\b", str(txt_src), re.I):
                    pm = m.group(1).upper()
                    if pm != self_pmc and pm in by_pmc:
                        _add_peer(by_pmc[pm])
            # 2. Check peer SHA256s / titles in details["pairs"] or details["matches"]
            for item in list(d.get("pairs") or []) + list(d.get("matches") or []):
                if not isinstance(item, dict):
                    continue
                for sha_k in ("other_sha256", "other", "sha256", "sha_b", "sha_a"):
                    sv = item.get(sha_k)
                    if isinstance(sv, str) and sv in by_sha:
                        _add_peer(by_sha[sv])
                for pm_k in ("other_pmcid", "other_slug", "other_title"):
                    pv = item.get(pm_k)
                    if isinstance(pv, str):
                        m_pm = re.search(r"\b(PMC\d+)\b", pv, re.I)
                        if m_pm and m_pm.group(1).upper() in by_pmc:
                            _add_peer(by_pmc[m_pm.group(1).upper()])
                        elif pv in by_slug:
                            _add_peer(by_slug[pv])

        my_authors: list[str] = list(r.get("authors_list") or [])
        if not my_authors and r.get("authors"):
            base_a = re.sub(r"\s+et\s+al\..*$", "", str(r["authors"]), flags=re.I)
            my_authors = [x.strip() for x in base_a.split(",") if x.strip()]

        peers_out: list[dict[str, Any]] = []
        for peer in peer_recs:
            p_authors: list[str] = list(peer.get("authors_list") or [])
            if not p_authors and peer.get("authors"):
                base_p = re.sub(r"\s+et\s+al\..*$", "", str(peer["authors"]), flags=re.I)
                p_authors = [x.strip() for x in base_p.split(",") if x.strip()]
            p_keyset: set[str] = set()
            for pa in p_authors:
                p_keyset.update(_norm_author_keys(pa))
            shared = [a for a in my_authors if _norm_author_keys(a) & p_keyset]
            peers_out.append({
                "peer_slug": peer["slug"],
                "peer_pmcid": peer.get("pmcid"),
                "peer_title": peer.get("title"),
                "peer_journal": peer.get("journal"),
                "peer_year": peer.get("published_year"),
                "peer_doi": peer.get("doi"),
                "peer_authors": peer.get("authors"),
                "peer_author_count": peer.get("author_count") or len(p_authors),
                "peer_institutions": peer.get("institutions"),
                "shared_authors": shared,
                "shared_author_count": len(shared),
                "author_overlap_status": "shared_authors" if shared else "no_shared_authors",
            })
        r["cross_paper_peers"] = peers_out


def _write_curated_sqlite_tables(db_path: Path, records: list[dict[str, Any]], observed_at: str) -> None:
    """Populate normalized `curated_papers` & `curated_findings` tables and append a `longitudinal_snapshots` observation."""
    con = sqlite3.connect(db_path)
    try:
        con.execute("PRAGMA foreign_keys = ON")
        con.executescript(_CURATED_SQL_SCHEMA)
        snap_cols = {row[1] for row in con.execute("PRAGMA table_info(longitudinal_snapshots)").fetchall()}
        for col, ctype in (("citation_count", "INTEGER"), ("journal_impact_2yr", "REAL")):
            if col not in snap_cols:
                con.execute(f"ALTER TABLE longitudinal_snapshots ADD COLUMN {col} {ctype}")
        for r in records:
            findings = r.get("findings") or []
            cats = ", ".join(sorted({str(f["category"]) for f in findings if f.get("category")}))
            err_types = ", ".join(r.get("error_types") or [])
            conf_err_types = ", ".join(r.get("confirmed_error_types") or [])
            n_conf = sum(1 for f in findings if f.get("status") == "confirmed")
            has_supp = None if r.get("has_supplement") is None else (1 if r["has_supplement"] else 0)
            con.execute(
                """INSERT INTO curated_papers (
                    slug, paper_id, title, authors, author_count, journal, journal_abbrev, issn, publisher,
                    published_year, published_date, received_date, accepted_date, review_days,
                    open_access_status, license, article_type, has_supplement, field, subjects_keywords,
                    countries, institutions, corresponding_email_domains, funders, funder_count,
                    pmcid, pmid, doi, doi_url, pmc_url, priority, manuscript_status, curated_at,
                    pubpeer_status, pubpeer_comments, pubpeer_url, pubpeer_checked_at,
                    citation_count, journal_impact_2yr, journal_h_index, metrics_source,
                    cohort, seed_doi, seed_author,
                    references_checked, references_total, references_found, references_retracted, references_eoc,
                    references_mismatch, references_not_found, total_findings, confirmed_findings,
                    error_types, confirmed_error_types, categories, primary_transformation,
                    comparison_plate, comparison_plates_json, figure_legends_json, cross_paper_peers_json, file_relpath, file_sha256, evidence_md, evidence_zip
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    r["slug"], r["paper_id"], r["title"], r.get("authors"), r.get("author_count"),
                    r.get("journal"), r.get("journal_abbrev"), r.get("issn"), r.get("publisher"),
                    r.get("published_year"), r.get("published_date"), r.get("received_date"),
                    r.get("accepted_date"), r.get("review_days"), r.get("open_access_status"),
                    r.get("license"), r.get("article_type"), has_supp, r.get("field"), r.get("subjects_keywords"),
                    r.get("countries"), r.get("institutions"), r.get("corresponding_email_domains"),
                    r.get("funders"), r.get("funder_count"), r.get("pmcid"), r.get("pmid"), r.get("doi"),
                    r.get("doi_url"), r.get("pmc_url"), r.get("priority"), r.get("manuscript_status"),
                    r.get("curated_at"), r.get("pubpeer_status"), r.get("pubpeer_comments"), r.get("pubpeer_url"),
                    r.get("pubpeer_checked_at"), r.get("citation_count"), r.get("journal_impact_2yr"),
                    r.get("journal_h_index"), r.get("metrics_source"),
                    r.get("cohort"), r.get("seed_doi"), r.get("seed_author"),
                    1 if r.get("references_checked") else 0, r.get("references_total"),
                    r.get("references_found"), r.get("references_retracted"), r.get("references_eoc"),
                    r.get("references_mismatch"), r.get("references_not_found"), len(findings), n_conf,
                    err_types, conf_err_types, cats, r.get("transformation"), r.get("comparison_plate"),
                    json.dumps(r.get("comparison_plates") or [], ensure_ascii=False),
                    json.dumps(r.get("figure_legends") or [], ensure_ascii=False),
                    json.dumps(r.get("cross_paper_peers") or [], ensure_ascii=False),
                    r.get("file_relpath"), r.get("file_sha256"), r.get("evidence_md"), r.get("evidence_zip"),
                ),
            )
            con.execute(
                """INSERT INTO longitudinal_snapshots (
                    observed_at, paper_slug, doi, journal, published_year, field, open_access_status,
                    manuscript_status, pubpeer_status, pubpeer_comments, citation_count, journal_impact_2yr,
                    confirmed_findings, total_findings, confirmed_error_types
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    observed_at, r["slug"], r.get("doi"), r.get("journal"), r.get("published_year"),
                    r.get("field"), r.get("open_access_status"), r.get("manuscript_status"),
                    r.get("pubpeer_status"), r.get("pubpeer_comments"), r.get("citation_count"),
                    r.get("journal_impact_2yr"), n_conf, len(findings), conf_err_types,
                ),
            )
            for f in findings:
                con.execute(
                    """INSERT INTO curated_findings (
                        paper_slug, paper_id, doi, pmcid, journal, publisher, published_year,
                        open_access_status, field, institutions, citation_count, journal_impact_2yr,
                        error_type, error_subtype,
                        category, strength, status, verdict, reviewer_note, title,
                        location_text, operator, evidence, specifics_text, explanation,
                        comparison_plate, details_json
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        r["slug"], r["paper_id"], r.get("doi"), r.get("pmcid"), r.get("journal"),
                        r.get("publisher"), r.get("published_year"), r.get("open_access_status"), r.get("field"),
                        r.get("institutions"), r.get("citation_count"), r.get("journal_impact_2yr"),
                        f.get("error_type") or "", f.get("error_subtype") or "",
                        f.get("category") or "", f.get("strength") or "", f.get("status") or "automated",
                        f.get("verdict"), f.get("note") or "", f.get("title") or "",
                        f.get("location_text") or "", f.get("operator") or "", f.get("evidence") or "",
                        " | ".join(f.get("specifics") or []), f.get("explanation") or "",
                        f.get("comparison_plate"), json.dumps(f.get("details") or {}, ensure_ascii=False),
                    ),
                )
        con.commit()
    finally:
        con.close()


def _write_curated_csvs(dest: Path, records: list[dict[str, Any]]) -> None:
    """Write longitudinal-study & Excel-friendly UTF-8-BOM CSV exports (`issues_papers.csv`, `issues_findings.csv`)."""
    paper_cols = [
        "slug", "title", "authors", "author_count", "journal", "journal_abbrev", "issn", "publisher",
        "published_year", "published_date", "received_date", "accepted_date", "review_days",
        "open_access_status", "license", "article_type", "has_supplement", "field", "subjects_keywords",
        "countries", "institutions", "corresponding_email_domains", "funders", "funder_count",
        "pmcid", "pmid", "doi", "doi_url", "priority", "manuscript_status", "curated_at",
        "pubpeer_status", "pubpeer_comments", "pubpeer_url",
        "citation_count", "journal_impact_2yr", "journal_h_index", "metrics_source",
        "cohort", "seed_doi", "seed_author",
        "references_checked", "references_total", "references_found", "references_retracted",
        "references_eoc", "references_mismatch", "references_not_found",
        "confirmed_findings", "total_findings", "error_types", "confirmed_error_types",
        "categories", "primary_transformation",
        "comparison_plate", "comparison_plates", "file_relpath", "file_sha256", "evidence_md", "evidence_zip",
    ]
    with (dest / "issues_papers.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=paper_cols)
        w.writeheader()
        for r in records:
            findings = r.get("findings") or []
            cats = ", ".join(sorted({str(f["category"]) for f in findings if f.get("category")}))
            has_supp = "" if r.get("has_supplement") is None else ("yes" if r["has_supplement"] else "no")
            w.writerow({
                "slug": r["slug"],
                "title": r["title"],
                "authors": r.get("authors") or "",
                "author_count": "" if r.get("author_count") is None else r["author_count"],
                "journal": r.get("journal") or "",
                "journal_abbrev": r.get("journal_abbrev") or "",
                "issn": r.get("issn") or "",
                "publisher": r.get("publisher") or "",
                "published_year": r.get("published_year") or "",
                "published_date": r.get("published_date") or "",
                "received_date": r.get("received_date") or "",
                "accepted_date": r.get("accepted_date") or "",
                "review_days": "" if r.get("review_days") is None else r["review_days"],
                "open_access_status": r.get("open_access_status") or "",
                "license": r.get("license") or "",
                "article_type": r.get("article_type") or "",
                "has_supplement": has_supp,
                "field": r.get("field") or "",
                "subjects_keywords": r.get("subjects_keywords") or "",
                "countries": r.get("countries") or "",
                "institutions": r.get("institutions") or "",
                "corresponding_email_domains": r.get("corresponding_email_domains") or "",
                "funders": r.get("funders") or "",
                "funder_count": "" if r.get("funder_count") is None else r["funder_count"],
                "pmcid": r.get("pmcid") or "",
                "pmid": r.get("pmid") or "",
                "doi": r.get("doi") or "",
                "doi_url": r.get("doi_url") or "",
                "priority": r.get("priority") or "",
                "manuscript_status": r.get("manuscript_status") or "",
                "curated_at": r.get("curated_at") or "",
                "pubpeer_status": r.get("pubpeer_status") or "",
                "pubpeer_comments": "" if r.get("pubpeer_comments") is None else r["pubpeer_comments"],
                "pubpeer_url": r.get("pubpeer_url") or "",
                "citation_count": "" if r.get("citation_count") is None else r["citation_count"],
                "journal_impact_2yr": "" if r.get("journal_impact_2yr") is None else r["journal_impact_2yr"],
                "journal_h_index": "" if r.get("journal_h_index") is None else r["journal_h_index"],
                "metrics_source": r.get("metrics_source") or "",
                "cohort": r.get("cohort") or "baseline",
                "seed_doi": r.get("seed_doi") or "",
                "seed_author": r.get("seed_author") or "",
                "references_checked": "yes" if r.get("references_checked") else "no",
                "references_total": "" if r.get("references_total") is None else r["references_total"],
                "references_found": "" if r.get("references_found") is None else r["references_found"],
                "references_retracted": "" if r.get("references_retracted") is None else r["references_retracted"],
                "references_eoc": "" if r.get("references_eoc") is None else r["references_eoc"],
                "references_mismatch": "" if r.get("references_mismatch") is None else r["references_mismatch"],
                "references_not_found": "" if r.get("references_not_found") is None else r["references_not_found"],
                "confirmed_findings": sum(1 for f in findings if f.get("status") == "confirmed"),
                "total_findings": len(findings),
                "error_types": ", ".join(r.get("error_types") or []),
                "confirmed_error_types": ", ".join(r.get("confirmed_error_types") or []),
                "categories": cats,
                "primary_transformation": r.get("transformation") or "",
                "comparison_plate": r.get("comparison_plate") or "",
                "comparison_plates": "; ".join(r.get("comparison_plates") or []),
                "file_relpath": r.get("file_relpath") or "",
                "file_sha256": r.get("file_sha256") or "",
                "evidence_md": r.get("evidence_md") or "",
                "evidence_zip": r.get("evidence_zip") or "",
            })

    finding_cols = [
        "paper_slug", "paper_title", "authors", "author_count", "journal", "publisher", "issn",
        "published_year", "published_date", "review_days", "open_access_status", "license",
        "field", "countries", "institutions", "pmcid", "doi", "manuscript_status",
        "citation_count", "journal_impact_2yr",
        "pubpeer_status", "pubpeer_comments", "status", "verdict",
        "error_type", "error_subtype", "category", "strength",
        "operator", "location_text", "finding_title", "specifics", "evidence", "reviewer_note",
        "comparison_plate", "file_relpath",
    ]
    with (dest / "issues_findings.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=finding_cols)
        w.writeheader()
        for r in records:
            for f in r.get("findings") or []:
                w.writerow({
                    "paper_slug": r["slug"],
                    "paper_title": r["title"],
                    "authors": r.get("authors") or "",
                    "author_count": "" if r.get("author_count") is None else r["author_count"],
                    "journal": r.get("journal") or "",
                    "publisher": r.get("publisher") or "",
                    "issn": r.get("issn") or "",
                    "published_year": r.get("published_year") or "",
                    "published_date": r.get("published_date") or "",
                    "review_days": "" if r.get("review_days") is None else r["review_days"],
                    "open_access_status": r.get("open_access_status") or "",
                    "license": r.get("license") or "",
                    "field": r.get("field") or "",
                    "countries": r.get("countries") or "",
                    "institutions": r.get("institutions") or "",
                    "pmcid": r.get("pmcid") or "",
                    "doi": r.get("doi") or "",
                    "manuscript_status": r.get("manuscript_status") or "",
                    "citation_count": "" if r.get("citation_count") is None else r["citation_count"],
                    "journal_impact_2yr": "" if r.get("journal_impact_2yr") is None else r["journal_impact_2yr"],
                    "pubpeer_status": r.get("pubpeer_status") or "",
                    "pubpeer_comments": "" if r.get("pubpeer_comments") is None else r["pubpeer_comments"],
                    "status": f.get("status") or "automated",
                    "verdict": f.get("verdict") or "",
                    "error_type": f.get("error_type") or "",
                    "error_subtype": f.get("error_subtype") or "",
                    "category": f.get("category") or "",
                    "strength": f.get("strength") or "",
                    "operator": f.get("operator") or "",
                    "location_text": f.get("location_text") or "",
                    "finding_title": f.get("title") or "",
                    "specifics": " | ".join(f.get("specifics") or []),
                    "evidence": f.get("evidence") or "",
                    "reviewer_note": f.get("note") or "",
                    "comparison_plate": f.get("comparison_plate") or "",
                    "file_relpath": r.get("file_relpath") or "",
                })


def format_catalog_markdown(catalog: dict[str, Any]) -> str:
    """Render a human-readable Markdown catalog for the curated issues database."""
    counts = catalog["counts"]
    by_cat = catalog.get("counts_by_category") or {}
    by_field = catalog.get("counts_by_field") or {}
    by_err = catalog.get("counts_by_error_type") or {}
    warn_note = f" ({catalog['pubpeer_warning']})" if catalog.get("pubpeer_warning") else ""
    pp_line = (
        f"- **Cross-PubPeer validation:** checked (`{counts['unreported_on_pubpeer']}` unreported on PubPeer, "
        f"`{counts['already_on_pubpeer']}` already discussed on PubPeer, `{counts['no_doi']}` without DOI)"
        if catalog.get("pubpeer_validated")
        else f"- **Cross-PubPeer validation:** not run{warn_note}"
    )
    lines = [
        f"# Documented Research-Integrity Issues Database (`integrity v{catalog['tool_version']}`)",
        "",
        f"- **Generated:** `{catalog['generated_at']}`",
        "- **Interactive Offline Report:** [`REPORT.html`](REPORT.html) *(open in any browser for zero-click filtering, inline plates, and full metadata)*",
        "- **SQLite Database:** [`issues.sqlite`](issues.sqlite) *(includes `curated_papers`, `curated_findings`, append-only `longitudinal_snapshots`, and `integrity review --db` support)*",
        "- **Spreadsheet CSVs:** [`issues_papers.csv`](issues_papers.csv) · [`issues_findings.csv`](issues_findings.csv)",
        "- **Machine-readable index:** [`issues_index.json`](issues_index.json)",
        f"- **Totals:** `{counts['total_papers']}` papers · `{counts.get('confirmed_findings', 0)}` confirmed findings · `{counts.get('total_findings', 0)}` total findings across `{len(by_cat)}` categories · `{counts.get('references_checked_papers', 0)}` papers with online reference verification",
        pp_line,
        "",
    ]
    if by_err:
        lines.extend([
            "## Longitudinal Breakdown by Error Type & Field",
            "",
            "**By Error Type:** " + " · ".join(f"`{k}` ({v})" for k, v in by_err.items()),
            "",
            "**By Field:** " + " · ".join(f"{k} ({v})" for k, v in by_field.items()),
            "",
        ])
    if by_cat:
        lines.extend([
            "## Findings by Category",
            "",
            "| Category | Findings |",
            "|---|---|",
        ])
        for cat, cnt in by_cat.items():
            lines.append(f"| `{cat}` | {cnt} |")
        lines.append("")

    lines.extend([
        "## Summary Table",
        "",
        "| # | Paper | Journal / Year | Citations / 2-yr IF | Field | OA / License | Error Types & Operator | Review Days | PubPeer Status | Bundles |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ])
    for i, r in enumerate(catalog["issues"], 1):
        j_parts = [p for p in (r.get("journal"), r.get("published_year")) if p]
        journal_cell = " ".join(j_parts) if j_parts else "—"
        c_parts: list[str] = []
        if r.get("citation_count") is not None:
            c_parts.append(f"{r['citation_count']} cites")
        if r.get("journal_impact_2yr") is not None:
            c_parts.append(f"IF {r['journal_impact_2yr']:.2f}")
        metrics_cell = " · ".join(c_parts) if c_parts else "—"
        field_cell = r.get("field") or "—"
        oa_parts = [p for p in (r.get("open_access_status"), r.get("license")) if p]
        oa_cell = " / ".join(oa_parts) if oa_parts else "—"
        rd_cell = f"{r['review_days']} d" if r.get("review_days") is not None else "—"
        if r["pubpeer_status"] == "already_on_pubpeer" and r.get("pubpeer_url"):
            pp_cell = f"[{r['pubpeer_comments']} comments]({r['pubpeer_url']})"
        elif r["pubpeer_status"] == "unreported":
            pp_cell = "0 (unreported)"
        else:
            pp_cell = r["pubpeer_status"]
        etypes = ", ".join(r.get("error_types") or []) or "—"
        op = r.get("transformation") or (r["findings"][0].get("operator") if r.get("findings") else None)
        tf_cell = f"**{op}** (`{etypes}`)" if op else f"`{etypes}`"
        lines.append(
            f"| {i} | **{r['slug']}** | {journal_cell} | {metrics_cell} | {field_cell} | {oa_cell} | {tf_cell} | {rd_cell} | {pp_cell} | "
            f"[MD]({r['evidence_md']}) · [ZIP]({r['evidence_zip']}) |"
        )

    lines.extend(["", "## Detailed Case Records", ""])
    for i, r in enumerate(catalog["issues"], 1):
        lines.append(f"### {i}. {r['slug']} — {r['title']}")
        lines.append("")
        if r.get("authors"):
            cnt_s = f" ({r['author_count']} total)" if r.get("author_count") else ""
            lines.append(f"- **Authors:** {r['authors']}{cnt_s}")
        if r.get("institutions"):
            lines.append(f"- **Institutions:** {r['institutions']}")
        j_parts = [p for p in (r.get("journal"), r.get("publisher"), r.get("published_date") or r.get("published_year")) if p]
        if j_parts:
            lines.append(f"- **Published:** {' · '.join(j_parts)}" + (f" (ISSN `{r['issn']}`)" if r.get("issn") else ""))
        long_parts: list[str] = []
        if r.get("field"):
            long_parts.append(f"Field: **{r['field']}**")
        if r.get("open_access_status"):
            lic_s = f" ({r['license']})" if r.get("license") else ""
            long_parts.append(f"OA: `{r['open_access_status']}`{lic_s}")
        if r.get("review_days") is not None:
            long_parts.append(f"Peer-review turnaround: `{r['review_days']} days` ({r.get('received_date')} → {r.get('accepted_date')})")
        if r.get("countries"):
            long_parts.append(f"Countries: {r['countries']}")
        if r.get("funder_count"):
            long_parts.append(f"Funders: {r['funder_count']}")
        if r.get("citation_count") is not None:
            long_parts.append(f"Citations: `{r['citation_count']}`")
        if r.get("journal_impact_2yr") is not None:
            h_s = f" (h-index {r['journal_h_index']})" if r.get("journal_h_index") is not None else ""
            long_parts.append(f"Journal 2-yr impact (OpenAlex): `{r['journal_impact_2yr']:.2f}`{h_s}")
        if long_parts:
            lines.append(f"- **Longitudinal Metadata:** {' · '.join(long_parts)}")
        id_parts: list[str] = []
        if r.get("doi"):
            id_parts.append(f"DOI [`{r['doi']}`]({r['doi_url']})")
        if r.get("pmcid"):
            id_parts.append(f"PMC [`{r['pmcid']}`]({r['pmc_url']})" if r.get("pmc_url") else f"`{r['pmcid']}`")
        if r.get("pmid"):
            id_parts.append(f"PMID `{r['pmid']}`")
        if r.get("pubpeer_search_url"):
            id_parts.append(f"[PubPeer search]({r['pubpeer_search_url']})")
        if id_parts:
            lines.append(f"- **Identifiers:** {' · '.join(id_parts)}")
        if r.get("transformation"):
            lines.append(f"- **Primary Image Operator:** **{r['transformation']}**")
        lines.append(f"- **PubPeer cross-validation:** `{r['pubpeer_status']}`"
                     + (f" ({r['pubpeer_comments']} comments)" if r["pubpeer_comments"] is not None else ""))
        if r.get("references_checked"):
            lines.append(
                f"- **Online reference verification:** `{r.get('references_found', 0)}/{r.get('references_total', 0)}` found · "
                f"`{r.get('references_retracted', 0)}` retracted · `{r.get('references_eoc', 0)}` EoC · "
                f"`{r.get('references_mismatch', 0)}` ID mismatch · `{r.get('references_not_found', 0)}` not found"
            )
        if r["file_relpath"]:
            lines.append(f"- **Archived file:** [`{r['file_relpath']}`]({r['file_relpath']}) (`sha256: {r['file_sha256']}`)")
        lines.append(f"- **Evidence exports:** [Markdown report]({r['evidence_md']}) · [ZIP bundle]({r['evidence_zip']})")
        lines.append("")
        for f in r["findings"]:
            st_tag = f"[{f.get('status', 'automated')}]"
            op_part = f" — *{f['operator']}*" if f.get("operator") else ""
            loc_part = f" (`{f['location_text']}`)" if f.get("location_text") else ""
            err_tag = f"{f.get('error_type', '')}/{f.get('error_subtype', '')}" if f.get("error_type") else str(f.get("category") or "")
            lines.append(f"- **[{f['strength']}] {st_tag} `{f['category']}` (`{err_tag}`){loc_part}:** {f['title']}{op_part}")
            for sp in (f.get("specifics") or [])[:6]:
                lines.append(f"  - {sp}")
            if f.get("note"):
                lines.append(f"  - *Reviewer note:* {f['note']}")
        plates_list = r.get("comparison_plates") or ([r["comparison_plate"]] if r.get("comparison_plate") else [])
        if plates_list:
            for pi, pl in enumerate(plates_list, 1):
                suffix = f" (pair {pi})" if len(plates_list) > 1 else ""
                lines.extend(["", f"![{r['slug']} annotated side-by-side comparison{suffix}]({pl})"])
        else:
            if r.get("context_crop"):
                lines.extend(["", f"![{r['slug']} context]({r['context_crop']})"])
            if r.get("zoom_crop"):
                lines.extend(["", f"![{r['slug']} zoomed side-by-side]({r['zoom_crop']})"])
        lines.append("")
    return "\n".join(lines)


def format_curate_summary(catalog: dict[str, Any]) -> str:
    c = catalog["counts"]
    out_dir = Path(catalog["issues_db"]).parent
    lines = [
        f"Curated {c['total_papers']} paper(s) ({c.get('confirmed_findings', 0)} confirmed / {c.get('total_findings', 0)} total findings) into {out_dir}",
        f"  HTML report: {out_dir / 'REPORT.html'}",
        f"  issues DB:   {catalog['issues_db']}  (tables: papers, verdicts, curated_papers, curated_findings, longitudinal_snapshots)",
        f"  CSVs:        {out_dir / 'issues_papers.csv'}, {out_dir / 'issues_findings.csv'}",
        f"  catalog:     {out_dir / 'CATALOG.md'}",
        f"  index JSON:  {out_dir / 'issues_index.json'}",
    ]
    if catalog.get("pubpeer_validated"):
        lines.append(
            f"  PubPeer:     {c['unreported_on_pubpeer']} unreported, "
            f"{c['already_on_pubpeer']} already on PubPeer, {c['no_doi']} without DOI"
        )
    elif catalog.get("pubpeer_warning"):
        lines.append(f"  PubPeer:     {catalog['pubpeer_warning']}")
    if catalog.get("metrics_enriched"):
        lines.append(
            f"  Metrics:     {c.get('papers_with_citations', 0)}/{c['total_papers']} with citation count, "
            f"{c.get('papers_with_journal_impact', 0)}/{c['total_papers']} with OpenAlex 2-yr journal impact"
        )
    elif catalog.get("metrics_warning"):
        lines.append(f"  Metrics:     {catalog['metrics_warning']}")
    return "\n".join(lines) + "\n"


def _format_triage_html(pack: dict[str, Any]) -> str:
    """Compact offline visual triage contact sheet (`TRIAGE.html`)."""
    items = pack.get("items") or []
    cards: list[str] = []
    for idx, item in enumerate(items, 1):
        title = _html.escape(str(item.get("title") or item.get("slug") or ""))
        prio = _html.escape(str(item.get("priority") or "none"))
        doi = _html.escape(str(item.get("doi") or ""))
        op = _html.escape(str(item.get("operator") or ""))
        ra = str(item.get("reuse_assessment") or "")
        ra_reason = _html.escape(str(item.get("reuse_reason") or ""))
        ra_cls = "allowed" if ra == "allowed_reuse" else "review"
        ra_lbl = "Likely allowed reuse" if ra == "allowed_reuse" else "Verify allowed reuse"
        cites = item.get("citation_count")
        jif = item.get("journal_impact_2yr")
        meta_bits = [f"ID #{item['paper_id']}", f"Priority: {prio}"]
        if doi:
            meta_bits.append(f"DOI: {doi}")
        if cites is not None:
            meta_bits.append(f"Citations: {cites}")
        if jif is not None:
            meta_bits.append(f"2-yr IF: {float(jif):.2f}")
        if item.get("opinion_priority"):
            meta_bits.append(f"2nd opinion: {_html.escape(str(item['opinion_priority']))}")
        plate = item.get("plate")
        plate_html = (
            f'<img src="{_html.escape(plate)}" alt="{title}" loading="lazy" onclick="openLb(this.src)">'
            if plate
            else '<div class="no-plate">No image pair plate (non-image or non-PDF finding)</div>'
        )
        if item.get("plates"):
            plate_html = "".join(
                f'<img src="{_html.escape(p["file"])}" alt="{title}" loading="lazy" onclick="openLb(this.src)">'
                + "".join(f'<div class="meta">{side}: {_html.escape(text)}</div>' for side, text in zip("AB", p["legends"]) if text)
                for p in item["plates"] if p["file"]) or plate_html
        elif "plates" in item:
            plate_html = '<div class="no-plate">Shown with the other page of the pair</div>'
        cats = ", ".join(_html.escape(c) for c in (item.get("categories") or []))
        reuse_bar = f'<div class="ra {ra_cls}"><strong>{ra_lbl}:</strong> {ra_reason}</div>' if ra else ""
        cards.append(
            f'<article class="card">'
            f'<header><h2>#{idx} &middot; {title}</h2>'
            f'<div class="meta">{" &middot; ".join(meta_bits)}</div>'
            f'<div class="meta">Categories: <code>{cats}</code>'
            + (f' &middot; Operator: <strong>{op}</strong>' if op else '')
            + f'</div>{reuse_bar}</header>'
            f'<div class="plate">{plate_html}</div>'
            f'</article>'
        )
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<title>Visual Triage Contact Sheet</title>"
        "<style>"
        "body{margin:0;font-family:system-ui,sans-serif;background:#f5f6f8;color:#1b2130;padding:18px 24px}"
        "h1{margin:0 0 6px;font-size:20px}.sub{color:#5d6677;font-size:13px;margin-bottom:16px}"
        ".card{background:#fff;border:1px solid #d8dee4;border-radius:10px;margin-bottom:18px;overflow:hidden}"
        ".card header{padding:12px 16px;border-bottom:1px solid #eaeef2;background:#fbfcfd}"
        ".card h2{margin:0 0 4px;font-size:15px}.meta{font-size:12.5px;color:#59636e;margin-top:2px}"
        ".ra{margin-top:6px;padding:5px 9px;border-radius:6px;font-size:12.5px}"
        ".ra.allowed{background:#e6f4ec;color:#116329}.ra.review{background:#fff3e0;color:#9a6700}"
        ".plate{padding:10px;text-align:center;background:#f8fafc}"
        ".plate img{max-width:100%;height:auto;cursor:zoom-in;border-radius:4px}"
        ".no-plate{padding:18px;color:#6b7280;font-size:13px}"
        "#lb{display:none;position:fixed;inset:0;background:rgba(12,16,24,.92);align-items:center;justify-content:center;cursor:zoom-out;z-index:50}"
        "#lb.open{display:flex}#lb img{max-width:96vw;max-height:92vh}"
        "</style></head><body>"
        f"<h1>Visual Triage Pack ({len(items)} papers)</h1>"
        f"<div class='sub'>Generated {_html.escape(str(pack.get('generated_at') or ''))} from "
        f"<code>{_html.escape(str(pack.get('source_db') or ''))}</code> &middot; "
        f"min_priority=<code>{_html.escape(str(pack.get('min_priority') or ''))}</code></div>"
        + "\n".join(cards)
        + "<div id='lb' onclick='this.classList.remove(\"open\")'><img id='lbimg'></div>"
        "<script>function openLb(s){document.getElementById('lbimg').src=s;document.getElementById('lb').classList.add('open');}</script>"
        "</body></html>"
    )


def build_triage_pack(
    source_db: str | Path,
    out_dir: str | Path,
    *,
    min_priority: str = "medium",
    include_reviewed: bool = False,
    limit: int | None = None,
    workers: int = 1,
) -> dict[str, Any]:
    """Batch-render a visual triage contact sheet (`TRIAGE.html`, `triage_index.json`,
    and `plates/*.png`) in parallel for unreviewed flagged papers in a review SQLite Store."""
    src_path = Path(source_db)
    dest = Path(out_dir)
    plates_dir = dest / "plates"
    plates_dir.mkdir(parents=True, exist_ok=True)
    min_rank = PRIORITY_RANK.get(min_priority, 0)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    selected: list[dict[str, Any]] = []
    with Store(src_path) as store:
        rows = store.papers()
        paths = {int(r["id"]): str(r["path"]) for r in rows}
        for row in rows:
            if not include_reviewed and row["status"] == "reviewed":
                continue
            if PRIORITY_RANK.get(str(row.get("priority") or "none"), 0) < min_rank:
                continue
            full = store.paper(row["id"])
            if full is None:
                continue
            if not (full["report"].get("findings") or []):
                continue
            selected.append(full)
            if limit is not None and len(selected) >= limit:
                break

    plate_tasks: list[tuple[str, dict[str, Any], str, str, str | None, str | None]] = []
    picture_tasks: list[tuple[str, str | None, dict[str, Any], str, str]] = []
    cross_tasks: dict[str, list[tuple[str, str, dict[str, Any], str, str]]] = {}
    shown: set[Any] = set()
    meta_by_slug: dict[str, dict[str, Any]] = {}
    used_slugs: set[str] = set()
    ordered_slugs: list[str] = []

    for paper in selected:
        base_slug = _paper_slug(paper)
        slug = base_slug
        n = 2
        while slug in used_slugs:
            slug = f"{base_slug}_{n}"
            n += 1
        used_slugs.add(slug)
        ordered_slugs.append(slug)

        rep = paper["report"]
        findings = rep.get("findings") or []
        doi = _paper_doi(rep)
        cats = sorted({str(f.get("category") or "") for f in findings if f.get("category")})
        dup = next(
            (f for f in findings if f.get("category") == "image_duplication" and (f.get("details") or {}).get("pairs")),
            None,
        )
        top_pair = (dup.get("details") or {}).get("pairs", [None])[0] if dup else None
        operator = _transform_label(top_pair) if top_pair else (_finding_operator(findings[0]) if findings else None)
        pdf_path = Path(paper["path"])
        if top_pair and pdf_path.is_file() and pdf_path.suffix.lower() == ".pdf":
            plate_tasks.append((str(pdf_path), top_pair, str(plates_dir), slug, doi, None))

        op_block = rep.get("second_opinion") if isinstance(rep.get("second_opinion"), dict) else None
        meta_by_slug[slug] = {
            "paper_id": paper["id"],
            "slug": slug,
            "title": (rep.get("paper") or {}).get("title") or pdf_path.name,
            "path": paper["path"],
            "doi": doi,
            "priority": rep.get("priority", "none"),
            "opinion_priority": op_block.get("priority") if op_block and op_block.get("status") == "ok" else None,
            "citation_count": paper.get("citation_count"),
            "journal_impact_2yr": paper.get("journal_impact_2yr"),
            "categories": cats,
            "operator": operator,
            "reuse_assessment": top_pair.get("reuse_assessment") if top_pair else None,
            "reuse_reason": (top_pair.get("reuse_reason") or top_pair.get("caption_note")) if top_pair else None,
            "plate": None,
        }
        if cross := _cross_paper_tasks(paper["path"], findings, paths, plates_dir, slug):
            cross_tasks[slug] = cross
        if (rep.get("file") or {}).get("format") in PICTURE_FORMATS:
            tasks = _picture_plate_tasks(paper["path"], findings, paths, plates_dir, slug, shown)
            picture_tasks += tasks
            meta_by_slug[slug]["plates"] = [
                {"slug": t[4], "file": None, "changes": t[2].get("changes") or [], "similarity": t[2].get("similarity"),
                 "legends": [_picture_legend(t[0], t[2].get("first") or {})]
                 + ([_picture_legend(t[1], t[2].get("second") or {})] if t[1] else [])} for t in tasks]

    if workers > 1 and len(plate_tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(plate_tasks))) as pool:
            rendered = list(pool.map(_render_plate_worker, plate_tasks))
    else:
        rendered = [_render_plate_worker(t) for t in plate_tasks]

    for pslug, pname in rendered:
        if pname and pslug in meta_by_slug:
            meta_by_slug[pslug]["plate"] = f"plates/{pname}"

    if workers > 1 and len(picture_tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(picture_tasks))) as pool:
            drawn = dict(pool.map(_picture_plate_worker, picture_tasks))
    else:
        drawn = dict(_picture_plate_worker(t) for t in picture_tasks)
    for meta in meta_by_slug.values():
        for plate in meta.get("plates") or []:
            if drawn.get(plate["slug"]):
                plate["file"] = f"plates/{drawn[plate['slug']]}"
                meta["plate"] = meta["plate"] or plate["file"]

    for slug, cross in cross_tasks.items():
        meta = meta_by_slug[slug]
        done = [(task, _cross_paper_plate_worker(task)[1]) for task in cross]
        plates = [{"slug": t[4], "file": f"plates/{name}", **_cross_paper_pair(t)} for t, name in done if name]
        if plates:
            own = [{"slug": slug, "file": meta["plate"], "legends": []}] if meta["plate"] else []
            meta["plates"] = own + plates
            meta["plate"] = meta["plate"] or plates[0]["file"]

    items = [meta_by_slug[s] for s in ordered_slugs]
    pack: dict[str, Any] = {
        "generated_at": generated_at,
        "tool_version": __version__,
        "source_db": str(src_path),
        "out_dir": str(dest),
        "min_priority": min_priority,
        "total_papers": len(items),
        "plates_rendered": sum(sum(1 for p in it["plates"] if p["file"]) if "plates" in it else bool(it["plate"]) for it in items),
        "items": items,
    }
    (dest / "triage_index.json").write_text(json.dumps(pack, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (dest / "TRIAGE.html").write_text(_format_triage_html(pack), encoding="utf-8")
    return pack
