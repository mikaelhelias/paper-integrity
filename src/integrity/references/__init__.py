# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reference screener: find cited works that do not exist or that a DOI misattributes.

    extract   reference entries and their identifiers from a Document (offline)
    index     local SQLite reference index built from the OpenAlex snapshot
    http      cached, rate-limited HTTP client for the lookup services
    sources   Crossref, OpenAlex, arXiv, doi.org and PubMed lookups
    screen    match each reference to a record, classify it, and build findings
"""
from .extract import Reference, extract_references
from .screen import ReferenceResult, reference_findings, screen_references

__all__ = ["Reference", "ReferenceResult", "extract_references", "screen_references", "reference_findings"]
