# SPDX-License-Identifier: AGPL-3.0-or-later
"""Detectors: each takes a Document and the rules and returns Findings."""
from __future__ import annotations

from ..model import Document, Finding
from ..ruleset import Rules
from . import (
    aitext,
    celllines,
    disclosure,
    duplication,
    hidden,
    imagemeta,
    leftover,
    provenance,
    reagents,
    retouch,
    statistics,
    tortured,
)

DETECTORS = {
    tortured.NAME: tortured.detect,
    leftover.NAME: leftover.detect,
    aitext.NAME: aitext.detect,
    hidden.NAME: hidden.detect,
    disclosure.NAME: disclosure.detect,
    imagemeta.NAME: imagemeta.detect,
    duplication.NAME: duplication.detect,
    retouch.NAME: retouch.detect,
    celllines.NAME: celllines.detect,
    statistics.NAME: statistics.detect,
    reagents.NAME: reagents.detect,
    provenance.NAME: provenance.detect,
}


def run_all(doc: Document, rules: Rules, only: list[str] | None = None) -> list[Finding]:
    findings: list[Finding] = []
    for name, detect in DETECTORS.items():
        if only and name not in only:
            continue
        try:
            findings.extend(detect(doc, rules))
        except Exception as exc:  # one failing detector must not hide the others' results
            doc.warnings.append(f"detector {name} failed: {exc!r}")
    return findings
