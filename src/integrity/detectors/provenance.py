# SPDX-License-Identifier: AGPL-3.0-or-later
"""Document provenance anomalies (offline): disposable author emails and PDF timestamp paradoxes."""
from __future__ import annotations

import datetime
import re

from ..model import Document, Finding, Location, Strength
from ..ruleset import Rules
from ..textutil import normalize, snippet

NAME = "provenance"

_EMAIL = re.compile(r"\b([A-Za-z0-9._%+\-]+)@([A-Za-z0-9.\-]+\.[A-Za-z]{2,})\b")
_DISPOSABLE_DOMAINS = frozenset({
    "mailinator.com", "guerrillamail.com", "guerrillamail.org", "tempmail.com",
    "temp-mail.org", "10minutemail.com", "yopmail.com", "sharklasers.com",
    "trashmail.com", "throwawaymail.com", "dispostable.com", "getnada.com",
    "maildrop.cc", "fakeinbox.com",
})
_PDF_DATE = re.compile(r"^(?:D:)?(\d{4})(\d{2})(\d{2})(?:(\d{2})(\d{2})(\d{2}))?")


def _parse_pdf_date(raw: str | None) -> datetime.datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    m = _PDF_DATE.match(raw.strip())
    if not m:
        return None
    try:
        year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
        hour = int(m.group(4) or 0)
        minute = int(m.group(5) or 0)
        sec = int(m.group(6) or 0)
        if not (1980 <= year <= 2100):
            return None
        return datetime.datetime(year, month, day, min(hour, 23), min(minute, 59), min(sec, 59),
                                 tzinfo=datetime.timezone.utc)
    except ValueError:
        return None


def detect(doc: Document, rules: Rules) -> list[Finding]:
    findings: list[Finding] = []

    # 1. Disposable / temporary email addresses in front matter or body
    disposable_hits: list[tuple[str, Location, str]] = []
    seen_emails: set[str] = set()
    for block in doc.blocks:
        if block.section == "references":
            continue
        text = normalize(block.text)
        for m in _EMAIL.finditer(text):
            domain = m.group(2).lower()
            email_addr = f"{m.group(1)}@{domain}"
            if domain in _DISPOSABLE_DOMAINS and email_addr.lower() not in seen_emails:
                seen_emails.add(email_addr.lower())
                disposable_hits.append((
                    email_addr,
                    Location(page=block.page, bbox=block.bbox, source=block.source),
                    snippet(text, m.start(), m.end()),
                ))
    if disposable_hits:
        addr, loc, _ev = disposable_hits[0]
        findings.append(Finding(
            detector=NAME,
            category="provenance_anomaly",
            strength=Strength.MODERATE,
            title=f"Disposable email address listed in manuscript ({addr})",
            evidence="; ".join(h[2] for h in disposable_hits[:3]),
            location=loc,
            explanation="A known disposable/temporary email domain appears in the manuscript. Legitimate "
                        "corresponding authors rarely use throwaway inbox domains.",
            details={"check": "disposable_email", "emails": [h[0] for h in disposable_hits[:10]]},
        ))

    # 2. PDF timestamp paradoxes (creationDate > modDate by > 2 days, or far in the future)
    meta = doc.metadata or {}
    created = _parse_pdf_date(meta.get("creationDate"))
    modified = _parse_pdf_date(meta.get("modDate"))
    now = datetime.datetime.now(datetime.timezone.utc)
    if created is not None and created > now + datetime.timedelta(days=7):
        findings.append(Finding(
            detector=NAME,
            category="provenance_anomaly",
            strength=Strength.WEAK,
            title=f"PDF creation date is in the future ({created.date().isoformat()})",
            evidence=f"creationDate={meta.get('creationDate')}",
            location=Location(section="metadata"),
            explanation="The PDF file's internal creation timestamp is set more than a week in the future; "
                        "this can come from a misconfigured system clock or manual metadata editing.",
            details={"check": "future_creation_date", "creation_date": created.isoformat()},
        ))
    elif created is not None and modified is not None and (created - modified) > datetime.timedelta(days=2):
        findings.append(Finding(
            detector=NAME,
            category="provenance_anomaly",
            strength=Strength.WEAK,
            title=f"PDF creation date ({created.date().isoformat()}) is later than modification date ({modified.date().isoformat()})",
            evidence=f"creationDate={meta.get('creationDate')}, modDate={meta.get('modDate')}",
            location=Location(section="metadata"),
            explanation="The PDF's internal creation timestamp is days after its modification timestamp, which "
                        "can indicate edited metadata or non-standard PDF assembly.",
            details={"check": "timestamp_paradox", "creation_date": created.isoformat(), "mod_date": modified.isoformat()},
        ))

    return findings
