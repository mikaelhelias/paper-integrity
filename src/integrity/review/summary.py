# SPDX-License-Identifier: AGPL-3.0-or-later
"""Neutral, evidence-only summary of a paper's confirmed findings, for a person to send or post."""
from __future__ import annotations

import textwrap
from typing import Any


def _where(loc: dict[str, Any]) -> str:
    parts = []
    if loc.get("figure"):
        parts.append(loc["figure"])
    if "page" in loc:
        parts.append(f"page {loc['page']}")
    if loc.get("source"):
        parts.append(loc["source"])
    if loc.get("section") and loc["section"] != "body" and not (loc.get("figure") and loc["section"] == "figure"):
        parts.append(f"({loc['section']})")
    return ", ".join(parts) or "document"


def summary_text(paper: dict[str, Any], include: tuple[str, ...] = ("confirmed",)) -> str:
    report = paper["report"]
    f = report["file"]
    lines = [
        f"Paper: {report['paper'].get('title') or f['path']}",
        f"File: {f['path'].replace(chr(92), '/').rsplit('/', 1)[-1]}" + (f" (SHA-256 {f['sha256']})" if f.get("sha256") else ""),
        "",
        "The observations below were found by automated screening and checked by a reviewer.",
        "Each may have an innocent explanation; they are offered for the authors' or editors' attention.",
        "",
    ]
    chosen = [x for x in report["findings"] if (x.get("verdict") or {}).get("verdict") in include]
    if not chosen:
        lines.append("No findings were confirmed.")
    for i, x in enumerate(chosen, start=1):
        lines.append(f"{i}. {x['title']} - {_where(x['location'])}")
        if x.get("evidence"):
            lines.append(textwrap.fill(f"Evidence: {x['evidence']}", 96, initial_indent="   ", subsequent_indent="   "))
        if x.get("explanation"):
            lines.append(textwrap.fill(x["explanation"], 96, initial_indent="   ", subsequent_indent="   "))
        note = (x.get("verdict") or {}).get("note")
        if note:
            lines.append(textwrap.fill(f"Reviewer's note: {note}", 96, initial_indent="   ", subsequent_indent="   "))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
