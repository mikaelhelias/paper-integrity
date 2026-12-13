# SPDX-License-Identifier: AGPL-3.0-or-later
"""Readable text rendering of a report."""
from __future__ import annotations

import textwrap
from typing import Any


def _loc(loc: dict[str, Any]) -> str:
    parts = []
    if loc.get("figure"):
        parts.append(loc["figure"])
    if "page" in loc:
        parts.append(f"page {loc['page']}")
    if loc.get("source"):
        parts.append(loc["source"])
    if loc.get("section") and loc["section"] != "body" and not (loc.get("figure") and loc["section"] == "figure"):
        parts.append(loc["section"])
    return ", ".join(parts) or "document"


def _wrap(text: str, indent: str) -> str:
    return textwrap.fill(text, width=100, initial_indent=indent, subsequent_indent=indent)


def _second_opinion(op: dict[str, Any] | None) -> list[str]:
    if not op:
        return []
    lines = ["", f"Second opinion ({op.get('model')}, advice for the reviewer; sent: {op.get('sent')}):"]
    if op.get("status") == "refused":
        lines.append("  The model declined to review this paper"
                     + (f" ({op['category']})." if op.get("category") else "."))
        return lines
    if op.get("status") != "ok":
        lines.append(f"  Not available: {op.get('error', 'unknown error')}")
        return lines
    lines.append(f"  Priority without the dismissed findings: {op['priority'].upper()}")
    if op.get("summary"):
        lines.append(_wrap(op["summary"], "  "))
    for v in op.get("verdicts", []):
        note = " (not applied: text aimed at AI reviewers)" if v.get("applied") is False else ""
        lines.append(f"  [{v['verdict']}{note}] {v['title']}")
        if v.get("reason"):
            lines.append(_wrap(v["reason"], "      "))
    for c in op.get("other_concerns", []):
        lines.append(f"  [other concern] {c['title']}  ({c.get('location', '')})")
        if c.get("evidence"):
            lines.append(_wrap(c["evidence"], "      "))
    for n in op.get("not_sent", []):
        lines.append(_wrap(f"Not sent: {n}", "  "))
    return lines


def to_text(report: dict[str, Any]) -> str:
    f = report["file"]
    head = f"{f['path']}  ({f['format'].upper()}" + (f", {f['pages']} pages)" if f.get("pages") else ")")
    lines = [head]
    if report["paper"].get("title"):
        lines.append(f"Title: {report['paper']['title']}")
    if report["paper"].get("about_language_models"):
        lines.append("Note: the paper is about language models; quoted chatbot text is weighted down.")
    lines.append(f"Review priority: {report['priority'].upper()}")
    if report["reasons"]:
        lines.append("Reasons:")
        lines.extend(f"  - {r}" for r in report["reasons"])

    if report["findings"]:
        lines.append("")
        lines.append("Findings:")
        for item in report["findings"]:
            lines.append(f"  [{item['strength']}] {item['title']}  ({_loc(item['location'])})")
            if item["evidence"]:
                lines.append(_wrap(f"Evidence: {item['evidence']}", "      "))
            if item["explanation"]:
                lines.append(_wrap(item["explanation"], "      "))
            for occ in item["details"].get("occurrences", [])[:10]:
                where = f"page {occ['page']}" if occ.get("page") else (occ.get("source") or "")
                lines.append(_wrap(f"- \"{occ['phrase']}\" for \"{occ['expected']}\" ({where}): {occ['context']}", "        "))
            for passage in item["details"].get("passages", [])[:10]:
                lines.append(_wrap(f"- {_loc(passage)} ({', '.join(passage['hidden_by'])}): {passage['text']}", "        "))
            for ref in item["details"].get("references", [])[:15]:
                extra = ref.get("note") or ref.get("identifier_problem") or ""
                record = ref.get("record", {}).get("title")
                text = f"- [{ref['index']}] {ref['text'][:220]}"
                if record and ref["status"] != "found":
                    text += f"  -> record: \"{record[:120]}\""
                if extra:
                    text += f"  ({extra})"
                lines.append(_wrap(text, "        "))

    lines.extend(_second_opinion(report.get("second_opinion")))

    refs = report.get("references")
    if refs and refs.get("total"):
        lines.append("")
        if refs.get("checked"):
            lines.append(
                f"References: {refs['total']} checked - {refs['found']} found, {refs['not_found']} not found, "
                f"{refs['mismatch']} misattributed, {refs['unverifiable']} unverifiable (books, software, web pages), "
                f"{refs['error']} lookup errors"
            )
        else:
            lines.append(f"References: {refs['total']} extracted (not looked up; use --references to check them online)")

    d = report.get("ai_disclosure")
    if d:
        lines.append("")
        lines.append(d["title"])
        if d["evidence"]:
            lines.append(_wrap(d["evidence"], "    "))

    if report["warnings"]:
        lines.append("")
        lines.append("Warnings:")
        lines.extend(f"  - {w}" for w in report["warnings"])
    tools = report.get("tools")
    if tools:
        lines.append("")
        lines.append("Tools: " + ", ".join(_tool_status(name, s) for name, s in tools.items()))
    return "\n".join(lines)


def _tool_status(name: str, s: dict[str, Any]) -> str:
    if s.get("status") == "ok":
        return f"{name} {s.get('findings', 0)}"
    return f"{name} ({s.get('status')}: {s.get('reason', '')})"
