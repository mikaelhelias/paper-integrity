# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check one paper: parse, run detectors, triage, and build the report."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable

from . import __version__
from .links import identifiers
from .model import Document, Finding
from .parse import load_document
from .ruleset import Rules, load_rules
from .tools import IMAGE_TOOLS, SPAN_TOOLS, TOOL_OF_CATEGORY, VECTOR_TOOLS, Context, run_tools, select
from .triage import triage


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_document(doc: Document, rules: Rules, lookup_client=None,
                   progress: Callable[[int, int], None] | None = None, index=None,
                   tools: list[str] | None = None, skip: list[str] | None = None,
                   collection=None, sha256: str | None = None, group: str | None = None,
                   pubpeer: bool = False, approvals: bool = False, approval_client=None) -> dict[str, Any]:
    """Run the named tools (all default tools when none are named, less `skip`) on a parsed
    paper. With a local reference `index` and/or `lookup_client` (online lookups), the
    references tool checks each reference; with a `collection`, image panels and text/provenance
    are compared between papers; with `pubpeer=True`, DOIs are checked against PubPeer; with
    `approvals=True`, ethics approval and trial registration numbers are compared with the
    collection's, or without one looked up through `approval_client`."""
    ctx = Context(doc, rules, lookup_client, index, progress, collection, sha256, group, approval_client)
    chosen = select(tools, skip)
    if pubpeer and all(t.name != "pubpeer" for t in chosen) and "pubpeer" not in (skip or ()):
        from .tools import TOOLS

        chosen.append(TOOLS["pubpeer"])
    if approvals and all(t.name != "study-approvals" for t in chosen) and "study-approvals" not in (skip or ()):
        from .tools import TOOLS

        chosen.append(TOOLS["study-approvals"])
    if tools is None and collection is None:  # not asked for, and nothing to compare with
        chosen = [t for t in chosen if "collection" not in t.needs]
    findings, status = run_tools(ctx, chosen)
    if rules.skip_categories:
        findings = [f for f in findings if f.category not in rules.skip_categories]
    report = build_report(doc, findings, rules)
    report["tools"] = status
    report["references"] = ctx.sections.get("references")
    return report


def check_file(path: str | Path, rules: Rules | None = None, lookup_client=None,
               progress: Callable[[int, int], None] | None = None, index=None,
               collection=None, group: str | None = None,
               tools: list[str] | None = None, skip: list[str] | None = None,
               sha256: str | None = None, pubpeer: bool = False, approvals: bool = False,
               approval_client=None) -> dict[str, Any]:
    """Check one file with the named tools (all default tools when none are named). With a
    `collection` (the review store), the file's image panels are also compared with those of
    the papers already in it; `group` names the work the file belongs to, so that the PDF and
    the source of one paper are not compared with each other."""
    rules = rules or load_rules()
    path = Path(path)
    chosen = select(tools, skip)
    if tools is None and collection is None:
        chosen = [t for t in chosen if "collection" not in t.needs]
    need_images = any(t.name in IMAGE_TOOLS for t in chosen)
    need_spans = any(t.name in SPAN_TOOLS for t in chosen)
    need_vectors = any(t.name in VECTOR_TOOLS for t in chosen)
    doc = load_document(path, need_images=need_images, need_spans=need_spans, need_vectors=need_vectors)
    sha = sha256 if sha256 is not None else _sha256(path)
    report = check_document(doc, rules, lookup_client, progress, index, tools, skip, collection, sha, group,
                            pubpeer=pubpeer, approvals=approvals, approval_client=approval_client)
    report["file"]["sha256"] = sha
    return report


def tool_of(finding: dict[str, Any]) -> str | None:
    """The tool a stored finding came from (reports made before the tools existed name only the
    category)."""
    return finding.get("tool") or TOOL_OF_CATEGORY.get(finding.get("category", ""))


def merge_reports(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """The stored report of a paper updated with a run of some of the tools: each tool that ran
    successfully replaces its own findings and report sections; the other tools' results stay.
    Priority and reasons are worked out again from the result."""
    ran = {name for name, s in (new.get("tools") or {}).items() if s.get("status") == "ok"}
    if not ran:
        return old
    kept = [f for f in old.get("findings", []) if tool_of(f) not in ran]
    fresh = [f for f in new.get("findings", []) if tool_of(f) in ran]
    old_warnings = old.get("warnings") or []
    new_warnings = new.get("warnings") or []
    merged_warnings = list(dict.fromkeys([*old_warnings, *new_warnings]))
    merged = {**old, "tool": new.get("tool", old.get("tool")), "file": new.get("file", old.get("file")),
              "paper": new.get("paper", old.get("paper")), "warnings": merged_warnings,
              "tools": {**(old.get("tools") or {}), **{k: v for k, v in new["tools"].items() if k in ran}}}
    if "ai-disclosure" in ran:
        merged["ai_disclosure"] = new.get("ai_disclosure")
    if "references" in ran:
        merged["references"] = new.get("references")
    return regrade(merged, [Finding.from_dict(f) for f in kept + fresh])


def _ordered(findings: list[Finding]) -> list[Finding]:
    graded = [f for f in findings if f.category != "ai_disclosure"]
    graded.sort(key=lambda f: (-f.strength.rank, f.location.page or 0))
    return graded


def build_report(doc: Document, findings: list[Finding], rules: Rules) -> dict[str, Any]:
    result = triage(findings)
    disclosure = next((f for f in findings if f.category == "ai_disclosure"), None)
    return {
        "tool": {"name": "integrity", "version": __version__, "tortured_phrases": len(rules.tortured)},
        "file": {"path": doc.path, "format": doc.format, "pages": doc.page_count, "sha256": None},
        "paper": {"title": doc.title, "about_language_models": doc.llm_topic, **identifiers(doc)},
        "priority": result.priority,
        "reasons": result.reasons,
        "clusters": result.clusters,
        "ai_disclosure": disclosure.to_dict() if disclosure else None,
        "findings": [f.to_dict() for f in _ordered(findings)],
        "warnings": doc.warnings,
    }


def regrade(report: dict[str, Any], findings: list[Finding]) -> dict[str, Any]:
    """The report with a new list of findings, its priority and reasons worked out again."""
    disclosure = report.get("ai_disclosure")
    everything = findings + ([Finding.from_dict(disclosure)] if disclosure else [])
    result = triage(everything)
    return {**report, "priority": result.priority, "reasons": result.reasons,
            "clusters": result.clusters,
            "findings": [f.to_dict() for f in _ordered(findings)]}
