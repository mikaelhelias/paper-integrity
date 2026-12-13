# SPDX-License-Identifier: AGPL-3.0-or-later
"""Verdict-driven calibration and domain allowlist generation from a review Store.

Uses reviewer verdicts (`confirmed`, `benign`, `false_positive`) to compute per-tool,
per-category, and per-rule precision, surface noisy rules, and optionally generate a
JSON allowlist that teams can pass via `--allowlist FILE`.
"""
from __future__ import annotations

from typing import Any

from .check import tool_of
from .store import Store


def _new_bucket() -> dict[str, int]:
    return {"confirmed": 0, "benign": 0, "false_positive": 0, "total": 0}


def _bump(buckets: dict[str, dict[str, int]], key: str, verdict: str) -> None:
    b = buckets.setdefault(key, _new_bucket())
    if verdict in b:
        b[verdict] += 1
    b["total"] += 1


def _finalize(buckets: dict[str, dict[str, int]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for key, b in sorted(buckets.items(), key=lambda kv: (-kv[1]["total"], kv[0])):
        judged = b["confirmed"] + b["false_positive"]
        precision = round(b["confirmed"] / judged, 3) if judged else None
        actionable = round(b["confirmed"] / b["total"], 3) if b["total"] else None
        out[key] = {**b, "precision": precision, "actionable_rate": actionable}
    return out


def _rule_keys(finding: dict[str, Any]) -> list[tuple[str, str]]:
    """Extract specific (allowlist_kind, rule_id) keys attributable to a finding."""
    cat = finding.get("category", "")
    d = finding.get("details") or {}
    if cat in ("tortured_phrases", "tortured_phrases_in_references"):
        occs = d.get("occurrences") or []
        seen = sorted({str(o["listed"]) for o in occs if isinstance(o, dict) and o.get("listed")})
        return [("tortured_phrases", p) for p in seen]
    if cat in ("leftover_chatbot_text", "residual_prompt"):
        pat = d.get("pattern")
        return [("leftover_patterns", str(pat))] if pat else []
    if cat == "misidentified_cell_line":
        cl = d.get("cell_line")
        return [("cell_lines", str(cl))] if cl else []
    if cat in ("statistical_inconsistency", "numerical_inconsistency"):
        chk = d.get("check") or d.get("kind")
        return [("statistics_checks", str(chk))] if chk else []
    return []


def calibrate_store(store: Store, min_reviewed: int = 3, max_precision: float = 0.5) -> dict[str, Any]:
    """Compute precision metrics across all reviewed findings in `store`."""
    reviewed = store.reviewed_findings()
    overall = _new_bucket()
    by_tool: dict[str, dict[str, int]] = {}
    by_category: dict[str, dict[str, int]] = {}
    by_rule: dict[tuple[str, str], dict[str, int]] = {}

    for _pid, finding, vinfo in reviewed:
        verdict = vinfo.get("verdict", "")
        if verdict not in ("confirmed", "benign", "false_positive"):
            continue
        overall[verdict] += 1
        overall["total"] += 1
        tool = tool_of(finding) or finding.get("detector") or "unknown"
        cat = finding.get("category") or "unknown"
        _bump(by_tool, tool, verdict)
        _bump(by_category, cat, verdict)
        for rk in _rule_keys(finding):
            b = by_rule.setdefault(rk, _new_bucket())
            b[verdict] += 1
            b["total"] += 1

    judged = overall["confirmed"] + overall["false_positive"]
    overall_out: dict[str, Any] = {
        **overall,
        "precision": round(overall["confirmed"] / judged, 3) if judged else None,
        "actionable_rate": round(overall["confirmed"] / overall["total"], 3) if overall["total"] else None,
    }

    noisy_rules: list[dict[str, Any]] = []
    suggested: dict[str, list[str]] = {
        "tortured_phrases": [],
        "leftover_patterns": [],
        "cell_lines": [],
        "skip_categories": [],
    }
    for (kind, rule_id), b in sorted(by_rule.items(), key=lambda kv: (-kv[1]["false_positive"], kv[0])):
        r_judged = b["confirmed"] + b["false_positive"]
        if r_judged < min_reviewed:
            continue
        prec = b["confirmed"] / r_judged
        if prec < max_precision:
            noisy_rules.append({
                "kind": kind,
                "rule": rule_id,
                **b,
                "precision": round(prec, 3),
            })
            if kind in suggested:
                suggested[kind].append(rule_id)

    return {
        "overall": overall_out,
        "by_tool": _finalize(by_tool),
        "by_category": _finalize(by_category),
        "noisy_rules": noisy_rules,
        "suggested_allowlist": suggested,
    }


def format_calibration(data: dict[str, Any]) -> str:
    """Human-readable calibration summary table."""
    ov = data["overall"]
    lines = ["Calibration summary", "=" * 60]
    if ov["total"] == 0:
        lines.append("No reviewed verdicts found in this database yet.")
        return "\n".join(lines) + "\n"

    prec_s = f"{ov['precision'] * 100:.1f}%" if ov["precision"] is not None else "n/a"
    lines.append(
        f"Reviewed findings: {ov['total']}  "
        f"(confirmed: {ov['confirmed']}, benign: {ov['benign']}, false positive: {ov['false_positive']}, "
        f"precision: {prec_s})"
    )
    lines.append("")
    lines.append(f"{'Tool':<24} {'Conf':>5} {'Ben':>5} {'FP':>5} {'Total':>6} {'Precision':>10}")
    lines.append("-" * 60)
    for name, b in data["by_tool"].items():
        p = f"{b['precision'] * 100:.1f}%" if b["precision"] is not None else "n/a"
        lines.append(f"{name:<24} {b['confirmed']:>5} {b['benign']:>5} {b['false_positive']:>5} {b['total']:>6} {p:>10}")

    if data["noisy_rules"]:
        lines.append("")
        lines.append("Noisy rules (candidates for --allowlist):")
        for r in data["noisy_rules"]:
            lines.append(
                f"  - [{r['kind']}] {r['rule']}: {r['confirmed']} confirmed, {r['false_positive']} FP "
                f"(precision {r['precision'] * 100:.1f}%)"
            )
    return "\n".join(lines) + "\n"
