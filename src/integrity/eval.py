# SPDX-License-Identifier: AGPL-3.0-or-later
"""Precision, recall, false-positive-rate, and precision@top-K evaluation harness.

Evaluates `integrity` against a labeled manifest of known-flagged papers (e.g. retracted
or PubPeer-documented cases) and clean cross-disciplinary controls so rule and threshold
changes are measured quantitatively.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .check import check_file
from .model import Strength
from .ruleset import Rules, load_rules

PRIORITY_RANK = {"none": 0, "low": 1, "medium": 2, "high": 3}
STRENGTH_RANK = {s.value: s.rank for s in Strength}


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    """Load a `.json` or `.jsonl` benchmark manifest, resolving relative paper paths."""
    mpath = Path(path).resolve()
    base = mpath.parent
    raw = mpath.read_text(encoding="utf-8-sig").strip()
    if not raw:
        return []
    if mpath.suffix.lower() == ".jsonl":
        items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    else:
        parsed = json.loads(raw)
        items = parsed["items"] if isinstance(parsed, dict) and "items" in parsed else parsed
    out: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict) or not item.get("path"):
            continue
        p = Path(item["path"])
        if not p.is_absolute():
            p = (base / p).resolve()
        out.append({
            **item,
            "path": str(p),
            "label": str(item.get("label", "clean")).lower(),
            "expected_categories": list(item.get("expected_categories") or []),
            "discipline": str(item.get("discipline") or "unspecified"),
        })
    return out


def _metrics(tp: int, fp: int, tn: int, fn: int) -> dict[str, Any]:
    prec = tp / (tp + fp) if (tp + fp) else None
    rec = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec)) else None
    fpr = fp / (fp + tn) if (fp + tn) else None
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(prec, 4) if prec is not None else None,
        "recall": round(rec, 4) if rec is not None else None,
        "f1": round(f1, 4) if f1 is not None else None,
        "false_positive_rate": round(fpr, 4) if fpr is not None else None,
    }


def evaluate(manifest_path: str | Path, rules: Rules | None = None,
             tools: list[str] | None = None, skip: list[str] | None = None,
             min_priority: str = "medium", top_k: int = 10) -> dict[str, Any]:
    """Run screening over all items in `manifest_path` and compute benchmark metrics."""
    rules = rules or load_rules()
    items = load_manifest(manifest_path)
    min_rank = PRIORITY_RANK.get(min_priority, 2)
    started = time.perf_counter()

    tp = fp = tn = fn = 0
    by_cat: dict[str, list[int]] = {}  # cat -> [tp, fp, fn]
    by_disc: dict[str, list[int]] = {}  # disc -> [tp, fp, tn, fn]
    scored_rows: list[tuple[tuple[int, int, int], bool]] = []
    errors: list[dict[str, str]] = []
    details: list[dict[str, Any]] = []

    for item in items:
        is_pos = item["label"] in ("flagged", "positive", "retracted", "problematic")
        disc = item["discipline"]
        d_cnt = by_disc.setdefault(disc, [0, 0, 0, 0])
        try:
            report = check_file(item["path"], rules, tools=tools, skip=skip)
        except Exception as exc:
            errors.append({"path": item["path"], "error": str(exc)})
            continue

        prio = report.get("priority", "none")
        prio_rank = PRIORITY_RANK.get(prio, 0)
        graded = [f for f in report.get("findings", []) if f.get("strength") != "info"]
        fired_cats = {f["category"] for f in graded}
        max_str = max((STRENGTH_RANK.get(f.get("strength", "info"), 0) for f in graded), default=0)
        pred_pos = prio_rank >= min_rank

        if is_pos and pred_pos:
            tp += 1
            d_cnt[0] += 1
        elif not is_pos and pred_pos:
            fp += 1
            d_cnt[1] += 1
        elif not is_pos and not pred_pos:
            tn += 1
            d_cnt[2] += 1
        else:
            fn += 1
            d_cnt[3] += 1

        scored_rows.append(((prio_rank, max_str, len(graded)), is_pos))

        expected = set(item["expected_categories"])
        if is_pos and expected:
            for c in expected:
                c_cnt = by_cat.setdefault(c, [0, 0, 0])
                if c in fired_cats:
                    c_cnt[0] += 1  # tp
                else:
                    c_cnt[2] += 1  # fn
        if not is_pos:
            for c in fired_cats:
                c_cnt = by_cat.setdefault(c, [0, 0, 0])
                c_cnt[1] += 1  # fp

        details.append({
            "path": item["path"],
            "label": item["label"],
            "discipline": disc,
            "priority": prio,
            "predicted_flagged": pred_pos,
            "fired_categories": sorted(fired_cats),
            "expected_categories": sorted(expected),
        })

    elapsed = max(time.perf_counter() - started, 1e-6)
    scored_rows.sort(key=lambda r: r[0], reverse=True)
    k = min(max(1, top_k), len(scored_rows))
    p_at_k = round(sum(1 for _, pos in scored_rows[:k] if pos) / k, 4) if k else None

    cat_out: dict[str, dict[str, Any]] = {}
    for c, (ctp, cfp, cfn) in sorted(by_cat.items()):
        c_prec = ctp / (ctp + cfp) if (ctp + cfp) else None
        c_rec = ctp / (ctp + cfn) if (ctp + cfn) else None
        cat_out[c] = {
            "tp": ctp, "fp": cfp, "fn": cfn,
            "precision": round(c_prec, 4) if c_prec is not None else None,
            "recall": round(c_rec, 4) if c_rec is not None else None,
        }

    return {
        "manifest": str(manifest_path),
        "min_priority": min_priority,
        "top_k": k,
        "overall": {**_metrics(tp, fp, tn, fn), "precision_at_k": p_at_k},
        "by_category": cat_out,
        "by_discipline": {d: _metrics(*vals) for d, vals in sorted(by_disc.items())},
        "throughput": {
            "papers": len(details),
            "errors": len(errors),
            "elapsed_s": round(elapsed, 3),
            "papers_per_second": round(len(details) / elapsed, 2),
        },
        "errors": errors,
        "items": details,
    }


def compare_baseline(current: dict[str, Any], baseline: dict[str, Any]) -> dict[str, float | None]:
    """Compute metric deltas (`current - baseline`) for regression tracking."""
    cur_ov = current.get("overall") or {}
    base_ov = baseline.get("overall") or {}
    out: dict[str, float | None] = {}
    for key in ("precision", "recall", "f1", "false_positive_rate", "precision_at_k"):
        c, b = cur_ov.get(key), base_ov.get(key)
        out[key] = round(c - b, 4) if (c is not None and b is not None) else None
    return out


def format_eval(result: dict[str, Any], diff: dict[str, float | None] | None = None) -> str:
    ov = result["overall"]
    tp = result["throughput"]

    def pct(v: float | None, delta: float | None = None) -> str:
        if v is None:
            return "n/a"
        s = f"{v * 100:.1f}%"
        if delta is not None:
            s += f" ({delta * 100:+.1f}pp)"
        return s

    lines = [
        f"Evaluation: {result['manifest']}  (min_priority={result['min_priority']}, papers={tp['papers']}, {tp['papers_per_second']} papers/s)",
        "=" * 72,
        f"Precision:           {pct(ov['precision'], diff.get('precision') if diff else None)}",
        f"Recall:              {pct(ov['recall'], diff.get('recall') if diff else None)}",
        f"F1:                  {pct(ov['f1'], diff.get('f1') if diff else None)}",
        f"False positive rate: {pct(ov['false_positive_rate'], diff.get('false_positive_rate') if diff else None)}",
        f"Precision@{result['top_k']}:         {pct(ov['precision_at_k'], diff.get('precision_at_k') if diff else None)}",
        f"Counts:              TP={ov['tp']}  FP={ov['fp']}  TN={ov['tn']}  FN={ov['fn']}",
    ]
    if result["by_category"]:
        lines.extend(["", f"{'Category':<34} {'TP':>4} {'FP':>4} {'FN':>4} {'Prec':>8} {'Rec':>8}", "-" * 72])
        for cat, c in result["by_category"].items():
            lines.append(f"{cat:<34} {c['tp']:>4} {c['fp']:>4} {c['fn']:>4} {pct(c['precision']):>8} {pct(c['recall']):>8}")
    if result["errors"]:
        lines.extend(["", f"Errors ({len(result['errors'])}):"])
        for err in result["errors"][:5]:
            lines.append(f"  - {err['path']}: {err['error']}")
    return "\n".join(lines) + "\n"
