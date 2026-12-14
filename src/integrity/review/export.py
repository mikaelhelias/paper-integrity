# SPDX-License-Identifier: AGPL-3.0-or-later
"""Confirmed-verdict evidence bundle export (Markdown + annotated PNG ZIP archive).

Produces neutral, COPE-/PubPeer-ready summaries containing only the findings with the chosen
recorded verdict (default: confirmed), exact locations and quotes, structured discrepancies,
reviewer notes, and (in ZIP bundles) annotated page/figure PNG crops of the paper itself.
"""
from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..model import IMAGE_FILE_FORMATS
from .summary import _where

MAX_BUNDLE_IMAGES = 24


def _escape_md_inline(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def _in_this_paper(side: dict[str, Any] | None) -> dict[str, Any]:
    """One side of a matched pair, or nothing when it is a place in another paper (marked `paper`),
    whose page and box mean something else in this paper's file."""
    return side if side and "paper" not in side else {}


def _finding_details_lines(finding: dict[str, Any]) -> list[str]:
    """Concise, category-specific factual bullet points from `finding['details']`."""
    cat = finding.get("category", "")
    d = finding.get("details") or {}
    lines: list[str] = []
    if cat == "misidentified_cell_line":
        if d.get("claimed_origin"):
            lines.append(f"- **Claimed origin:** {d['claimed_origin']}")
        if d.get("authentic_origin"):
            lines.append(f"- **Authentic identity:** {d['authentic_origin']}")
        if d.get("cellosaurus"):
            lines.append(f"- **Cellosaurus:** {d['cellosaurus']}")
    elif cat == "statistical_inconsistency":
        if d.get("reported_p") is not None and d.get("computed_p") is not None:
            lines.append(f"- **Reported vs. computed p-value:** `p {d.get('operator', '=')} {d['reported_p']}` vs. computed `p ≈ {d['computed_p']}`")
    elif cat == "numerical_inconsistency":
        if d.get("check") == "ratio_percentage":
            lines.append(f"- **Arithmetic:** `{d.get('numerator')}/{d.get('denominator')}` = `{d.get('expected_pct')}%` (reported `{d.get('reported_pct')}%`)")
        elif d.get("check") == "grim":
            lines.append(f"- **GRIM check:** Mean `{d.get('mean')}` with `N = {d.get('n')}`")
    elif cat == "prng_generated_data":
        gen = d.get("generator_label") or d.get("generator") or "PRNG"
        off = f", offset `{d['offset']}`" if d.get("offset") else ""
        lines.append(
            f"- **PRNG match:** `{gen}` ({d.get('points', '?')} points{off}, `r = {d.get('correlation', '?')}`, "
            f"max std residual `{d.get('max_std_residual', '?')}`)"
        )
        if d.get("series_source"):
            lines.append(f"- **Data source:** {d['series_source']}")
    elif cat in ("image_duplication", "blot_background_reuse"):
        for p in (d.get("pairs") or [])[:5]:
            if p.get("text"):
                lines.append(f"- **Pair:** {p['text']}")
    elif cat == "image_reuse_across_papers":
        for p in (d.get("pairs") or [])[:5]:
            own, theirs = p.get("first") or {}, p.get("second") or {}
            title = (p.get("other") or {}).get("title") or theirs.get("title") or "another paper"
            change = ", ".join(p.get("changes") or []) or p.get("transform") or "identical"
            lines.append(f"- **Other paper:** {title}: {_where(own)} here, {_where(theirs)} there "
                         f"(similarity {p.get('similarity', '?')}, {change})")
    elif cat in ("reference_not_found", "reference_mismatch", "reference_identifier_error", "reference_retracted"):
        for item in (d.get("entries") or [])[:5]:
            raw = item.get("raw") or item.get("title") or ""
            if raw:
                lines.append(f"- **Reference:** {raw[:220]}")
    return lines


def export_markdown(paper: dict[str, Any], include: tuple[str, ...] = ("confirmed",),
                    image_refs: dict[int, list[tuple[str, str]]] | None = None) -> str:
    """Neutral Markdown report of selected (default: confirmed) findings for one paper."""
    report = paper["report"]
    finfo = report["file"]
    pinfo = report.get("paper") or {}
    title = pinfo.get("title") or finfo["path"]
    basename = finfo["path"].replace("\\", "/").rsplit("/", 1)[-1]
    checked_at = paper.get("checked_at")
    checked_str = (datetime.fromtimestamp(checked_at, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                   if isinstance(checked_at, (int, float)) else "")

    lines = [
        f"# Screening Notes: {title}",
        "",
        f"- **File:** `{basename}`" + (f" (`SHA-256: {finfo['sha256']}`)" if finfo.get("sha256") else ""),
    ]
    for ident_key, label in (("doi", "DOI"), ("arxiv", "arXiv"), ("pmid", "PMID"), ("pmcid", "PMCID")):
        if pinfo.get(ident_key):
            lines.append(f"- **{label}:** `{pinfo[ident_key]}`")
    if paper.get("link"):
        lines.append(f"- **Link:** {paper['link']}")
    if checked_str:
        lines.append(f"- **Screened:** {checked_str}")

    lines.extend([
        "",
        "> *The observations below were identified by automated screening. They are listed because of the verdict "
        f"recorded for each of them ({', '.join(v.replace('_', ' ') for v in include)}). "
        "Each may have an innocent explanation; they are shared neutrally for author or editorial review.*",
        "",
    ])

    chosen = [x for x in report["findings"] if (x.get("verdict") or {}).get("verdict") in include]
    if not chosen:
        lines.append("No findings matched the requested verdict filter.")
        return "\n".join(lines).rstrip() + "\n"

    for i, x in enumerate(chosen, start=1):
        verdict = (x.get("verdict") or {}).get("verdict", "")
        lines.append(f"## {i}. {x['title']}")
        lines.append("")
        lines.append(f"- **Location:** {_where(x['location'])}")
        lines.append(f"- **Category:** `{x['category']}` ({x.get('strength', '')}) — verdict: **{verdict}**")
        lines.extend(_finding_details_lines(x))
        if x.get("evidence"):
            lines.append("")
            lines.append("> " + _escape_md_inline(str(x["evidence"])).replace("\n", "\n> "))
        note = (x.get("verdict") or {}).get("note")
        if note:
            lines.append("")
            lines.append(f"**Reviewer note:** {_escape_md_inline(note)}")
        if image_refs and i in image_refs:
            lines.append("")
            for caption, rel_path in image_refs[i]:
                lines.append(f"![{caption}]({rel_path})")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _collect_finding_images(path: str, fmt: str, finding: dict[str, Any], idx: int,
                            budget: list[int]) -> list[tuple[str, str, bytes]]:
    """Render annotated PNG evidence images for one finding: [(caption, filename, png_bytes)]."""
    if budget[0] <= 0 or not path or not Path(path).exists():
        return []
    from .server import marked_figure, render_page, source_image

    out: list[tuple[str, str, bytes]] = []
    details = finding.get("details") or {}
    loc = finding.get("location") or {}

    # 1. Image-duplication pairs
    pairs = details.get("pairs") or []
    if pairs and fmt == "pdf":
        by_page: dict[int, list[tuple[int, tuple[float, float, float, float]]]] = {}
        for pno_i, pair in enumerate(pairs[:6], start=1):
            for side in ("first", "second"):
                s = _in_this_paper(pair.get(side))
                if s.get("page") and s.get("bbox") and len(s["bbox"]) == 4:
                    bx = s["bbox"]
                    by_page.setdefault(int(s["page"]), []).append(
                        (pno_i, (float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])))
                    )
        for pno, marks in sorted(by_page.items()):
            if budget[0] <= 0:
                break
            png = marked_figure(path, pno, marks)
            if png:
                fname = f"images/finding_{idx:02d}_page_{pno}_marked.png"
                out.append((f"Finding {idx} annotated figure (page {pno})", fname, png))
                budget[0] -= 1
        return out

    if pairs and fmt in IMAGE_FILE_FORMATS:
        seen_src: set[str] = set()
        for pair in pairs[:4]:
            for side in ("first", "second"):
                src = _in_this_paper(pair.get(side)).get("source")
                if src and src not in seen_src and budget[0] > 0:
                    seen_src.add(src)
                    png = source_image(path, src)
                    if png:
                        safe_stem = Path(src).stem.replace(" ", "_")[:32]
                        fname = f"images/finding_{idx:02d}_{len(seen_src)}_{safe_stem}.png"
                        out.append((f"Finding {idx} figure ({src})", fname, png))
                        budget[0] -= 1
        return out

    # 2. Single-location PDF finding with bbox (edited background, hidden text, prompt injection, etc.)
    if fmt == "pdf" and loc.get("page") and loc.get("bbox") and len(loc["bbox"]) == 4:
        pno = int(loc["page"])
        bx = loc["bbox"]
        bbox = (float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3]))
        png = (marked_figure(path, pno, [(1, bbox)])
               if finding.get("category") == "background_edit"
               else render_page(path, pno, highlight=bbox))
        if png:
            fname = f"images/finding_{idx:02d}_page_{pno}.png"
            out.append((f"Finding {idx} highlighted (page {pno})", fname, png))
            budget[0] -= 1
    elif fmt in IMAGE_FILE_FORMATS and loc.get("source"):
        png = source_image(path, loc["source"])
        if png:
            safe_stem = Path(loc["source"]).stem.replace(" ", "_")[:32]
            fname = f"images/finding_{idx:02d}_{safe_stem}.png"
            out.append((f"Finding {idx} figure ({loc['source']})", fname, png))
            budget[0] -= 1
    return out


def export_bundle(paper: dict[str, Any], include: tuple[str, ...] = ("confirmed",)) -> bytes:
    """Self-contained ZIP bundle with `report.md`, `report.json`, and annotated `images/*.png`."""
    report = paper["report"]
    finfo = report["file"]
    chosen = [x for x in report["findings"] if (x.get("verdict") or {}).get("verdict") in include]

    budget = [MAX_BUNDLE_IMAGES]
    image_refs: dict[int, list[tuple[str, str]]] = {}
    image_files: list[tuple[str, bytes]] = []
    for i, x in enumerate(chosen, start=1):
        rendered = _collect_finding_images(finfo.get("path", ""), finfo.get("format", ""), x, i, budget)
        if rendered:
            image_refs[i] = [(cap, fname) for cap, fname, _ in rendered]
            image_files.extend((fname, data) for _, fname, data in rendered)

    md = export_markdown(paper, include=include, image_refs=image_refs)
    trimmed_json = {
        "paper": report.get("paper"),
        "file": {k: finfo.get(k) for k in ("path", "format", "pages", "sha256")},
        "priority": report.get("priority"),
        "exported_verdicts": list(include),
        "findings": chosen,
    }

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("report.md", md.encode("utf-8"))
        zf.writestr("report.json", json.dumps(trimmed_json, indent=2, ensure_ascii=False).encode("utf-8"))
        for fname, data in image_files:
            zf.writestr(fname, data)
    return buf.getvalue()
