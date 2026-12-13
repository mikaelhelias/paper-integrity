# SPDX-License-Identifier: AGPL-3.0-or-later
"""Extract numeric data series from PDF and SVG vector graphics (line plots, scatter plots, bar charts).

Uses the drawing list returned by PyMuPDF's `page.get_drawings()`, preserving exact PDF paint
order (which matches the source array order emitted by matplotlib, R/ggplot2, and MATLAB),
including both individual-marker scatter plots and batched compound `PathCollection` paths.
Also parses standalone `.pdf` and `.svg` vector figures embedded in LaTeX source archives.
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from typing import Any

from ..model import DataSeries, Rect

MIN_SERIES_LEN = 8
MAX_SERIES_LEN = 512
MAX_SERIES_PER_PAGE = 200
MAX_SVG_BYTES = 20 * 1024 * 1024
_ENTITY_DECL = re.compile(rb"<!\s*ENTITY\b", re.I)
_SVG_NUM = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_SVG_PATH_CMD = re.compile(r"([MLHVZmlhvz])([^MLHVZmlhvzCcSsQqTtAa]*)")


def _rgb_key(col: Any) -> tuple[int, ...] | None:
    if col is None:
        return None
    if isinstance(col, (int, float)):
        v = int(round(float(col) * 20))
        return (v, v, v)
    if isinstance(col, (tuple, list)):
        return tuple(int(round(float(c) * 20)) for c in col[:3])
    return None


def _is_evenly_spaced(vals: list[float], tol: float = 0.02) -> bool:
    if len(vals) < 3:
        return True
    diffs = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
    first = diffs[0]
    if abs(first) < 1e-6:
        return False
    return all(abs(d - first) <= tol * abs(first) + 0.05 for d in diffs)


def _has_variance(vals: list[float], min_span: float = 1.0) -> bool:
    if len(vals) < MIN_SERIES_LEN:
        return False
    lo, hi = min(vals), max(vals)
    if hi - lo < min_span:
        return False
    uniq = sorted({round(v, 3) for v in vals})
    if len(uniq) < max(4, min(6, len(vals) // 2)):
        return False
    return True


def _is_strip_jitter(xs: list[float], ys: list[float]) -> bool:
    """True when `xs` looks like narrow categorical strip/beeswarm plot jitter rather than a data axis."""
    if len(xs) < MIN_SERIES_LEN:
        return False
    x_span = max(xs) - min(xs)
    y_span = max(ys) - min(ys)
    if x_span < 28.0 and y_span > 2.5 * max(x_span, 1.0):
        return True
    sxs = sorted(xs)
    gaps = [sxs[i + 1] - sxs[i] for i in range(len(sxs) - 1)]
    if not gaps or x_span <= 0:
        return False
    big_gaps = [i for i, g in enumerate(gaps) if g > max(8.0, 0.08 * x_span)]
    if 1 <= len(big_gaps) <= 16:
        starts = [0] + [i + 1 for i in big_gaps]
        ends = [i + 1 for i in big_gaps] + [len(sxs)]
        cluster_widths = [sxs[e - 1] - sxs[s] for s, e in zip(starts, ends) if e > s]
        min_gap = min(gaps[i] for i in big_gaps)
        if cluster_widths and max(cluster_widths) <= 0.65 * min_gap and len(cluster_widths) >= 2:
            multi = sum(1 for s, e in zip(starts, ends) if e - s >= 3)
            if multi >= 2:
                return True
    return False


def _bbox_of_points(xs: list[float], ys: list[float]) -> Rect:
    return (round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1))


def _emit_scatter_group(
    pts: list[tuple[float, float]],
    pno: int | None,
    label_prefix: str,
    out: list[DataSeries],
    limit: int = MAX_SERIES_PER_PAGE,
) -> None:
    if len(pts) < MIN_SERIES_LEN or len(out) >= limit:
        return
    chunks = _split_contiguous_subplots(pts)
    candidates = chunks if len(chunks) > 1 else [pts]
    for chunk in candidates:
        if len(chunk) < MIN_SERIES_LEN or len(out) >= limit:
            continue
        chunk = chunk[:MAX_SERIES_LEN]
        xs = [p[0] for p in chunk]
        ys = [p[1] for p in chunk]
        bbox = _bbox_of_points(xs, ys)
        if (bbox[2] - bbox[0]) < 10.0 and (bbox[3] - bbox[1]) < 10.0:
            continue
        jitter_x = _is_strip_jitter(xs, ys)
        if _has_variance(ys):
            out.append(
                DataSeries(
                    values=ys,
                    paired=xs,
                    kind="vector_scatter_y",
                    page=pno,
                    bbox=bbox,
                    source=f"{label_prefix} scatter plot Y ({len(ys)} pts)",
                )
            )
        if _has_variance(xs) and not _is_evenly_spaced(xs):
            out.append(
                DataSeries(
                    values=xs,
                    paired=ys,
                    kind="vector_scatter_x",
                    page=pno,
                    bbox=bbox,
                    source=f"{label_prefix} scatter plot X ({len(xs)} pts)",
                    jitter_likely=jitter_x,
                )
            )


def _extract_polylines(drawings: list[dict[str, Any]], pno: int, out: list[DataSeries]) -> None:
    """Extract vertex sequences from line-plot paths (`'l'` segment chains)."""
    for d in drawings:
        if len(out) >= MAX_SERIES_PER_PAGE:
            return
        items = d.get("items") or []
        if len(items) < MIN_SERIES_LEN - 1:
            continue
        subpaths: list[list[tuple[float, float]]] = []
        cur: list[tuple[float, float]] = []
        for it in items:
            if it[0] == "l":
                p0, p1 = it[1], it[2]
                x0, y0, x1, y1 = float(p0.x), float(p0.y), float(p1.x), float(p1.y)
                if cur and math.hypot(x0 - cur[-1][0], y0 - cur[-1][1]) <= 1.0:
                    cur.append((x1, y1))
                else:
                    if len(cur) >= MIN_SERIES_LEN:
                        subpaths.append(cur)
                    cur = [(x0, y0), (x1, y1)]
            else:
                if len(cur) >= MIN_SERIES_LEN:
                    subpaths.append(cur)
                cur = []
        if len(cur) >= MIN_SERIES_LEN:
            subpaths.append(cur)

        for pts in subpaths:
            if len(out) >= MAX_SERIES_PER_PAGE:
                return
            if len(pts) > MIN_SERIES_LEN and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 0.5:
                pts = pts[:-1]
            if len(pts) < MIN_SERIES_LEN:
                continue
            pts = pts[:MAX_SERIES_LEN]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            bbox = _bbox_of_points(xs, ys)
            if (bbox[2] - bbox[0]) < 15.0 and (bbox[3] - bbox[1]) < 15.0:
                continue
            if _has_variance(ys):
                out.append(
                    DataSeries(
                        values=ys,
                        paired=xs,
                        kind="vector_line",
                        page=pno,
                        bbox=bbox,
                        source=f"page {pno} vector line ({len(ys)} pts)",
                    )
                )
            if _has_variance(xs) and not _is_evenly_spaced(xs):
                out.append(
                    DataSeries(
                        values=xs,
                        paired=ys,
                        kind="vector_line_x",
                        page=pno,
                        bbox=bbox,
                        source=f"page {pno} vector line X ({len(xs)} pts)",
                    )
                )


def _marker_shape_sig(items: list[Any]) -> str | None:
    """Return a coarse marker signature if `items` represents a single small plot marker, else None."""
    n = len(items)
    if n == 0 or n > 12:
        return None
    kinds = [it[0] for it in items]
    kset = set(kinds)
    if kset == {"re"} and n == 1:
        return "re"
    if kset == {"c"} and 2 <= n <= 8:
        return f"c{n}"
    if kset <= {"c", "l"} and 2 <= n <= 10:
        return f"cl{n}"
    if kset == {"l"} and 2 <= n <= 8:
        return f"l{n}"
    if kset == {"qu"} and n == 1:
        return "qu"
    return None


def _split_contiguous_subplots(pts: list[tuple[float, float]]) -> list[list[tuple[float, float]]]:
    """Split a paint-ordered marker list into separate chunks if the markers jump to a distant subplot."""
    if len(pts) < MIN_SERIES_LEN * 2:
        return [pts]
    chunks: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = [pts[0]]
    min_x = max_x = pts[0][0]
    min_y = max_y = pts[0][1]
    for i in range(1, len(pts)):
        x, y = pts[i]
        dx = max(0.0, min_x - x, x - max_x)
        dy = max(0.0, min_y - y, y - max_y)
        if len(cur) >= MIN_SERIES_LEN and (dx > 85.0 or dy > 85.0):
            look = pts[i : min(len(pts), i + 4)]
            if len(look) >= 3 and all(
                max(0.0, min_x - lx, lx - max_x) > 55.0 or max(0.0, min_y - ly, ly - max_y) > 55.0
                for lx, ly in look
            ):
                chunks.append(cur)
                cur = [(x, y)]
                min_x = max_x = x
                min_y = max_y = y
                continue
        cur.append((x, y))
        if x < min_x:
            min_x = x
        elif x > max_x:
            max_x = x
        if y < min_y:
            min_y = y
        elif y > max_y:
            max_y = y
    if cur:
        chunks.append(cur)
    return chunks if len(chunks) > 1 else [pts]


def _extract_scatter_markers(drawings: list[dict[str, Any]], pno: int, out: list[DataSeries]) -> None:
    """Group repeated small marker shapes in PDF paint order to recover scatter plot coordinates."""
    groups: dict[tuple[Any, ...], list[tuple[float, float]]] = {}
    for d in drawings:
        rect = d.get("rect")
        if rect is None:
            continue
        x0, y0, x1, y1 = float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3])
        w, h = x1 - x0, y1 - y0
        if not (0.8 <= w <= 18.0 and 0.8 <= h <= 18.0):
            continue
        if max(w, h) / max(min(w, h), 1e-3) > 2.5:
            continue
        items = d.get("items") or []
        sig = _marker_shape_sig(items)
        if sig is None:
            continue
        key = (
            sig,
            _rgb_key(d.get("fill")),
            _rgb_key(d.get("color")),
            int(round(w * 2)),
            int(round(h * 2)),
        )
        groups.setdefault(key, []).append(((x0 + x1) * 0.5, (y0 + y1) * 0.5))

    for pts in groups.values():
        _emit_scatter_group(pts, pno, f"page {pno}", out)


def _extract_compound_scatter_markers(drawings: list[dict[str, Any]], pno: int, out: list[DataSeries]) -> None:
    """Extract batched scatter markers packed into a single compound PDF drawing path."""
    for d in drawings:
        if len(out) >= MAX_SERIES_PER_PAGE:
            return
        items = d.get("items") or []
        if len(items) < MIN_SERIES_LEN:
            continue

        # Case A: multiple small rectangles (`'re'`) packed in one drawing
        re_items = [it[1] for it in items if it[0] == "re"]
        if len(re_items) >= MIN_SERIES_LEN and len(re_items) == len(items):
            small_pts: list[tuple[float, float]] = []
            widths: list[float] = []
            heights: list[float] = []
            for r in re_items:
                w = float(r.x1) - float(r.x0)
                h = float(r.y1) - float(r.y0)
                if 0.8 <= w <= 18.0 and 0.8 <= h <= 18.0 and max(w, h) / max(min(w, h), 1e-3) <= 2.5:
                    small_pts.append(((float(r.x0) + float(r.x1)) * 0.5, (float(r.y0) + float(r.y1)) * 0.5))
                    widths.append(w)
                    heights.append(h)
            if len(small_pts) >= MIN_SERIES_LEN and widths:
                mw = sorted(widths)[len(widths) // 2]
                mh = sorted(heights)[len(heights) // 2]
                consistent = [
                    pt for pt, w, h in zip(small_pts, widths, heights)
                    if abs(w - mw) <= max(1.0, 0.35 * mw) and abs(h - mh) <= max(1.0, 0.35 * mh)
                ]
                _emit_scatter_group(consistent, pno, f"page {pno} batched", out)
            continue

        # Case B: multiple disconnected small closed Bezier/polygon subpaths (`'c'`/`'l'`) in one drawing
        if len(items) < MIN_SERIES_LEN * 2:
            continue
        subpaths: list[list[tuple[float, float]]] = []
        cur_pts: list[tuple[float, float]] = []
        cur_start: tuple[float, float] | None = None
        cur_end: tuple[float, float] | None = None
        for it in items:
            kind = it[0]
            if kind == "c":
                p0, p1, p2, p3 = it[1], it[2], it[3], it[4]
                seg_start = (float(p0.x), float(p0.y))
                seg_end = (float(p3.x), float(p3.y))
                seg_pts = [
                    seg_start,
                    (float(p1.x), float(p1.y)),
                    (float(p2.x), float(p2.y)),
                    seg_end,
                ]
            elif kind == "l":
                p0, p1 = it[1], it[2]
                seg_start = (float(p0.x), float(p0.y))
                seg_end = (float(p1.x), float(p1.y))
                seg_pts = [seg_start, seg_end]
            else:
                if cur_pts:
                    subpaths.append(cur_pts)
                    cur_pts = []
                    cur_start = cur_end = None
                continue

            if cur_end is not None and math.hypot(seg_start[0] - cur_end[0], seg_start[1] - cur_end[1]) > 1.0:
                subpaths.append(cur_pts)
                cur_pts = list(seg_pts)
                cur_start = seg_start
                cur_end = seg_end
            else:
                if cur_start is None:
                    cur_start = seg_start
                cur_pts.extend(seg_pts)
                cur_end = seg_end
                # Close subpath when a small loop returns to its starting point
                if (
                    len(cur_pts) >= 4
                    and math.hypot(cur_end[0] - cur_start[0], cur_end[1] - cur_start[1]) <= 0.6
                ):
                    subpaths.append(cur_pts)
                    cur_pts = []
                    cur_start = cur_end = None
        if cur_pts:
            subpaths.append(cur_pts)

        if len(subpaths) < MIN_SERIES_LEN:
            continue
        centroids: list[tuple[float, float]] = []
        sub_ws: list[float] = []
        sub_hs: list[float] = []
        for sp in subpaths:
            if len(sp) > 48:
                continue
            xs = [p[0] for p in sp]
            ys = [p[1] for p in sp]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            w, h = x1 - x0, y1 - y0
            if 0.8 <= w <= 18.0 and 0.8 <= h <= 18.0 and max(w, h) / max(min(w, h), 1e-3) <= 2.5:
                centroids.append(((x0 + x1) * 0.5, (y0 + y1) * 0.5))
                sub_ws.append(w)
                sub_hs.append(h)
        if len(centroids) >= MIN_SERIES_LEN and sub_ws:
            mw = sorted(sub_ws)[len(sub_ws) // 2]
            mh = sorted(sub_hs)[len(sub_hs) // 2]
            consistent = [
                pt for pt, w, h in zip(centroids, sub_ws, sub_hs)
                if abs(w - mw) <= max(1.0, 0.35 * mw) and abs(h - mh) <= max(1.0, 0.35 * mh)
            ]
            _emit_scatter_group(consistent, pno, f"page {pno} batched", out)


def _is_axis_rect(d: dict[str, Any]) -> tuple[float, float, float, float] | None:
    """Return (x0, y0, x1, y1) if `d` is a filled axis-aligned rectangle."""
    if d.get("fill") is None:
        return None
    items = d.get("items") or []
    if not items:
        return None
    kinds = {it[0] for it in items}
    if kinds == {"re"} and len(items) == 1:
        r = items[0][1]
        return (float(r.x0), float(r.y0), float(r.x1), float(r.y1))
    if kinds == {"l"} and 3 <= len(items) <= 5:
        for it in items:
            p0, p1 = it[1], it[2]
            if abs(p0.x - p1.x) > 0.3 and abs(p0.y - p1.y) > 0.3:
                return None
        r = d.get("rect")
        if r is not None:
            return (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
    return None


def _extract_bars(drawings: list[dict[str, Any]], pno: int, out: list[DataSeries]) -> None:
    """Extract bar-chart heights (vertical) and widths (horizontal) from baseline-aligned filled rectangles."""
    v_groups: dict[tuple[Any, ...], list[tuple[float, float, float, float]]] = {}
    h_groups: dict[tuple[Any, ...], list[tuple[float, float, float, float]]] = {}

    for d in drawings:
        rect = _is_axis_rect(d)
        if rect is None:
            continue
        x0, y0, x1, y1 = rect
        w, h = x1 - x0, y1 - y0
        col = _rgb_key(d.get("fill"))
        if 2.0 <= w <= 65.0 and 1.0 <= h <= 450.0:
            v_groups.setdefault((round(y1, 1), round(w, 0), col), []).append(rect)
        if 2.0 <= h <= 65.0 and 1.0 <= w <= 450.0:
            h_groups.setdefault((round(x0, 1), round(h, 0), col), []).append(rect)

    for rects in v_groups.values():
        if len(rects) < MIN_SERIES_LEN or len(out) >= MAX_SERIES_PER_PAGE:
            continue
        rects_sorted = sorted(rects, key=lambda r: r[0])[:MAX_SERIES_LEN]
        xs = [r[0] for r in rects_sorted]
        if len({round(x, 1) for x in xs}) < MIN_SERIES_LEN:
            continue
        heights = [r[3] - r[1] for r in rects_sorted]
        if _has_variance(heights, min_span=2.0):
            bbox = (
                round(min(r[0] for r in rects_sorted), 1),
                round(min(r[1] for r in rects_sorted), 1),
                round(max(r[2] for r in rects_sorted), 1),
                round(max(r[3] for r in rects_sorted), 1),
            )
            out.append(
                DataSeries(
                    values=heights,
                    kind="vector_bar",
                    page=pno,
                    bbox=bbox,
                    source=f"page {pno} vertical bar chart ({len(heights)} bars)",
                )
            )

    for rects in h_groups.values():
        if len(rects) < MIN_SERIES_LEN or len(out) >= MAX_SERIES_PER_PAGE:
            continue
        rects_sorted = sorted(rects, key=lambda r: r[1])[:MAX_SERIES_LEN]
        ys = [r[1] for r in rects_sorted]
        if len({round(y, 1) for y in ys}) < MIN_SERIES_LEN:
            continue
        widths = [r[2] - r[0] for r in rects_sorted]
        if _has_variance(widths, min_span=2.0):
            bbox = (
                round(min(r[0] for r in rects_sorted), 1),
                round(min(r[1] for r in rects_sorted), 1),
                round(max(r[2] for r in rects_sorted), 1),
                round(max(r[3] for r in rects_sorted), 1),
            )
            out.append(
                DataSeries(
                    values=widths,
                    kind="vector_bar",
                    page=pno,
                    bbox=bbox,
                    source=f"page {pno} horizontal bar chart ({len(widths)} bars)",
                )
            )


def extract_page_vectors(drawings: list[dict[str, Any]], pno: int) -> list[DataSeries]:
    """Extract candidate numeric plot series from one page's PyMuPDF `page.get_drawings()`."""
    if not drawings:
        return []
    out: list[DataSeries] = []
    _extract_polylines(drawings, pno, out)
    _extract_scatter_markers(drawings, pno, out)
    _extract_compound_scatter_markers(drawings, pno, out)
    _extract_bars(drawings, pno, out)
    return out


# --- Standalone PDF / SVG figure extractors (for LaTeX / arXiv source archives) -------------

def extract_pdf_bytes_vectors(data: bytes, source_name: str, max_pages: int = 8) -> list[DataSeries]:
    """Extract vector plot series from an embedded standalone PDF figure (e.g. inside an arXiv archive)."""
    import pymupdf

    out: list[DataSeries] = []
    try:
        pdf = pymupdf.open(stream=data, filetype="pdf")
    except Exception:
        return []
    with pdf:
        for pno in range(1, min(pdf.page_count, max_pages) + 1):
            if len(out) >= MAX_SERIES_PER_PAGE:
                break
            page = pdf[pno - 1]
            try:
                drawings = page.get_drawings()
            except Exception:
                continue
            for s in extract_page_vectors(drawings, pno):
                suffix = f" (p.{pno})" if pdf.page_count > 1 else ""
                s.page = None
                s.source = f"{source_name}{suffix}: {s.source}"
                out.append(s)
    return out


def _svg_local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _parse_svg_path_points(d: str) -> list[tuple[float, float]]:
    """Extract polyline vertex pairs from an SVG `<path d='...'>` consisting of M/L/H/V commands."""
    pts: list[tuple[float, float]] = []
    cx = cy = 0.0
    for cmd, body in _SVG_PATH_CMD.findall(d):
        nums = [float(x) for x in _SVG_NUM.findall(body)]
        if cmd in ("M", "L"):
            for i in range(0, len(nums) - 1, 2):
                cx, cy = nums[i], nums[i + 1]
                pts.append((cx, cy))
        elif cmd in ("m", "l"):
            for i in range(0, len(nums) - 1, 2):
                cx += nums[i]
                cy += nums[i + 1]
                pts.append((cx, cy))
        elif cmd == "H":
            for v in nums:
                cx = v
                pts.append((cx, cy))
        elif cmd == "h":
            for v in nums:
                cx += v
                pts.append((cx, cy))
        elif cmd == "V":
            for v in nums:
                cy = v
                pts.append((cx, cy))
        elif cmd == "v":
            for v in nums:
                cy += v
                pts.append((cx, cy))
        if len(pts) >= MAX_SERIES_LEN:
            break
    return pts


def extract_svg_bytes_vectors(data: bytes, source_name: str) -> list[DataSeries]:
    """Extract line, scatter, and bar series from a standalone SVG figure using stdlib XML only."""
    if not data or len(data) > MAX_SVG_BYTES or _ENTITY_DECL.search(data[:65536]):
        return []
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return []

    out: list[DataSeries] = []
    circle_groups: dict[tuple[str, str, str], list[tuple[float, float]]] = {}
    bar_groups: dict[tuple[float, float, str], list[tuple[float, float, float, float]]] = {}

    for el in root.iter():
        if len(out) >= MAX_SERIES_PER_PAGE:
            break
        tag = _svg_local(el.tag)
        if tag in ("polyline", "polygon"):
            raw_pts = el.attrib.get("points") or ""
            nums = [float(x) for x in _SVG_NUM.findall(raw_pts)]
            pts = [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)][:MAX_SERIES_LEN]
            if len(pts) >= MIN_SERIES_LEN:
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                bbox = _bbox_of_points(xs, ys)
                if _has_variance(ys):
                    out.append(
                        DataSeries(
                            values=ys, paired=xs, kind="vector_line", page=None, bbox=bbox,
                            source=f"{source_name}: SVG polyline ({len(ys)} pts)",
                        )
                    )
                if _has_variance(xs) and not _is_evenly_spaced(xs):
                    out.append(
                        DataSeries(
                            values=xs, paired=ys, kind="vector_line_x", page=None, bbox=bbox,
                            source=f"{source_name}: SVG polyline X ({len(xs)} pts)",
                        )
                    )
        elif tag == "path":
            d_attr = el.attrib.get("d") or ""
            if len(d_attr) > 20 and not re.search(r"[CcSsQqTtAa]", d_attr):
                pts = _parse_svg_path_points(d_attr)
                if len(pts) >= MIN_SERIES_LEN:
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    bbox = _bbox_of_points(xs, ys)
                    if _has_variance(ys):
                        out.append(
                            DataSeries(
                                values=ys, paired=xs, kind="vector_line", page=None, bbox=bbox,
                                source=f"{source_name}: SVG path ({len(ys)} pts)",
                            )
                        )
                    if _has_variance(xs) and not _is_evenly_spaced(xs):
                        out.append(
                            DataSeries(
                                values=xs, paired=ys, kind="vector_line_x", page=None, bbox=bbox,
                                source=f"{source_name}: SVG path X ({len(xs)} pts)",
                            )
                        )
        elif tag in ("circle", "ellipse"):
            try:
                cx = float(el.attrib.get("cx", ""))
                cy = float(el.attrib.get("cy", ""))
                r_raw = el.attrib.get("r") or el.attrib.get("rx") or ""
                r = float(r_raw)
            except ValueError:
                continue
            if 0.4 <= r <= 12.0:
                key = (f"{r:.1f}", el.attrib.get("fill", ""), el.attrib.get("stroke", ""))
                circle_groups.setdefault(key, []).append((cx, cy))
        elif tag == "rect":
            try:
                x = float(el.attrib.get("x", ""))
                y = float(el.attrib.get("y", ""))
                w = float(el.attrib.get("width", ""))
                h = float(el.attrib.get("height", ""))
            except ValueError:
                continue
            if 2.0 <= w <= 65.0 and 1.0 <= h <= 450.0:
                bar_groups.setdefault((round(y + h, 1), round(w, 0), el.attrib.get("fill", "")), []).append(
                    (x, y, x + w, y + h)
                )

    for pts in circle_groups.values():
        _emit_scatter_group(pts, None, f"{source_name}: SVG", out)

    for rects in bar_groups.values():
        if len(rects) < MIN_SERIES_LEN or len(out) >= MAX_SERIES_PER_PAGE:
            continue
        rects_sorted = sorted(rects, key=lambda r: r[0])[:MAX_SERIES_LEN]
        heights = [r[3] - r[1] for r in rects_sorted]
        if _has_variance(heights, min_span=2.0):
            out.append(
                DataSeries(
                    values=heights, kind="vector_bar", page=None,
                    source=f"{source_name}: SVG bar chart ({len(heights)} bars)",
                )
            )
    return out
