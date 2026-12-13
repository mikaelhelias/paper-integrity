# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local HTTP server for the review screen.

Listens on 127.0.0.1 only. Requests whose Host header is not this server are refused
(protects against DNS rebinding), and every request that changes data must be JSON with
an `X-Integrity-Review` header, which other websites cannot send cross-origin.
Files are opened only by the paper ID stored in the database, never by a path from the request.
"""
from __future__ import annotations

import json
import logging
import math
import re
import threading
import urllib.parse
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any

from ..model import IMAGE_FILE_FORMATS
from ..parse.webpage import page_caption
from ..store import Store
from .export import export_bundle, export_markdown
from .summary import summary_text

_log = logging.getLogger(__name__)
_PYMUPDF_LOCK = threading.Lock()  # MuPDF is not thread-safe across concurrent HTTP worker threads

_PAGE = re.compile(r"^/api/papers/(\d+)/page/(\d+)\.png$")
_PAPER = re.compile(r"^/api/papers/(\d+)$")
_VERDICT = re.compile(r"^/api/papers/(\d+)/verdicts$")
_SOURCE = re.compile(r"^/api/papers/(\d+)/source$")
_SUMMARY = re.compile(r"^/api/papers/(\d+)/summary\.txt$")
_EXPORT_MD = re.compile(r"^/api/papers/(\d+)/export\.md$")
_EXPORT_ZIP = re.compile(r"^/api/papers/(\d+)/export\.zip$")
_FIGURE = re.compile(r"^/api/papers/(\d+)/figure\.png$")
_MARKED = re.compile(r"^/api/papers/(\d+)/marked/(\d+)\.png$")
_LEGEND = re.compile(r"^/api/papers/(\d+)/legend$")
_FILE = re.compile(r"^/api/papers/(\d+)/paper\.pdf$")
_STATIC_FILES = {
    "/static/app.css": ("app.css", "text/css; charset=utf-8"),
    "/static/app.js": ("app.js", "application/javascript; charset=utf-8"),
}
MAX_BODY = 64 * 1024
MAX_SOURCE_IMAGE_BYTES = 40 * 1024 * 1024
MAX_RENDER_SIDE = 4096
RENDER_CACHE_BYTES = 64 * 1024 * 1024
PDF_HANDLE_CACHE_SIZE = 6
AUTO_CHECK_SECONDS = 6 * 3600  # how often the server asks whether an automatic index update is due


class _PdfHandleCache:
    """Bounded LRU of open read-only PyMuPDF documents (guarded by `_PYMUPDF_LOCK`)."""

    def __init__(self, max_docs: int = PDF_HANDLE_CACHE_SIZE):
        self._max = max_docs
        self._docs: OrderedDict[tuple[str, int, int], Any] = OrderedDict()

    def get(self, path: str):
        import pymupdf

        st = Path(path).stat()
        key = (path, st.st_mtime_ns, st.st_size)
        doc = self._docs.get(key)
        if doc is not None:
            self._docs.move_to_end(key)
            return doc
        # Evict stale entries for the same path if the file changed on disk
        for old_k in [k for k in self._docs if k[0] == path]:
            old_doc = self._docs.pop(old_k)
            try:
                old_doc.close()
            except Exception:
                pass
        doc = pymupdf.open(path)
        self._docs[key] = doc
        while len(self._docs) > self._max:
            _, evicted = self._docs.popitem(last=False)
            try:
                evicted.close()
            except Exception:
                pass
        return doc

    def close_all(self) -> None:
        while self._docs:
            _, doc = self._docs.popitem(last=False)
            try:
                doc.close()
            except Exception:
                pass


_PDF_CACHE = _PdfHandleCache()


def close_pdf_cache() -> None:
    """Close all cached open PDF handles (called on server shutdown)."""
    with _PYMUPDF_LOCK:
        _PDF_CACHE.close_all()


class _ByteCache:
    """Thread-safe bounded LRU byte cache for rendered PNGs."""

    def __init__(self, max_bytes: int = RENDER_CACHE_BYTES):
        self._max = max_bytes
        self._total = 0
        self._lock = threading.Lock()
        self._data: OrderedDict[tuple, bytes] = OrderedDict()

    def get(self, key: tuple) -> bytes | None:
        with self._lock:
            val = self._data.get(key)
            if val is not None:
                self._data.move_to_end(key)
            return val

    def put(self, key: tuple, val: bytes) -> None:
        if len(val) > self._max // 2:
            return
        with self._lock:
            old = self._data.pop(key, None)
            if old is not None:
                self._total -= len(old)
            self._data[key] = val
            self._total += len(val)
            while self._total > self._max and self._data:
                _, evicted = self._data.popitem(last=False)
                self._total -= len(evicted)


def _finite_box(values: list[float]) -> tuple[float, float, float, float]:
    if len(values) != 4 or not all(math.isfinite(v) for v in values):
        raise ValueError("box requires four finite numbers")
    return (values[0], values[1], values[2], values[3])


def render_page(path: str, page_no: int, highlight: tuple[float, float, float, float] | None, dpi: int = 110,
                clip: tuple[float, float, float, float] | None = None) -> bytes | None:
    """PNG of one PDF page, with an optional rectangle drawn around the evidence; with `clip`,
    only that part of the page, enlarged. Uses a bounded LRU of open PDF handles for read-only
    clip/page renders so multi-pair papers do not reopen large PDFs on every crop request."""
    import pymupdf

    with _PYMUPDF_LOCK:
        if highlight is None:
            pdf = _PDF_CACHE.get(path)
            if not 1 <= page_no <= pdf.page_count:
                return None
            page = pdf[page_no - 1]
            if clip:
                rect = pymupdf.Rect(clip) & page.cropbox
                if rect.is_empty or max(rect.width, rect.height) <= 0:
                    return None
                zoom = min(4.0, max(1.5, 360.0 / max(rect.width, rect.height)))
                max_dim = max(rect.width, rect.height) * zoom
                if max_dim > MAX_RENDER_SIDE:
                    zoom *= MAX_RENDER_SIDE / max_dim
                return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=rect, annots=False).tobytes("png")
            scale = dpi / 72.0
            longest = max(page.rect.width, page.rect.height, 1.0)
            if longest * scale > MAX_RENDER_SIDE:
                scale = MAX_RENDER_SIDE / longest
            return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), annots=True).tobytes("png")
        with pymupdf.open(path) as pdf:
            if not 1 <= page_no <= pdf.page_count:
                return None
            page = pdf[page_no - 1]
            x0, y0, x1, y1 = highlight
            rect = pymupdf.Rect(x0 - 3, y0 - 3, x1 + 3, y1 + 3) & page.cropbox
            if not rect.is_empty:
                shape = page.new_shape()
                shape.draw_rect(rect)
                shape.finish(color=(0.86, 0.15, 0.15), fill=(1.0, 0.85, 0.2), fill_opacity=0.25, width=1.6)
                shape.commit()
            scale = dpi / 72.0
            longest = max(page.rect.width, page.rect.height, 1.0)
            if longest * scale > MAX_RENDER_SIDE:
                scale = MAX_RENDER_SIDE / longest
            return page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), annots=True).tobytes("png")


PAIR_COLOURS = ((0.86, 0.15, 0.15), (0.1, 0.4, 0.9), (0.1, 0.6, 0.2), (0.85, 0.5, 0.0), (0.6, 0.2, 0.75),
                (0.0, 0.6, 0.65))
MAX_MARKS = 40
FIGURE_MARGIN = 14  # points of page around the figure, for its labels


def marked_figure(path: str, page_no: int, marks: list[tuple[int, tuple[float, float, float, float]]],
                  width_px: int = 1400) -> bytes | None:
    """PNG of the figure holding the marked boxes on one PDF page: the images the boxes fall in
    (the whole figure, not only the matched parts), with each box outlined in the colour of its
    pair and numbered. `marks` holds (pair number, box)."""
    import pymupdf

    with _PYMUPDF_LOCK, pymupdf.open(path) as pdf:
        if not 1 <= page_no <= pdf.page_count or not marks:
            return None
        page = pdf[page_no - 1]
        images = [pymupdf.Rect(info["bbox"]) for info in page.get_image_info()]
        region = pymupdf.Rect()
        for _, box in marks:
            r = pymupdf.Rect(box)
            centre = pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
            holders = [im for im in images if centre in im and im.width < page.rect.width * 0.98]
            region |= holders[0] if holders else r + (-60, -60, 60, 60)
        region = (region + (-FIGURE_MARGIN, -FIGURE_MARGIN, FIGURE_MARGIN, FIGURE_MARGIN)) & page.cropbox
        if region.is_empty or region.width <= 0 or region.height <= 0:
            return None
        for n, box in marks:
            colour = PAIR_COLOURS[(n - 1) % len(PAIR_COLOURS)]
            r = pymupdf.Rect(box) + (-1.5, -1.5, 1.5, 1.5)
            page.draw_rect(r, color=colour, width=1.2)
            page.insert_text((r.x0 + 1, r.y0 - 1.5), str(n), fontsize=7, color=colour)
        zoom = min(6.0, max(1.0, width_px / region.width))
        max_dim = max(region.width, region.height) * zoom
        if max_dim > MAX_RENDER_SIDE:
            zoom *= MAX_RENDER_SIDE / max_dim
        return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), clip=region, annots=False).tobytes("png")


def parse_marks(text: str) -> list[tuple[int, tuple[float, float, float, float]]]:
    """Marks from a query value: 'n,x0,y0,x1,y1;n,x0,y0,x1,y1;...'."""
    out = []
    for part in text.split(";")[:MAX_MARKS]:
        values = part.split(",")
        if len(values) != 5:
            raise ValueError("a mark is: pair number, x0, y0, x1, y1")
        n, *box = values
        out.append((int(n), _finite_box([float(v) for v in box])))
    return out


def source_lines(path: str, location: str, context: int = 8) -> dict | None:
    """Lines around file:line in a LaTeX source (file, folder or archive)."""
    from ..parse.latex import _load_files

    m = re.match(r"^(.*):(\d+)$", location)
    if not m:
        return None
    name, line = m.group(1), int(m.group(2))
    for file_name, text in _load_files(Path(path), []):
        if file_name == name:
            lines = text.split("\n")
            lo, hi = max(1, line - context), min(len(lines), line + context)
            return {"file": name, "line": line, "first": lo, "lines": lines[lo - 1 : hi]}
    return None


def source_image(path: str, name: str) -> bytes | None:
    """PNG of an image file (or the first page of a PDF figure) in a LaTeX source or a saved web
    page, or of a single image file, by its name as listed in the source; nothing outside the source's own file list is opened."""
    import tarfile

    import pymupdf

    from ..images import IMAGE_SUFFIXES, open_image
    from ..parse.webpage import PAGE_FILE

    if not name.lower().endswith(IMAGE_SUFFIXES + (".pdf",)):
        return None
    src = Path(path)
    if src.name == PAGE_FILE:  # the images are beside it
        src = src.parent
    data = None
    if src.is_dir():
        root = src.resolve()
        for p in src.rglob("*"):
            if p.is_symlink() or not p.is_file():
                continue
            if p.relative_to(src).as_posix() == name:
                try:
                    if not p.resolve().is_relative_to(root) or p.stat().st_size > MAX_SOURCE_IMAGE_BYTES:
                        return None
                    data = p.read_bytes()
                except OSError:
                    return None
                break
    elif src.name == name and src.suffix.lower() in IMAGE_SUFFIXES:
        if src.is_file() and src.stat().st_size <= MAX_SOURCE_IMAGE_BYTES:
            data = src.read_bytes()
    else:
        import zipfile

        if zipfile.is_zipfile(src):
            try:
                with zipfile.ZipFile(src, "r") as zf:
                    if name in zf.namelist():
                        info = zf.getinfo(name)
                        if info.file_size <= MAX_SOURCE_IMAGE_BYTES:
                            with zf.open(info) as fh:
                                raw = fh.read(MAX_SOURCE_IMAGE_BYTES + 1)
                            if len(raw) <= MAX_SOURCE_IMAGE_BYTES:
                                data = raw
            except (zipfile.BadZipFile, OSError, KeyError):
                return None
        else:
            try:
                with tarfile.open(src, mode="r:*") as tar:
                    member = next((m for m in tar if m.isfile() and m.name == name), None)
                    if member is not None and member.size <= MAX_SOURCE_IMAGE_BYTES:
                        tfh = tar.extractfile(member)
                        if tfh is not None:
                            raw = tfh.read(MAX_SOURCE_IMAGE_BYTES + 1)
                            if len(raw) <= MAX_SOURCE_IMAGE_BYTES:
                                data = raw
            except (tarfile.TarError, OSError):
                return None
    if data is None:
        return None
    try:
        with _PYMUPDF_LOCK:
            if name.lower().endswith(".pdf"):
                with pymupdf.open("pdf", data) as pdf:
                    if pdf.page_count < 1:
                        return None
                    return pdf[0].get_pixmap(dpi=110).tobytes("png")
            pix = open_image(data)
            if pix.width * pix.height > MAX_RENDER_SIDE * MAX_RENDER_SIDE:
                return None
            if pix.alpha:
                pix = pymupdf.Pixmap(pix, 0)
            if pix.colorspace and pix.colorspace.n not in (1, 3):
                pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
            return pix.tobytes("png")
    except Exception as exc:
        _log.debug("source_image decode failed for %s: %s", name, exc)
        return None


def _plan_summary(plan: dict) -> dict:
    return {k: plan[k] for k in ("snapshot_date", "bytes", "records", "loaded_parts")} | {"parts": len(plan["parts"])}


def _handler(store: Store, allowed_hosts: set[str], updater=None, render_cache: _ByteCache | None = None):
    cache = render_cache if render_cache is not None else _ByteCache()

    class Handler(BaseHTTPRequestHandler):
        server_version = "integrity-review"

        def log_message(self, fmt, *args):  # quiet: no request log on the console
            pass

        # Helpers ---------------------------------------------------------------
        def _send(self, status: int, body: bytes, content_type: str, extra: dict | None = None,
                  cache_control: str = "no-store") -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            if content_type == "application/pdf":  # browser's PDF viewer runs under its own rules, but never in cross-origin frames
                self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
            else:
                self.send_header("Content-Security-Policy",
                                 "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                                 "script-src 'self'; frame-ancestors 'none'")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _stream_pdf(self, path: Path) -> None:
            size = path.stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "private, max-age=300")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
            self.send_header("Content-Disposition", "inline")
            self.end_headers()
            with path.open("rb") as fh:
                while chunk := fh.read(65536):
                    self.wfile.write(chunk)

        def _json(self, data, status: int = 200) -> None:
            self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _error(self, status: int, message: str) -> None:
            self._json({"error": message}, status)

        def _host_ok(self) -> bool:
            if (self.headers.get("Host") or "").lower() not in allowed_hosts:
                return False
            # Reject cross-origin browser requests (e.g. external pages probing localhost images/PDFs).
            fetch_site = (self.headers.get("Sec-Fetch-Site") or "").lower()
            if fetch_site and fetch_site not in ("same-origin", "none"):
                return False
            return True

        # Routes ----------------------------------------------------------------
        def do_GET(self):  # noqa: N802 (http.server naming)
            if not self._host_ok():
                return self._error(HTTPStatus.FORBIDDEN, "unexpected Host or cross-origin request")
            url = urllib.parse.urlsplit(self.path)
            query = urllib.parse.parse_qs(url.query)
            path = url.path

            def box(key):
                if key not in query:
                    return None
                parts = [float(v) for v in query[key][0].split(",")[:4]]
                return _finite_box(parts)

            try:
                if path in ("/", "/index.html"):
                    html = resources.files("integrity.review").joinpath("static", "index.html").read_bytes()
                    return self._send(200, html, "text/html; charset=utf-8")
                if path in _STATIC_FILES:
                    fname, ctype = _STATIC_FILES[path]
                    body = resources.files("integrity.review").joinpath("static", fname).read_bytes()
                    return self._send(200, body, ctype, cache_control="private, max-age=300")
                if path == "/api/papers":
                    return self._json(store.papers())
                if path == "/api/calibration":
                    from ..calibrate import calibrate_store

                    return self._json(calibrate_store(store))
                if path == "/api/index":
                    return self._json(updater.info() if updater else {"configured": False})
                if m := _PAPER.match(path):
                    paper = store.paper(int(m.group(1)))
                    return self._json(paper) if paper else self._error(404, "no such paper")
                if m := _PAGE.match(path):
                    found = store.path_of(int(m.group(1)))
                    if not found or found[1] != "pdf" or not Path(found[0]).is_file():
                        return self._error(404, "no PDF for this paper")
                    hl, cl = box("hl"), box("clip")
                    pno = int(m.group(2))
                    mtime = Path(found[0]).stat().st_mtime
                    ckey = ("page", found[0], mtime, pno, hl, cl)
                    png = cache.get(ckey)
                    if png is None:
                        png = render_page(found[0], pno, hl, clip=cl)
                        if png is not None:
                            cache.put(ckey, png)
                    return self._send(200, png, "image/png", cache_control="private, max-age=300") if png else self._error(404, "no such page")
                if m := _MARKED.match(path):
                    found = store.path_of(int(m.group(1)))
                    if not found or found[1] != "pdf" or not Path(found[0]).is_file():
                        return self._error(404, "no PDF for this paper")
                    marks = parse_marks((query.get("m") or [""])[0])
                    pno = int(m.group(2))
                    mtime = Path(found[0]).stat().st_mtime
                    ckey = ("marked", found[0], mtime, pno, tuple(marks))
                    png = cache.get(ckey)
                    if png is None:
                        png = marked_figure(found[0], pno, marks)
                        if png is not None:
                            cache.put(ckey, png)
                    return self._send(200, png, "image/png", cache_control="private, max-age=300") if png else self._error(404, "no such page")
                if m := _LEGEND.match(path):
                    from ..images.captions import figure_legend

                    found = store.path_of(int(m.group(1)))
                    if not found or not Path(found[0]).exists():
                        return self._error(404, "no such paper")
                    page = int((query.get("page") or ["0"])[0]) or None
                    bbox = box("bbox") if "bbox" in query else None
                    label = (query.get("label") or [""])[0] or None
                    if found[1] == "webpage":
                        caption = page_caption(Path(found[0]), (query.get("source") or [""])[0])
                        return self._json(caption) if caption else self._error(404, "no caption found")
                    with _PYMUPDF_LOCK:
                        legend = figure_legend(found[0], found[1], page, bbox, label)
                    return self._json(legend) if legend else self._error(404, "no legend found")
                if m := _FILE.match(path):
                    found = store.path_of(int(m.group(1)))
                    if not found or found[1] != "pdf" or not Path(found[0]).is_file():
                        return self._error(404, "no PDF for this paper")
                    return self._stream_pdf(Path(found[0]))
                if m := _FIGURE.match(path):
                    found = store.path_of(int(m.group(1)))
                    if not found or found[1] not in IMAGE_FILE_FORMATS:
                        return self._error(404, "no separate image files for this paper")
                    name = (query.get("name") or [""])[0]
                    mtime = Path(found[0]).stat().st_mtime if Path(found[0]).exists() else 0.0
                    ckey = ("fig", found[0], mtime, name)
                    png = cache.get(ckey)
                    if png is None:
                        png = source_image(found[0], name)
                        if png is not None:
                            cache.put(ckey, png)
                    return self._send(200, png, "image/png", cache_control="private, max-age=300") if png else self._error(404, "image not found")
                if m := _SOURCE.match(path):
                    found = store.path_of(int(m.group(1)))
                    loc = (query.get("loc") or [""])[0]
                    if not found or found[1] != "latex":
                        return self._error(404, "no LaTeX source for this paper")
                    lines = source_lines(found[0], loc)
                    return self._json(lines) if lines else self._error(404, "location not found")
                if m := _SUMMARY.match(path):
                    paper = store.paper(int(m.group(1)))
                    if not paper:
                        return self._error(404, "no such paper")
                    body = summary_text(paper).encode("utf-8")
                    return self._send(200, body, "text/plain; charset=utf-8",
                                      {"Content-Disposition": f'attachment; filename="paper-{paper["id"]}-summary.txt"'})
                if m := _EXPORT_MD.match(path):
                    paper = store.paper(int(m.group(1)))
                    if not paper:
                        return self._error(404, "no such paper")
                    body = export_markdown(paper).encode("utf-8")
                    return self._send(200, body, "text/markdown; charset=utf-8",
                                      {"Content-Disposition": f'attachment; filename="paper-{paper["id"]}-evidence.md"'})
                if m := _EXPORT_ZIP.match(path):
                    paper = store.paper(int(m.group(1)))
                    if not paper:
                        return self._error(404, "no such paper")
                    body = export_bundle(paper)
                    return self._send(200, body, "application/zip",
                                      {"Content-Disposition": f'attachment; filename="paper-{paper["id"]}-evidence.zip"'})
                return self._error(404, "not found")
            except ValueError as exc:
                return self._error(400, str(exc))
            except OSError as exc:
                _log.debug("review server OSError on %s: %s", path, exc)
                return self._error(500, "could not read paper file")

        def do_POST(self):  # noqa: N802
            if not self._host_ok():
                return self._error(HTTPStatus.FORBIDDEN, "unexpected Host or cross-origin request")
            if self.headers.get("X-Integrity-Review") != "1" or not (self.headers.get("Content-Type") or "").startswith("application/json"):
                return self._error(HTTPStatus.FORBIDDEN, "missing review header")
            path = urllib.parse.urlsplit(self.path).path
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._error(400, "invalid Content-Length")
            if length < 0:
                return self._error(400, "invalid Content-Length")
            if length > MAX_BODY:
                return self._error(413, "request too large")
            if path.startswith("/api/index/"):
                return self._index_action(path, length)
            m = _VERDICT.match(path)
            if not m:
                return self._error(404, "not found")
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
                paper_id = int(m.group(1))
                if not store.exists(paper_id):
                    return self._error(404, "no such paper")
                store.set_verdict(paper_id, str(data["key"]), data.get("verdict"), str(data.get("note") or ""))
            except (ValueError, KeyError, TypeError) as exc:
                return self._error(400, f"bad request: {exc}")
            return self._json({"ok": True, "paper": store.paper_summary(paper_id)})

        def _index_action(self, path: str, length: int) -> None:
            if updater is None:
                return self._error(404, "no reference index configured")
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                return self._error(400, "bad request")
            action = path.rsplit("/", 1)[1]
            if action == "check":
                try:
                    return self._json(_plan_summary(updater.plan()))
                except (OSError, ValueError) as exc:
                    return self._error(502, f"could not read the snapshot manifest: {exc}")
            if action == "update":
                return self._json({"started": updater.start(), **updater.info()})
            if action == "stop":
                updater.stop()
                return self._json(updater.info())
            if action == "settings" and isinstance(data.get("auto_update"), bool):
                updater.set_auto_update(data["auto_update"])
                return self._json(updater.info())
            return self._error(404, "not found")

    return Handler


class ReviewServer:
    """`updater` (an IndexUpdater) adds the reference-index panel: status, update and stop
    buttons, and automatic weekly updates when the user turns them on."""

    def __init__(self, store: Store, port: int = 8765, host: str = "127.0.0.1", updater=None):
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("the review server only listens on this computer")
        self.store = store
        self.updater = updater
        self._cache = _ByteCache()
        self.httpd = ThreadingHTTPServer((host, port), _handler(store, set(), render_cache=self._cache))
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/"
        allowed = {f"127.0.0.1:{self.port}", f"localhost:{self.port}", f"[::1]:{self.port}"}
        self.httpd.RequestHandlerClass = _handler(store, allowed, updater, self._cache)
        self._thread: threading.Thread | None = None
        self._closing = threading.Event()
        self._auto: threading.Thread | None = None
        if updater is not None:
            self._auto = threading.Thread(target=self._auto_loop, name="index-auto-update", daemon=True)
            self._auto.start()

    def _auto_loop(self) -> None:
        while not self._closing.is_set():
            try:
                self.updater.auto_update()
            except Exception as exc:  # never let a failed check stop the review screen
                _log.debug("index auto_update check failed: %s", exc)
            self._closing.wait(AUTO_CHECK_SECONDS)

    def serve_forever(self) -> None:
        self.httpd.serve_forever()

    def start(self) -> None:
        """Serve in a background thread (for tests and embedding)."""
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._closing.set()
        if self.updater is not None and self.updater.running:
            self.updater.stop()
            self.updater.join(timeout=5.0)
        self.httpd.shutdown()
        self.httpd.server_close()
        close_pdf_cache()
