# SPDX-License-Identifier: AGPL-3.0-or-later
"""Images of a paper: extraction from PDFs and LaTeX sources, grey-level copies for comparison."""
from __future__ import annotations

import importlib
import logging
import re
from typing import Any

import numpy as np
import pymupdf

from ..model import Figure
from .ops import correlation

_log = logging.getLogger(__name__)

_cv2: Any
try:
    _cv2 = importlib.import_module("cv2")
    _cv2.setNumThreads(1)
except ImportError:
    _cv2 = None

GRAY_SIDE = 1600  # longer side of the grey-level copy kept for comparisons (blot strips need detail)
SMALL_SIDE = 768  # used instead once the copies of a paper exceed GRAY_BUDGET pixels
GRAY_BUDGET = 150_000_000
MIN_SIDE = 64  # smaller images (icons, bullets, logos) are left out
MAX_PIXELS = 60_000_000  # larger images are not decoded
MAX_IMAGE_BYTES = 40 * 1024 * 1024
MAX_TOTAL_BYTES = 300 * 1024 * 1024
MAX_FIGURES = 400
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".jfif", ".jp2", ".tif", ".tiff", ".bmp", ".gif", ".webp")


def resize(arr: np.ndarray, height: int, width: int) -> np.ndarray:
    """Area-average resize (reduction only; enlarging repeats pixels)."""
    arr = np.asarray(arr, dtype=np.float32)
    h, w = arr.shape
    rows = np.minimum((np.arange(height) * h) // height, h - 1)
    cols = np.minimum((np.arange(width) * w) // width, w - 1)
    if h >= height:
        summed = np.add.reduceat(arr, rows, axis=0)
        counts = np.diff(np.append(rows, h))[:, None]
        arr = summed / counts
    else:
        arr = arr[rows]
    if w >= width:
        summed = np.add.reduceat(arr, cols, axis=1)
        counts = np.diff(np.append(cols, w))[None, :]
        arr = summed / counts
    else:
        arr = arr[:, cols]
    return arr


def _shrink_factor(width: int, height: int, side: int) -> int:
    longest = max(width, height)
    k = 0
    while (longest >> k) > 2 * side:
        k += 1
    return k


def gray_from_pixmap(pix: "pymupdf.Pixmap", side: int = GRAY_SIDE) -> np.ndarray | None:
    """Grey levels as the image appears on a white page: transparent parts become white."""
    if pix.colorspace is None or pix.width * pix.height > MAX_PIXELS:
        return None
    k = _shrink_factor(pix.width, pix.height, side)
    if k > 0:
        pix = pymupdf.Pixmap(pix)
        pix.shrink(k)
    if pix.colorspace.n != 1:
        pix = pymupdf.Pixmap(pymupdf.csGRAY, pix)
    arr: np.ndarray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.alpha:
        alpha = arr[:, :, -1].astype(np.float32) / 255.0
        arr = arr[:, :, 0] * alpha + 255.0 * (1.0 - alpha)
    else:
        arr = arr[:, :, 0]
    scale = side / max(arr.shape)
    if scale < 1:
        nh, nw = max(1, round(arr.shape[0] * scale)), max(1, round(arr.shape[1] * scale))
        if _cv2 is not None:
            arr = _cv2.resize(np.asarray(arr, dtype=np.float32), (nw, nh), interpolation=_cv2.INTER_AREA)
        else:
            arr = resize(arr, nh, nw)
    return np.asarray(arr, dtype=np.uint8)


COLOR_SIDE = 384  # small colour copy: tells a single stain or channel from a merged view


def color_from_pixmap(pix: "pymupdf.Pixmap", side: int = COLOR_SIDE) -> np.ndarray | None:
    """A small RGB copy as the image appears on a white page; None for grey images."""
    if pix.colorspace is None or pix.colorspace.n < 3 or pix.width * pix.height > MAX_PIXELS:
        return None
    k = _shrink_factor(pix.width, pix.height, side)
    if k > 0:
        pix = pymupdf.Pixmap(pix)
        pix.shrink(k)
    if pix.colorspace.n != 3:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).astype(np.float32)
    rgb: np.ndarray = arr[:, :, :3]
    if pix.alpha:
        alpha = arr[:, :, -1:] / 255.0
        rgb = rgb * alpha + 255.0 * (1.0 - alpha)
    scale = side / max(rgb.shape[:2])
    if scale < 1:
        h, w = max(1, round(rgb.shape[0] * scale)), max(1, round(rgb.shape[1] * scale))
        if _cv2 is not None:
            rgb = _cv2.resize(rgb, (w, h), interpolation=_cv2.INTER_AREA)
        else:
            rgb = np.stack([resize(rgb[:, :, c], h, w) for c in range(3)], axis=2)
    return np.asarray(rgb, dtype=np.uint8)


def gray_and_color_from_pixmap(
    pix: "pymupdf.Pixmap", gray_side: int = GRAY_SIDE, color_side: int = COLOR_SIDE,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Extract both grey-level and small RGB copies from a Pixmap in a single pass.

    Avoids redundant full-resolution Pixmap copies, PyMuPDF subsampling, and double CMYK/RGB
    conversions when OpenCV is available.
    """
    if pix.colorspace is None or pix.width * pix.height > MAX_PIXELS:
        return None, None
    if _cv2 is not None and not pix.alpha:
        n = pix.colorspace.n
        h, w = pix.height, pix.width
        scale_g = gray_side / max(h, w)
        nh, nw = (max(1, round(h * scale_g)), max(1, round(w * scale_g))) if scale_g < 1 else (h, w)
        if n == 1:
            raw_g = np.frombuffer(pix.samples, dtype=np.uint8).reshape(h, w)
            gray = _cv2.resize(raw_g, (nw, nh), interpolation=_cv2.INTER_AREA) if scale_g < 1 else raw_g.copy()
            return np.asarray(gray, dtype=np.uint8), None
        if n == 3:
            raw_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(h, w, 3)
            rgb_s = _cv2.resize(raw_rgb, (nw, nh), interpolation=_cv2.INTER_AREA) if scale_g < 1 else raw_rgb
            # Use PyMuPDF's gamma-aware ICC csGRAY on the already-shrunk RGB image so pure fluorescence
            # channels keep their exact luminance and recall.
            rgb_pix = pymupdf.Pixmap(pymupdf.csRGB, nw, nh, np.ascontiguousarray(rgb_s).tobytes(), False)
            gray_pix = pymupdf.Pixmap(pymupdf.csGRAY, rgb_pix)
            gray = np.frombuffer(gray_pix.samples, dtype=np.uint8).reshape(nh, nw).copy()
            scale_c = color_side / max(nh, nw)
            if scale_c < 1:
                ch, cw = max(1, round(nh * scale_c)), max(1, round(nw * scale_c))
                color = _cv2.resize(rgb_s, (cw, ch), interpolation=_cv2.INTER_AREA)
            else:
                color = rgb_s.copy()
            return gray, np.asarray(color, dtype=np.uint8)
        if n == 4:
            # Downsample 4-channel CMYK once in C++ SIMD, then run exact PyMuPDF CMYK->RGB & csGRAY once on the smaller array
            raw_cmyk = np.frombuffer(pix.samples, dtype=np.uint8).reshape(h, w, 4)
            cmyk_s = _cv2.resize(raw_cmyk, (nw, nh), interpolation=_cv2.INTER_AREA) if scale_g < 1 else raw_cmyk
            small_cmyk = pymupdf.Pixmap(pymupdf.csCMYK, nw, nh, np.ascontiguousarray(cmyk_s).tobytes(), False)
            rgb_pix = pymupdf.Pixmap(pymupdf.csRGB, small_cmyk)
            gray_pix = pymupdf.Pixmap(pymupdf.csGRAY, rgb_pix)
            gray = np.frombuffer(gray_pix.samples, dtype=np.uint8).reshape(nh, nw).copy()
            rgb_s = np.frombuffer(rgb_pix.samples, dtype=np.uint8).reshape(nh, nw, 3)
            scale_c = color_side / max(nh, nw)
            if scale_c < 1:
                ch, cw = max(1, round(nh * scale_c)), max(1, round(nw * scale_c))
                color = _cv2.resize(rgb_s, (cw, ch), interpolation=_cv2.INTER_AREA)
            else:
                color = rgb_s.copy()
            return gray, np.asarray(color, dtype=np.uint8)
    return gray_from_pixmap(pix, gray_side), color_from_pixmap(pix, color_side)


class _Budget:
    def __init__(self):
        self.bytes = 0
        self.count = 0
        self.pixels = 0

    def side(self) -> int:
        return GRAY_SIDE if self.pixels < GRAY_BUDGET else SMALL_SIDE

    def gray(self, pix) -> np.ndarray | None:
        arr = gray_from_pixmap(pix, self.side())
        if arr is not None:
            self.pixels += arr.size
        return arr

    def gray_and_color(self, pix) -> tuple[np.ndarray | None, np.ndarray | None]:
        gray, color = gray_and_color_from_pixmap(pix, self.side(), COLOR_SIDE)
        if gray is not None:
            self.pixels += gray.size
        return gray, color

    def take(self, size: int) -> bool:
        if size > MAX_IMAGE_BYTES or self.bytes + size > MAX_TOTAL_BYTES or self.count >= MAX_FIGURES:
            return False
        self.bytes += size
        self.count += 1
        return True


def displayed(gray: np.ndarray, transform) -> np.ndarray:
    """The image as drawn on the page: PDFs can draw an image mirrored or turned."""
    a, b, c, d = transform[:4]
    if abs(a) >= abs(b):  # image columns run across the page
        out = gray[:, ::-1] if a < 0 else gray
        return out[::-1] if d < 0 else out
    out = gray.swapaxes(0, 1)  # image columns run down the page (colour copies keep their channels)
    out = out[::-1] if b < 0 else out
    return out[:, ::-1] if c < 0 else out


VISIBLE_DPI = 50
_MIN_VISIBLE_CORRELATION = 0.3


def _visible(page_gray: np.ndarray, box, gray: np.ndarray) -> bool:
    """Whether the image shows where it is drawn: clipping, covering shapes and soft masks
    can hide it. Small or uniform images are taken as visible."""
    s = VISIBLE_DPI / 72
    x0, y0, x1, y1 = (int(round(v * s)) for v in box)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(page_gray.shape[1], x1), min(page_gray.shape[0], y1)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return x1 > x0 and y1 > y0
    shown = page_gray[y0:y1, x0:x1].astype(np.float32)
    expected = resize(gray, y1 - y0, x1 - x0)
    if expected.std() < 4:
        return True
    return correlation(shown, expected) >= _MIN_VISIBLE_CORRELATION


_RAW_KINDS = {"DCTDecode": "jpeg", "JPXDecode": "jpx"}  # filters whose stream is the original image file


_MATTE = re.compile(r"/Matte\s*\[([^\]]*)\]")


def _with_mask(pdf: "pymupdf.Document", xref: int, smask: int) -> "pymupdf.Pixmap":
    """The image as it appears on a white page through its soft mask: masked-out parts would
    otherwise be read as black. A /Matte entry means the colours were premultiplied.
    Preserves RGB for colour images so downstream colour-channel checks still work."""
    pix = pymupdf.Pixmap(pdf, xref)
    if not smask or pix.colorspace is None or pix.width * pix.height > MAX_PIXELS:
        return pix
    try:
        if pix.alpha:  # PyMuPDF may attach an alpha channel that does not follow the mask
            pix = pymupdf.Pixmap(pix, 0)
        mask = pymupdf.Pixmap(pdf, smask)
        if (mask.width, mask.height) != (pix.width, pix.height) or mask.n != 1:
            return pix
        is_colour = pix.colorspace.n >= 3
        if is_colour and pix.colorspace.n != 3:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        elif not is_colour and pix.colorspace.n != 1:
            pix = pymupdf.Pixmap(pymupdf.csGRAY, pix)
        channels = 3 if is_colour else 1
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, channels).astype(np.float32)
        alpha = np.frombuffer(mask.samples, dtype=np.uint8).reshape(mask.height, mask.width, 1) / np.float32(255)
        matte = _MATTE.search(pdf.xref_object(smask, compressed=True))
        if matte:
            values = [float(v) for v in matte.group(1).split()] or [0.0]
            m: np.ndarray | float
            if is_colour and len(values) == 3:
                m = np.array(values, dtype=np.float32).reshape(1, 1, 3) * 255.0
            elif is_colour and len(values) == 4:
                cy, mg, yl, bk = values
                m = np.array([(1 - cy) * (1 - bk), (1 - mg) * (1 - bk), (1 - yl) * (1 - bk)],
                             dtype=np.float32).reshape(1, 1, 3) * 255.0
            else:
                m = 255.0 * (sum(values) / len(values))
            out = img - m * (1 - alpha) + 255.0 * (1 - alpha)
        else:
            out = img * alpha + 255.0 * (1 - alpha)
        out = np.clip(out, 0, 255).astype(np.uint8)
        cs = pymupdf.csRGB if is_colour else pymupdf.csGRAY
        return pymupdf.Pixmap(cs, pix.width, pix.height, out.tobytes(), False)
    except Exception as exc:
        _log.debug("soft mask compositing failed for xref %s: %s", xref, exc)
        return pix


MAX_XMP_BYTES = 2 * 1024 * 1024


def _metadata_record(pdf: "pymupdf.Document", xref: int) -> bytes:
    """The XMP record a PDF attaches to an image object. Publishers' tools often keep the metadata
    of a placed picture here and leave none in the image file itself."""
    try:
        kind, value = pdf.xref_get_key(xref, "Metadata")
        data = pdf.xref_stream(int(value.split()[0])) if kind == "xref" else None
    except Exception as exc:
        _log.debug("metadata record of xref %s could not be read: %s", xref, exc)
        return b""
    return data if data and len(data) <= MAX_XMP_BYTES else b""


def pdf_figures(pdf: Any, source: str | None = None, budget: _Budget | None = None,
                warnings: list[str] | None = None, origin: str | bytes | None = None) -> list[Figure]:
    """Every image used in the PDF once, with the pages that use it. Where and whether it is
    visibly drawn is worked out later, only for images that matter (`locate`)."""
    budget = budget or _Budget()
    pages: dict[int, list[int]] = {}
    infos: dict[int, tuple] = {}
    for pno, page in enumerate(pdf, start=1):
        try:
            for info in page.get_images(full=True):
                infos.setdefault(info[0], info)
                if pno not in pages.setdefault(info[0], []):
                    pages[info[0]].append(pno)
        except Exception as exc:
            if warnings is not None:
                warnings.append(f"page {pno}: images could not be listed ({exc})")
    out = []
    for xref, info in infos.items():
        width, height, kind = info[2], info[3], _RAW_KINDS.get(info[8].split()[-1] if info[8] else "", "")
        if min(width, height) < MIN_SIDE or width * height > MAX_PIXELS:
            continue
        try:
            data = pdf.xref_stream_raw(xref) if kind else b""
        except Exception as exc:
            _log.debug("xref_stream_raw failed for xref %s: %s", xref, exc)
            data = b""
        charge = len(data) if data else min(MAX_IMAGE_BYTES, max(1, width * height // 2))
        if not budget.take(charge):
            if warnings is not None:
                warnings.append("some images were not analysed: size limit reached")
            break
        gray = color = None
        try:
            pix = _with_mask(pdf, xref, info[1])
            gray, color = budget.gray_and_color(pix)
        except Exception as exc:
            _log.debug("failed to decode PDF image xref %s: %s", xref, exc)
        out.append(Figure(data=data, ext=kind or "pdf-image", width=width, height=height, source=source,
                          gray=gray, color=color, pages=pages[xref], ref=xref, origin=origin, mask_ref=info[1] or None,
                          xmp=_metadata_record(pdf, xref)))
    return out


def full_gray(fig: Figure) -> np.ndarray | None:
    """The image's grey levels at full resolution, turned as it appears on the page (as the grey
    copy is after `locate`). None when it cannot be decoded or the grey copy is already full size."""
    if fig.gray is None:
        return None
    h, w = fig.gray.shape
    if fig.width and fig.height and max(fig.width, fig.height) <= 1.05 * max(h, w):
        return None
    try:
        if fig.ref is not None and fig.origin is not None:
            origin = fig.origin
            with (pymupdf.open(origin) if isinstance(origin, str) else pymupdf.open("pdf", origin)) as pdf:
                pix = _with_mask(pdf, fig.ref, fig.mask_ref or 0)
                arr = gray_from_pixmap(pix, max(pix.width, pix.height))
        elif fig.data and fig.ext != "pdf-image":
            pix = pymupdf.Pixmap(fig.data)
            arr = gray_from_pixmap(pix, max(pix.width, pix.height))
        else:
            return None
    except Exception as exc:
        _log.debug("full_gray failed: %s", exc)
        return None
    if arr is None:
        return None
    if fig.turn is not None:
        arr = np.ascontiguousarray(displayed(arr, fig.turn))
    if arr.shape[1] <= 1.05 * w or abs(arr.shape[0] / arr.shape[1] - h / w) > 0.05 * h / w:
        return None
    return arr


def full_grays(figures: list[Figure]) -> dict[int, np.ndarray | None]:
    """Batch version of `full_gray`: opens each PDF origin once instead of once per figure."""
    out: dict[int, np.ndarray | None] = {}
    by_origin: dict[int, tuple[Any, list[Figure]]] = {}
    for fig in figures:
        if fig.gray is None:
            out[id(fig)] = None
            continue
        h, w = fig.gray.shape
        if fig.width and fig.height and max(fig.width, fig.height) <= 1.05 * max(h, w):
            out[id(fig)] = None
            continue
        if fig.ref is not None and fig.origin is not None:
            by_origin.setdefault(id(fig.origin), (fig.origin, []))[1].append(fig)
        else:
            out[id(fig)] = full_gray(fig)
    for origin, figs in by_origin.values():
        try:
            pdf = pymupdf.open(origin) if isinstance(origin, str) else pymupdf.open("pdf", origin)
        except Exception:
            for fig in figs:
                out[id(fig)] = None
            continue
        with pdf:
            for fig in figs:
                if fig.ref is None or fig.gray is None:
                    out[id(fig)] = None
                    continue
                h, w = fig.gray.shape
                try:
                    pix = _with_mask(pdf, fig.ref, fig.mask_ref or 0)
                    arr = gray_from_pixmap(pix, max(pix.width, pix.height))
                except Exception:
                    out[id(fig)] = None
                    continue
                if arr is None:
                    out[id(fig)] = None
                    continue
                if fig.turn is not None:
                    arr = np.ascontiguousarray(displayed(arr, fig.turn))
                if arr.shape[1] <= 1.05 * w or abs(arr.shape[0] / arr.shape[1] - h / w) > 0.05 * h / w:
                    out[id(fig)] = None
                else:
                    out[id(fig)] = arr
    return out


def locate(figures: list[Figure]) -> None:
    """Find where each PDF image is drawn, whether it is visible there, and turn its grey-level
    copy as it appears on the page. Done once per image; cheap for a few images, slow for many."""
    pending: dict[int, tuple] = {}
    for fig in figures:
        if not fig.located and fig.ref is not None and fig.origin is not None:
            pending.setdefault(id(fig.origin), (fig.origin, []))[1].append(fig)
    for origin, figs in pending.values():
        try:
            pdf = pymupdf.open(origin) if isinstance(origin, str) else pymupdf.open("pdf", origin)
        except Exception:
            continue
        with pdf:
            renders: dict[int, np.ndarray] = {}
            page_infos: dict[int, dict[int, list[tuple[tuple[float, float, float, float], tuple[float, float, float, float]]]]] = {}

            def page_gray(pno: int) -> np.ndarray:
                if pno not in renders:
                    pix = pdf[pno - 1].get_pixmap(dpi=VISIBLE_DPI, colorspace=pymupdf.csGRAY, annots=False)
                    renders[pno] = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
                return renders[pno]

            def page_rects_by_xref(pno: int) -> dict[int, list[tuple[tuple[float, float, float, float], tuple[float, float, float, float]]]]:
                if pno not in page_infos:
                    page = pdf[pno - 1]
                    # Fast path: `get_image_info(xrefs=False)` skips decoding & MD5-hashing every
                    # embedded image (~40x faster on large wet-lab PDFs). Match back to xref via
                    # `(width, height, bpc, has_mask)` whenever signatures on this page are unique;
                    # fall back to `xrefs=True` only on pages with ambiguous identical-dimension xrefs.
                    sig_to_xref: dict[tuple[int, int, int, bool], int | None] = {}
                    for img_info in page.get_images(full=True):
                        xr = int(img_info[0])
                        sig = (int(img_info[2]), int(img_info[3]), int(img_info[4]), bool(img_info[1]))
                        if sig not in sig_to_xref:
                            sig_to_xref[sig] = xr
                        elif sig_to_xref[sig] != xr:
                            sig_to_xref[sig] = None  # ambiguous on this page
                    fast_ok = True
                    mapping: dict[int, list[tuple[tuple[float, float, float, float], tuple[float, float, float, float]]]] = {}
                    for inf in page.get_image_info(xrefs=False):
                        sig = (int(inf["width"]), int(inf["height"]), int(inf["bpc"]), bool(inf.get("has-mask")))
                        xr_opt = sig_to_xref.get(sig)
                        if xr_opt is None:
                            fast_ok = False
                            break
                        r = inf["bbox"]
                        m = inf["transform"]
                        box = (round(float(r[0]), 1), round(float(r[1]), 1),
                               round(float(r[2]), 1), round(float(r[3]), 1))
                        mapping.setdefault(xr_opt, []).append((box, (float(m[0]), float(m[1]), float(m[2]), float(m[3]))))
                    if not fast_ok:
                        mapping = {}
                        for inf in page.get_image_info(xrefs=True):
                            xr_val = inf.get("xref")
                            if not xr_val:
                                continue
                            r = inf["bbox"]
                            m = inf["transform"]
                            box = (round(float(r[0]), 1), round(float(r[1]), 1),
                                   round(float(r[2]), 1), round(float(r[3]), 1))
                            mapping.setdefault(int(xr_val), []).append((box, (float(m[0]), float(m[1]), float(m[2]), float(m[3]))))
                    page_infos[pno] = mapping
                return page_infos[pno]

            for fig in figs:
                shown: list[tuple[int, tuple[float, float, float, float]]] = []
                hidden: list[tuple[int, tuple[float, float, float, float]]] = []
                turn = None
                for pno in fig.pages:
                    page = pdf[pno - 1]
                    try:
                        rects = page_rects_by_xref(pno).get(int(fig.ref), ())
                    except Exception:
                        continue
                    for box, transform in rects:
                        visible = True
                        if fig.gray is not None and not page.rotation:
                            try:
                                visible = _visible(page_gray(pno), box, displayed(fig.gray, transform))
                            except Exception:
                                pass
                        (shown if visible else hidden).append((pno, box))
                        if visible and turn is None:
                            turn = transform
                fig.placements, fig.hidden_placements, fig.located = shown, hidden, True
                fig.turn = turn
                if fig.gray is not None and turn is not None:
                    fig.gray = np.ascontiguousarray(displayed(fig.gray, turn))
                if fig.color is not None and turn is not None:
                    fig.color = np.ascontiguousarray(displayed(fig.color, turn))

def _image_dims(data: bytes) -> tuple[int, int] | None:
    """Quick header-only dimension peek for PNG/GIF/BMP to reject decompression bombs before decoding."""
    import struct

    try:
        if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
            return struct.unpack(">II", data[16:24])
        if data[:6] in (b"GIF87a", b"GIF89a") and len(data) >= 10:
            return struct.unpack("<HH", data[6:10])
        if data[:2] == b"BM" and len(data) >= 26:
            w, h = struct.unpack("<ii", data[18:26])
            return abs(w), abs(h)
    except struct.error:
        return None
    return None


def open_image(data: bytes) -> "pymupdf.Pixmap":
    """An image file decoded; WebP through OpenCV, since MuPDF may not read it."""
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and _cv2 is not None:
        bgr = _cv2.imdecode(np.frombuffer(data, np.uint8), _cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("unreadable WebP image")
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        return pymupdf.Pixmap(pymupdf.csRGB, rgb.shape[1], rgb.shape[0], rgb.tobytes(), False)
    return pymupdf.Pixmap(data)


def file_figures(name: str, data: bytes, budget: _Budget, warnings: list[str]) -> list[Figure]:
    """An image file from a LaTeX source; a PDF figure gives the images drawn in it."""
    lower = name.lower()
    if lower.endswith(".pdf"):
        try:
            with pymupdf.open("pdf", data) as pdf:
                return pdf_figures(pdf, source=name, budget=budget, warnings=warnings, origin=data)
        except Exception as exc:
            _log.debug("failed to open PDF figure %s: %s", name, exc)
            return []
    if len(data) > MAX_IMAGE_BYTES:
        return []
    dims = _image_dims(data)
    if dims is not None and (min(dims) < MIN_SIDE or dims[0] * dims[1] > MAX_PIXELS):
        return []
    try:
        pix = open_image(data)
    except Exception as exc:
        _log.debug("failed to decode image figure %s: %s", name, exc)
        return []
    width, height = pix.width, pix.height  # the file's own size, whatever the analysis copies are reduced to
    if min(width, height) < MIN_SIDE or width * height > MAX_PIXELS or not budget.take(len(data)):
        return []
    gray = color = None
    try:
        gray = budget.gray(pix)
        color = color_from_pixmap(pix)
    except Exception as exc:
        _log.debug("failed to convert image figure %s: %s", name, exc)
    return [Figure(data=data, ext=lower.rsplit(".", 1)[-1], width=width, height=height,
                   source=name, gray=gray, color=color, located=True)]
