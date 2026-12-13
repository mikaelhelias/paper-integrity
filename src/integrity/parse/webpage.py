# SPDX-License-Identifier: AGPL-3.0-or-later
"""A web page saved by the web harvester (`page.json` beside its image files), and loose images."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np

from ..model import Block, Document, Figure

MARKER = "integrity_page"  # key that identifies a saved page
PAGE_FILE = "page.json"
MAX_PAGE_BYTES = 5 * 1024 * 1024


def is_page(path: Path, head: bytes) -> bool:
    return path.suffix.lower() == ".json" and head.lstrip()[:1] == b"{" and MARKER.encode() in head


def is_image(head: bytes) -> bool:
    return (head.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n", b"GIF87a", b"GIF89a", b"II*\x00", b"MM\x00*"))
            or (head[:4] == b"RIFF" and head[8:12] == b"WEBP"))


SAME_SHAPE = 0.03  # difference in width-to-height ratio (logarithm) between two copies of one picture
SAME_PICTURE = 0.98  # correlation of the two, and ...
SAME_DETAIL = 0.8  # ... of what is left of them without their broad shapes: look-alike blots differ there


def _one_picture(a: np.ndarray, b: np.ndarray) -> bool:
    """Two copies of one whole picture, at the same or another size."""
    from ..images import resize
    from ..images.ops import box_blur3, correlation

    if abs(np.log((a.shape[0] / a.shape[1]) / (b.shape[0] / b.shape[1]))) > SAME_SHAPE:
        return False
    small = a if a.size <= b.size else b
    s = min(1.0, 256 / max(small.shape))
    h, w = max(8, round(small.shape[0] * s)), max(8, round(small.shape[1] * s))
    x, y = (box_blur3(resize(v.astype(np.float32), h, w)) for v in (a, b))
    if correlation(x, y) < SAME_PICTURE:
        return False
    fine = [v - box_blur3(box_blur3(box_blur3(v))) for v in (x, y)]
    return correlation(*fine) >= SAME_DETAIL


def _product_codes(text: str) -> set[str]:
    """Words that hold digits, such as catalogue numbers."""
    return {w.lower() for w in re.findall(r"[A-Za-z0-9]{5,}", text) if any(c.isdigit() for c in w)}


def _shown_before(image: dict[str, Any], figure: Figure, earlier: list[tuple[dict[str, Any], Figure]]) -> int | None:
    """Which earlier image of the page this one is another copy of: a thumbnail beside its large
    version, or a second export. Only under the same file name, or the same caption and the same
    product number in caption and both file names. One picture under two captions, or in the files
    of two products, stands for two results and is compared like any other."""
    def names(i: dict[str, Any]) -> tuple[str, str]:
        return (re.sub(r"^.*/", "", urlsplit(str(i.get("url") or "")).path), str(i.get("caption") or "").strip())

    file, caption = names(image)
    for n, (other, other_figure) in enumerate(earlier):
        other_file, other_caption = names(other)
        if caption and other_caption and caption != other_caption:
            continue
        same_file = len(file) >= 12 and file == other_file and any(c.isdigit() for c in file)  # not "image.jpg"
        same_product = caption == other_caption and _product_codes(caption) & _product_codes(file) & _product_codes(other_file)
        if (same_file or same_product) and _one_picture(figure.gray, other_figure.gray):
            return n
    return None


def parse_page(path: Path, *, need_images: bool = True) -> Document:
    from ..images import _Budget, file_figures
    from ..images.product_photo import is_product_photo

    if path.stat().st_size > MAX_PAGE_BYTES:
        raise ValueError("page file too large")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or MARKER not in data:
        raise ValueError("not a saved page")
    doc = Document(path=str(path), format="webpage", title=str(data.get("title") or "") or None)
    doc.metadata = {"url": str(data.get("url") or ""), "site": str(data.get("site") or ""),
                    "assays": {str(i.get("file")): str(i.get("assay") or "") for i in data.get("images") or []}}
    root = path.resolve().parent
    budget = _Budget()
    kept: list[tuple[dict[str, Any], Figure]] = []
    for image in data.get("images") or []:
        name = str(image.get("file") or "")
        file = (root / name).resolve()
        if not name or not file.is_relative_to(root) or not file.is_file():
            doc.warnings.append(f"{name or 'image'}: file missing")
            continue
        caption = str(image.get("caption") or "").strip()
        if caption:
            doc.blocks.append(Block(text=caption, section="body", source=name))
        if need_images:
            figures = file_figures(name, file.read_bytes(), budget, doc.warnings)
            if not figures:
                doc.warnings.append(f"{name}: too small or not readable as an image")
            if len(figures) == 1 and figures[0].gray is not None:
                new = figures[0]
                if is_product_photo(new.gray):
                    doc.warnings.append(f"{name}: left out, a photo of the product")
                    continue
                n = _shown_before(image, new, kept)
                if n is not None:
                    old = kept[n][1]
                    smaller, larger = sorted((new, old), key=lambda f: f.width * f.height)
                    doc.warnings.append(f"{smaller.source}: left out, another copy of {larger.source}")
                    if larger is new:
                        doc.figures[next(i for i, f in enumerate(doc.figures) if f is old)] = new
                        kept[n] = (image, new)
                    continue
                kept.append((image, new))
            doc.figures.extend(figures)
    return doc


def page_address(path: Path) -> str | None:
    """The web address a saved page came from."""
    try:
        return str(json.loads(path.read_text(encoding="utf-8")).get("url") or "") or None
    except (OSError, ValueError, AttributeError):
        return None


def page_caption(path: Path, name: str) -> dict | None:
    """The caption of one image of a saved page, in the shape of a figure legend."""
    try:
        images = json.loads(path.read_text(encoding="utf-8")).get("images") or []
    except (OSError, ValueError, AttributeError):
        return None
    text = next((str(i.get("caption") or "") for i in images if i.get("file") == name), "")
    return {"label": "Image", "runs": [[text, False]], "source": "web page"} if text else None


def parse_image(path: Path, *, need_images: bool = True) -> Document:
    from ..images import _Budget, file_figures

    doc = Document(path=str(path), format="image", title=path.name)
    if need_images:
        doc.figures.extend(file_figures(path.name, path.read_bytes(), _Budget(), doc.warnings))
        if not doc.figures:
            doc.warnings.append("the image is too small or could not be read")
    return doc
