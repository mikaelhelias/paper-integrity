# SPDX-License-Identifier: AGPL-3.0-or-later
"""Image checks: duplicated panels and provenance metadata."""
from __future__ import annotations

import io
import struct
import tarfile
import zlib

import numpy as np
import pymupdf
import pytest

from conftest import by_category
from integrity.images.meta import read_meta
from integrity.parse import load_document


def texture(seed: int, size: int = 160) -> np.ndarray:
    """A dense, irregular grey image (like a micrograph or blot)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / size
    img = np.zeros((size, size))
    for _ in range(14):
        cx, cy, r, w = rng.random(4)
        img += (w - 0.5) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (0.002 + 0.02 * r))
    img += 0.15 * rng.random((size, size))
    img = (img - img.min()) / (img.max() - img.min())
    return (30 + 190 * img).astype(np.uint8)


def composite(panels: list[np.ndarray], gap: int = 12) -> np.ndarray:
    h = max(p.shape[0] for p in panels)
    out = np.full((h + 2 * gap, sum(p.shape[1] for p in panels) + gap * (len(panels) + 1)), 255, np.uint8)
    x = gap
    for p in panels:
        out[gap : gap + p.shape[0], x : x + p.shape[1]] = p
        x += p.shape[1] + gap
    return out


def png(gray: np.ndarray, chunks: list[tuple[bytes, bytes]] = ()) -> bytes:
    data = pymupdf.Pixmap(pymupdf.csGRAY, gray.shape[1], gray.shape[0], np.ascontiguousarray(gray).tobytes(), False).tobytes("png")
    extra = b"".join(struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
                     for kind, body in chunks)
    return data[:33] + extra + data[33:]  # after the IHDR chunk


def jpeg_with_xmp(gray: np.ndarray, xmp: str) -> bytes:
    data = pymupdf.Pixmap(pymupdf.csGRAY, gray.shape[1], gray.shape[0], np.ascontiguousarray(gray).tobytes(), False).tobytes("jpeg")
    body = b"http://ns.adobe.com/xap/1.0/\x00" + xmp.encode()
    return data[:2] + b"\xff\xe1" + struct.pack(">H", len(body) + 2) + body + data[2:]


def pdf_with_images(path, images, cover=None):
    """One page with each (image bytes, rect); `cover` paints a white box over a rect afterwards."""
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 60), "Results", fontsize=14)
    for data, rect in images:
        page.insert_image(pymupdf.Rect(rect), stream=data)
    if cover:
        page.draw_rect(pymupdf.Rect(cover), color=None, fill=(1, 1, 1))
    pdf.save(path)
    pdf.close()
    return path


def test_rotated_panel_is_found(tmp_path, check):
    a, b = texture(1), texture(2)
    fig = composite([a, b, np.rot90(a)])
    report = check(pdf_with_images(tmp_path / "rot.pdf", [(png(fig), (72, 100, 72 + fig.shape[1] * 0.6, 100 + fig.shape[0] * 0.6))]))
    found = by_category(report, "image_duplication")
    assert len(found) == 1 and found[0]["strength"] == "moderate"
    pair = found[0]["details"]["pairs"][0]
    assert pair["transform"].startswith("rotated") and pair["similarity"] > 0.95
    assert pair["first"]["page"] == 1 and pair["first"]["bbox"][0] < pair["second"]["bbox"][0]


def test_copy_across_figures_is_weak_and_distinct_panels_are_not_reported(tmp_path, check):
    a, b, c = texture(3), texture(4), texture(5)
    images = [(png(composite([a, b])), (72, 100, 300, 200)), (png(composite([c, a])), (72, 300, 300, 400))]
    found = by_category(check(pdf_with_images(tmp_path / "copy.pdf", images)), "image_duplication")
    assert len(found) == 1 and found[0]["strength"] == "weak" and found[0]["details"]["total_pairs"] == 1
    clean = [(png(composite([a, b])), (72, 100, 300, 200)), (png(composite([c, texture(6)])), (72, 300, 300, 400))]
    assert by_category(check(pdf_with_images(tmp_path / "clean.pdf", clean)), "image_duplication") == []


def test_comparison_grid_and_hidden_copy_are_not_reported(tmp_path, check):
    a = texture(7)
    grid = composite([a, a, a])  # one input shown with three processing results
    assert by_category(check(pdf_with_images(tmp_path / "grid.pdf", [(png(grid), (72, 100, 400, 200))])), "image_duplication") == []
    # the second copy is drawn, then painted over: readers never see it
    images = [(png(a), (72, 100, 200, 228)), (png(np.rot90(a)), (72, 300, 200, 428))]
    path = pdf_with_images(tmp_path / "hidden.pdf", images, cover=(60, 290, 220, 440))
    assert by_category(check(path), "image_duplication") == []


def test_ai_generator_metadata_in_pdf_jpeg(tmp_path, check):
    xmp = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
           '<rdf:Description Iptc4xmpExt:DigitalSourceType='
           '"http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"/></rdf:RDF></x:xmpmeta>')
    path = pdf_with_images(tmp_path / "ai.pdf", [(jpeg_with_xmp(texture(8), xmp), (72, 100, 232, 260))])
    report = check(path)
    found = by_category(report, "ai_image_metadata")
    assert len(found) == 1 and found[0]["strength"] == "moderate"
    assert found[0]["title"] == "Image metadata marks the image as AI-generated"
    assert found[0]["location"]["page"] == 1 and found[0]["location"]["bbox"][0] == 72
    assert any("no AI-use disclosure" in r for r in report["reasons"])


def test_png_generation_parameters_in_latex_source_and_unused_images(tmp_path, check):
    params = b"parameters\x00a cell under a microscope\nSteps: 30, Sampler: Euler a, CFG scale: 7, Seed: 1"
    files = {
        "main.tex": rb"\documentclass{article}\begin{document}\includegraphics[width=3cm]{figs/cells}\end{document}",
        "figs/cells.png": png(texture(9), [(b"tEXt", params)]),
        "figs/old_cells.png": png(texture(9), [(b"tEXt", params)]),  # not included in the paper
    }
    archive = tmp_path / "src.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    doc = load_document(archive)
    assert [f.source for f in doc.figures] == ["figs/cells.png"]
    found = by_category(check(archive), "ai_image_metadata")
    assert len(found) == 1 and "Stable Diffusion" in found[0]["title"]
    assert found[0]["location"]["source"] == "figs/cells.png"
    assert by_category(check(archive), "image_duplication") == []


def test_content_credentials_are_validated(tmp_path, check):
    pytest.importorskip("c2pa")
    import os
    from pathlib import Path

    from integrity.images.credentials import read_credentials

    sample = os.getenv("INTEGRITY_C2PA_SAMPLE")
    if not sample:
        pytest.skip("set INTEGRITY_C2PA_SAMPLE to the signed JPEG fixture")
    data = Path(sample).read_bytes()
    creds = read_credentials(data, "jpeg")
    assert creds["intact"] and creds["state"] in ("Valid", "Trusted") and not creds["ai"]
    assert creds["actions"][0]["action"] == "created" and creds["signer"]
    # the image changed after signing: the hash in the manifest no longer matches
    tampered = bytearray(data)
    tampered[-200] ^= 0xFF
    assert read_credentials(bytes(tampered), "jpeg")["intact"] is False
    assert read_credentials(png(texture(1, 64)), "png") is None  # no manifest
    # through a PDF: the embedded JPEG keeps its credentials
    found = by_category(check(pdf_with_images(tmp_path / "c2pa.pdf", [(data, (72, 100, 272, 300))])), "content_credentials")
    assert found and found[0]["strength"] == "info" and found[0]["details"]["c2pa"]["intact"]
    bad = by_category(check(pdf_with_images(tmp_path / "bad.pdf", [(bytes(tampered), (72, 100, 272, 300))])),
                      "content_credentials")
    assert bad and bad[0]["strength"] == "weak" and bad[0]["title"] == "Content credentials do not match the image"


def test_metadata_reader_formats():
    meta = read_meta(png(texture(10, 64), [(b"tEXt", b"Software\x00Midjourney v6"), (b"caBX", b"jumb....c2pa.claim generator")]))
    assert meta.text["Software"] == "Midjourney v6" and meta.c2pa
    assert read_meta(b"not an image").fields() == []


def test_panels_reaching_the_figure_edge_are_cut_along_white_lines(tmp_path, check):
    a, b = texture(30), texture(31)
    fig = composite([a, b, np.rot90(a)], gap=3)[3:-3, 3:-3]  # no white margin around the panels
    path = pdf_with_images(tmp_path / "edge.pdf", [(png(fig), (72, 100, 72 + fig.shape[1] * 0.6, 100 + fig.shape[0] * 0.6))])
    found = by_category(check(path), "image_duplication")
    assert len(found) == 1 and found[0]["details"]["pairs"][0]["transform"].startswith("rotated")


def test_recropped_and_recoloured_copy_is_found(tmp_path, check):
    from integrity.detectors.duplication import _correlation
    from integrity.images import resize
    a, b = texture(32, 200), texture(33, 200)
    first = a[:180, :180]
    second = (255 * (a[5:185, 5:185] / 255.0) ** 1.5).astype(np.uint8)  # shifted crop, other tone curve
    plain = _correlation(resize(first, 64, 64), resize(second, 64, 64))
    assert plain < 0.9  # found only by aligning the two crops
    images = [(png(composite([first, b[:180, :180]])), (72, 100, 400, 260)), (png(composite([texture(34, 180), second])), (72, 300, 400, 460))]
    found = by_category(check(pdf_with_images(tmp_path / "recrop.pdf", images)), "image_duplication")
    assert len(found) == 1 and found[0]["details"]["total_pairs"] == 1
    assert found[0]["strength"] == "weak" and found[0]["details"]["pairs"][0]["similarity"] > plain


def cells(seed: int, size: int) -> np.ndarray:
    """Many small dark and bright spots on a shaded background (like a micrograph)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size]
    img = 120 + 40 * np.sin(x / size * 3 + seed) * np.cos(y / size * 2)
    for _ in range(size * size // 400):
        cx, cy = rng.integers(0, size, 2)
        r = rng.uniform(2, 7)
        img += rng.choice([-1, 1]) * rng.uniform(40, 90) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * r * r))
    return np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)


def _enlarge(a: np.ndarray, size: int) -> np.ndarray:
    """Bilinear enlargement to size x size."""
    h, w = a.shape
    ys, xs = np.linspace(0, h - 1, size), np.linspace(0, w - 1, size)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
    a = a.astype(np.float32)
    top = a[y0][:, x0] * (1 - fx) + a[y0][:, x1] * fx
    bottom = a[y1][:, x0] * (1 - fx) + a[y1][:, x1] * fx
    return (top * (1 - fy) + bottom * fy).astype(np.uint8)


@pytest.mark.parametrize("turn, expected", [  # expected: the turn that brings the zoomed panel back
    (lambda x: x, "identical"), (np.fliplr, "mirrored"), (lambda x: np.rot90(x, 1), "rotated 270°"),
    (lambda x: np.rot90(np.fliplr(x), 1), "mirrored and rotated 90°")])
def test_zoomed_view_of_another_panel_is_found(tmp_path, check, turn, expected):
    pytest.importorskip("cv2")
    a, b = cells(40, 300), cells(41, 200)
    zoom = np.ascontiguousarray(turn(_enlarge(a[60:210, 80:230], 200)))  # a part of a, shown 1.33 times larger
    images = [(png(composite([a, b])), (72, 100, 400, 260)), (png(composite([cells(42, 200), zoom])), (72, 300, 330, 460))]
    found = by_category(check(pdf_with_images(tmp_path / "zoom.pdf", images)), "image_duplication")
    assert len(found) == 1 and found[0]["details"]["total_pairs"] == 1
    pair = found[0]["details"]["pairs"][0]
    assert pair["matched_by"] == "keypoints" and pair["transform"] == expected
    assert "partly overlapping" in pair["changes"]
    assert found[0]["strength"] == ("weak" if expected == "identical" else "moderate")


def test_symmetric_panel_copy_is_not_called_mirrored(tmp_path, check):
    a = texture(50).astype(np.float32)
    # nearly symmetric: its hash changes when mirrored, but it still looks alike mirrored
    sym = np.clip((a + a[:, ::-1]) / 2 + 0.3 * (a - a[:, ::-1]) / 2, 0, 255).astype(np.uint8)
    images = [(png(composite([sym, texture(51)])), (72, 100, 300, 200)), (png(composite([texture(52), sym[:, ::-1].copy()])), (72, 300, 300, 400))]
    found = by_category(check(pdf_with_images(tmp_path / "sym.pdf", images)), "image_duplication")
    assert len(found) == 1 and found[0]["strength"] == "weak"
    assert found[0]["details"]["pairs"][0]["transform"] == "identical"


def _bar_chart() -> np.ndarray:
    """Eight evenly filled bars with axes: dense enough to pass as photographic."""
    img = np.full((200, 300), 255, np.uint8)
    img[5:195, 8:10] = 0
    img[193:195, 8:295] = 0
    for k in range(8):  # adjacent bars, so the chart stays one panel
        img[40 + 15 * (k % 3):193, 15 + 34 * k:49 + 34 * k] = 60 + 22 * k
    return img


def test_bar_charts_are_not_compared(tmp_path, check):
    chart = _bar_chart()
    other = chart.copy()
    other[100, 100] = 0  # a separate image, not the same one drawn twice
    images = [(png(chart), (72, 100, 222, 200)), (png(other), (72, 300, 222, 400))]
    assert by_category(check(pdf_with_images(tmp_path / "bars.pdf", images)), "image_duplication") == []


def test_single_blot_bands_are_not_compared(tmp_path, check):
    y, x = np.mgrid[0:90, 0:220]
    shape = 225 - 170 * np.exp(-(((x - 110) / 90) ** 4 + ((y - 45) / 25) ** 2))
    band = np.clip(shape + np.random.default_rng(3).normal(0, 2, shape.shape), 0, 255).astype(np.uint8)
    other = band.copy()
    other[0, 0] = 255  # a separate image, not the same one drawn twice
    images = [(png(band), (72, 100, 102, 112)), (png(other), (150, 100, 180, 112))]  # 30 pt wide each
    assert by_category(check(pdf_with_images(tmp_path / "bands.pdf", images)), "image_duplication") == []


def rgb_png(rgb: np.ndarray) -> bytes:
    return pymupdf.Pixmap(pymupdf.csRGB, rgb.shape[1], rgb.shape[0], np.ascontiguousarray(rgb).tobytes(), False).tobytes("png")


def look_alike_field(seed: int, size: int = 200) -> np.ndarray:
    """A field of small cells under the same uneven illumination, frame and scale bar as any other
    field from the same microscope: alike as a whole, different in every detail."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / size
    img = 60 + 120 * np.exp(-((x - 0.45) ** 2 + (y - 0.4) ** 2) / 0.08)
    for _ in range(size * size // 60):
        cx, cy = rng.integers(0, size, 2)
        img[max(0, cy - 2):cy + 2, max(0, cx - 2):cx + 2] += rng.uniform(15, 30)
    img += rng.normal(0, 3, img.shape)
    img[:3], img[-3:], img[:, :3], img[:, -3:] = 0, 0, 0, 0
    img[size - 20:size - 14, 12:60] = 255
    return np.clip(img, 0, 255).astype(np.uint8)


def test_look_alike_fields_are_told_apart_by_their_detail(tmp_path, check, monkeypatch):
    from integrity.detectors import duplication

    images = [(png(composite([look_alike_field(1), look_alike_field(2)])), (72, 100, 400, 230))]
    path = pdf_with_images(tmp_path / "fields.pdf", images)
    assert by_category(check(path), "image_duplication") == []
    monkeypatch.setattr(duplication, "MIN_DETAIL", -1.0)  # without the detail check they pass as one image
    assert len(by_category(check(path), "image_duplication")) == 1


def test_channel_next_to_its_merged_view_is_not_reported(tmp_path, check):
    green = cells(70, 200)
    nuclei = cells(71, 200)
    channel = np.zeros((200, 200, 3), np.uint8)
    channel[:, :, 1] = green
    merged = channel.copy()
    merged[:, :, 2] = np.clip(nuclei.astype(int) - 60, 0, 255) * 2  # a nuclear stain added in blue
    row = np.full((220, 440, 3), 255, np.uint8)
    row[10:210, 10:210], row[10:210, 230:430] = channel, merged
    path = pdf_with_images(tmp_path / "merge.pdf", [(rgb_png(row), (72, 100, 72 + 440 * 0.6, 100 + 220 * 0.6))])
    assert by_category(check(path), "image_duplication") == []
    # the same channel shown twice in a different figure is still reported
    other = np.full((220, 440, 3), 255, np.uint8)
    other[10:210, 10:210], other[10:210, 230:430] = channel, np.dstack([cells(72, 200)] * 3)
    path = pdf_with_images(tmp_path / "copy.pdf", [(rgb_png(row[:, :220].copy()), (72, 100, 204, 232)),
                                                   (rgb_png(other), (72, 300, 336, 432))])
    assert len(by_category(check(path), "image_duplication")) == 1


def _blot_strip(seed: int, splice: bool = False, patch: bool = False) -> np.ndarray:
    """A light, slightly noisy blot strip with four bands and a gentle background gradient;
    optionally two halves joined with different backgrounds, or a smooth patch pasted in."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:80, 0:320]
    strip = 205 + 10 * x / 320 + rng.normal(0, 1.5, x.shape)
    for k in range(4):
        strip -= 140 * np.exp(-(((x - 40 - 80 * k) / 22) ** 4 + ((y - 40) / 8) ** 2))
    if splice:
        strip[:, 160:] += 8  # right half from another blot, a little lighter
    if patch:
        strip[12:70, 95:145] = 222 + rng.normal(0, 0.3, (58, 50))  # painted over, nearly noise-free
    return np.pad(np.clip(strip, 0, 255).astype(np.uint8), 10, constant_values=255)  # on a white figure


def test_spliced_or_patched_blot_background_is_reported(tmp_path, check):
    for kind in ("splice", "patch"):
        strip = _blot_strip(80, splice=kind == "splice", patch=kind == "patch")
        path = pdf_with_images(tmp_path / f"{kind}.pdf", [(png(strip), (72, 100, 312, 160))])
        found = by_category(check(path), "background_edit")
        assert len(found) == 1, kind
        steps = {line["step"] for line in found[0]["details"]["lines"]}
        assert found[0]["strength"] == ("moderate" if kind == "patch" else "weak"), steps
    clean = pdf_with_images(tmp_path / "clean.pdf", [(png(_blot_strip(81)), (72, 100, 312, 160))])
    assert by_category(check(clean), "background_edit") == []


def test_colour_scale_bars_count_as_drawn():
    from integrity.detectors.duplication import _drawn
    bar = np.tile(np.linspace(20, 235, 200)[:, None], (1, 70)).astype(np.uint8)  # a vertical scale bar
    assert _drawn(bar) and _drawn(bar.T.copy())
    assert not _drawn(_blot_strip(91)[10:-10, 10:-10])


def test_background_check_looks_at_blots_only():
    from integrity.detectors.retouch import _has_bands
    rng = np.random.default_rng(90)
    plot = np.clip(230 + rng.normal(0, 1.5, (120, 320)), 0, 255)
    plot[::20, :] = 120  # a plot with grid lines and no bands
    plot[:, ::40] = 120
    assert not _has_bands(plot.astype(np.uint8))
    assert _has_bands(_blot_strip(92)[10:-10, 10:-10])


def test_soft_masked_image_is_read_on_white(tmp_path):
    from integrity.images import pdf_figures
    rgba = np.zeros((120, 160, 4), np.uint8)
    rgba[..., :3] = texture(35, 160)[:120, :, None]
    rgba[20:100, 30:130, 3] = 255  # opaque in the middle, transparent around it
    pix = pymupdf.Pixmap(pymupdf.csRGB, 160, 120, rgba.tobytes(), True)
    pdf = pymupdf.open()
    pdf.new_page().insert_image(pymupdf.Rect(72, 72, 232, 192), pixmap=pix)
    gray = pdf_figures(pdf)[0].gray
    assert gray[:10].min() >= 250 and gray[:, :20].min() >= 250  # transparent edge reads white
    assert gray[30:90, 40:120].std() > 10


def _lanes(layout: int, grain: int, lanes: int = 5) -> np.ndarray:
    """A loading-control strip: `lanes` similar bands on a grainy membrane. Strips with the same
    `layout` have the same bands; `grain` sets the membrane texture and small band irregularities,
    which differ between two real blots but not between a strip and its copy."""
    rng, fine = np.random.default_rng(layout), np.random.default_rng(1000 + grain)
    y, x = np.mgrid[0:64, 0:360].astype(float)
    coarse = np.kron(fine.normal(0, 6, (22, 120)), np.ones((3, 3)))[:64]  # grain a few pixels across
    strip = 205 + (coarse + np.roll(coarse, 1, 0) + np.roll(coarse, 1, 1) + np.roll(coarse, (1, 1), (0, 1))) / 4
    for k in range(lanes):
        cx = (k + 0.5) * 360 / lanes
        cy = 32 + rng.normal(0, 1) + fine.normal(0, 0.6) + 0.04 * rng.normal() * (x - cx)
        width = 26 * (1 + 0.1 * rng.normal()) + fine.normal(0, 1)
        strip -= (100 + 40 * rng.random() + fine.normal(0, 6)) * np.exp(-(((x - cx) / width) ** 4 + ((y - cy) / 7) ** 2))
    for _ in range(12):  # specks and scratches on the membrane
        sy, sx = fine.integers(4, 60), fine.integers(4, 356)
        strip[sy - 1:sy + 2, sx - 1:sx + 2] -= 40
    return np.clip(strip, 0, 255).astype(np.uint8)


def _stretch(a: np.ndarray, factor: float) -> np.ndarray:
    """Wider by `factor`, interpolated as image editors do."""
    xs = np.linspace(0, a.shape[1] - 1, round(a.shape[1] * factor))
    return np.stack([np.interp(xs, np.arange(a.shape[1]), row) for row in a.astype(float)]).round().astype(np.uint8)


def test_reused_blot_strip_is_found_and_look_alike_strip_is_not(tmp_path, check):
    pytest.importorskip("cv2")
    original = _lanes(1, 1)
    look_alike = _lanes(1, 2)  # same bands, another membrane
    copy = _stretch(original[:, ::-1], 1.3)  # mirrored and stretched sideways
    images = [(png(np.pad(original, 10, constant_values=255)), (72, 100, 262, 142)),
              (png(np.pad(look_alike, 10, constant_values=255)), (72, 200, 262, 242)),
              (png(np.pad(copy, 10, constant_values=255)), (72, 300, 315, 342))]
    found = by_category(check(pdf_with_images(tmp_path / "strips.pdf", images)), "image_duplication")
    assert len(found) == 1 and found[0]["strength"] == "moderate"
    pairs = found[0]["details"]["pairs"]
    assert len(pairs) == 1 and pairs[0]["matched_by"] == "blot strips" and pairs[0]["transform"] == "mirrored"
    assert {pairs[0]["first"]["bbox"][1] < 150, pairs[0]["second"]["bbox"][1] > 290} == {True}
    assert any(c.startswith("stretched sideways") for c in pairs[0]["changes"])
    clean = [images[0], images[1]]
    assert by_category(check(pdf_with_images(tmp_path / "alike.pdf", clean)), "image_duplication") == []


def test_strip_checks_leave_out_drawn_bars():
    pytest.importorskip("cv2")
    from integrity.images import strips
    assert strips.blot_like(_lanes(3, 3)) and not strips.blot_like(_bar_chart())
    bars = np.full((60, 200, 3), 255, np.uint8)
    bars[10:50, 10:60] = (220, 30, 30)
    bars[10:50, 80:130] = (30, 30, 220)
    assert strips.even_colour(bars) > 0.3
    assert strips.even_colour(np.dstack([_lanes(3, 3)] * 3)) == 0.0


def test_drawn_rows_are_not_taken_for_bands():
    pytest.importorskip("cv2")
    from integrity.images.strips import _drawn_row, ink_image
    blot = ink_image(_lanes(4, 4))[0][16:48]
    assert not _drawn_row(blot)
    rng = np.random.default_rng(5)
    bars = np.full((30, 300), 255.0)  # significance bars on a clean white background
    bars[12:16, 20:120] = bars[12:16, 160:260] = 0
    assert _drawn_row(ink_image(bars)[0])
    shades = np.where(np.arange(12) % 2, rng.integers(60, 120, 12), 230)  # a row of heat-map cells
    cells = np.kron(shades[None, :], np.ones((30, 25))) + rng.normal(0, 2, (30, 300))
    assert _drawn_row(ink_image(cells)[0])
    dots = np.full((30, 300), 205.0) + rng.normal(0, 3, (30, 300))  # round marks on a noisy background
    yy, xx = np.mgrid[0:30, 0:300]
    for cx in range(20, 300, 40):
        dots[(yy - 15) ** 2 + (xx - cx) ** 2 < 64] = 40
    assert _drawn_row(ink_image(dots)[0])


def test_copied_blot_strip_between_thin_separators(tmp_path, check):
    strips = [texture(20 + i, 200)[:40] for i in range(4)]
    strips[3] = strips[0][::-1, ::-1].copy()  # the last strip is the first one turned 180 degrees
    gap = np.full((2, 200), 255, np.uint8)
    column = np.vstack([s if k == 0 else np.vstack([gap, s]) for k, s in enumerate(strips)])
    fig = np.full((column.shape[0] + 20, 220), 255, np.uint8)
    fig[10:-10, 10:-10] = column
    path = pdf_with_images(tmp_path / "blot.pdf", [(png(fig), (72, 100, 72 + 220 * 0.8, 100 + fig.shape[0] * 0.8))])
    found = by_category(check(path), "image_duplication")
    assert len(found) == 1 and found[0]["details"]["pairs"][0]["transform"] == "rotated 180°"


def test_multiplex_if_different_hue_channels_are_not_flagged(tmp_path, check):
    """Two single-hue dark-background fluorescence channels of the same tissue core in different
    colours on the same figure are multiplex IF, not duplication; a rotated copy is still caught."""
    # Sparse bright spots on a dark background (median < 60), like a multiplex IF TMA core.
    rng = np.random.default_rng(77)
    y, x = np.mgrid[0:200, 0:200]
    core = rng.uniform(0, 12, (200, 200))
    for _ in range(90):
        cx, cy = rng.integers(15, 185, 2)
        r = rng.uniform(2.5, 6.0)
        core += rng.uniform(90, 220) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * r * r))
    core = np.clip(core, 0, 255).astype(np.uint8)

    green = np.zeros((200, 200, 3), np.uint8)
    green[:, :, 1] = core
    magenta = np.zeros((200, 200, 3), np.uint8)
    magenta[:, :, 0] = core
    magenta[:, :, 2] = (core * 0.7).astype(np.uint8)

    row = np.full((220, 440, 3), 255, np.uint8)
    row[10:210, 10:210], row[10:210, 230:430] = green, magenta
    path = pdf_with_images(tmp_path / "multiplex.pdf", [(rgb_png(row), (72, 100, 72 + 440 * 0.6, 100 + 220 * 0.6))])
    assert by_category(check(path), "image_duplication") == []

    # Rotated copy in a different colour IS still flagged (cannot be an aligned multiplex channel)
    rot_row = np.full((220, 440, 3), 255, np.uint8)
    rot_row[10:210, 10:210], rot_row[10:210, 230:430] = green, np.rot90(magenta)
    rot_path = pdf_with_images(tmp_path / "multiplex_rot.pdf",
                               [(rgb_png(rot_row), (72, 100, 72 + 440 * 0.6, 100 + 220 * 0.6))])
    assert len(by_category(check(rot_path), "image_duplication")) == 1


def test_framed_look_alike_two_band_blots_are_not_flagged(tmp_path, check):
    """Look-alike framed 2-band Western blots with distinct membrane grain and band shapes do not
    trigger whole-panel duplication (or a false vertical flip), while an exact copy still does."""
    def two_band_blot(seed: int, shift_y: float = 0.0, shape_delta: float = 0.0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        y, x = np.mgrid[0:54, 0:220].astype(float)
        coarse = np.kron(rng.normal(0, 4.5, (18, 74)), np.ones((3, 3)))[:54, :220]
        img = 225 + coarse + rng.normal(0, 2.5, (54, 220))
        img -= 175 * np.exp(-(((x - 105 - shape_delta) / (24 + shape_delta)) ** 4 + ((y - 29 - shift_y) / 6.5) ** 2))
        img -= 170 * np.exp(-(((x - 175) / (22 - shape_delta)) ** 4 + ((y - 28 - shift_y) / 6.0) ** 2))
        arr = np.clip(img, 0, 255).astype(np.uint8)
        arr[:2, :] = arr[-2:, :] = arr[:, :2] = arr[:, -2:] = 10  # black rectangular frame
        return arr

    a = two_band_blot(101, shift_y=1.5, shape_delta=0.0)
    b = two_band_blot(202, shift_y=-1.5, shape_delta=3.0)
    look_alike = composite([a, b])
    assert by_category(check(pdf_with_images(tmp_path / "two_band_diff.pdf",
                                             [(png(look_alike), (72, 100, 420, 145))])),
                       "image_duplication") == []

    # True copy of the exact same framed blot IS still reported
    copied = composite([a, a.copy()])
    assert len(by_category(check(pdf_with_images(tmp_path / "two_band_copy.pdf",
                                                 [(png(copied), (72, 100, 420, 145))])),
                           "image_duplication")) == 1


def test_shaded_vector_clipart_on_white_counts_as_drawn():
    from integrity.detectors.duplication import _drawn

    # Smooth-shaded icon floating on >50% white background with crisp vector outlines (BioRender-like)
    y, x = np.mgrid[0:96, 0:96].astype(float)
    icon = np.full((96, 96), 255.0)
    r = np.hypot(x - 48, (y - 48) * 1.4)
    inside = r <= 30
    icon[inside] = 160 + 0.6 * (x[inside] - 48) + 0.4 * (y[inside] - 48)  # smooth gradient fill
    ring = (r >= 28) & (r <= 31)
    icon[ring] = 40  # crisp outline
    inner_ring = (r >= 16) & (r <= 18.5)
    icon[inner_ring] = 60
    assert _drawn(np.clip(icon, 0, 255).astype(np.uint8)) is True
    assert _drawn(texture(1)) is False


def test_smooth_coomassie_lane_gutter_is_not_flagged_as_background_edit():
    from integrity.detectors import retouch

    # Tall 2-lane Coomassie gel with a smooth 4-6px ramp into the bright inter-lane gutter
    rng = np.random.default_rng(12)
    h, w = 220, 56
    x = np.arange(w, dtype=float)
    profile = np.full(w, 192.0)
    # Smooth Gaussian-like bright inter-lane gap centered at x=27 (sigma ~2.5px)
    profile += 32.0 * np.exp(-0.5 * ((x - 27.0) / 2.5) ** 2)
    gel = np.tile(profile[None, :], (h, 1)) + rng.normal(0, 1.2, (h, w))
    # Horizontal protein bands across each lane
    for by in (40, 90, 140, 180):
        gel[by:by + 6, 6:22] -= 55
        gel[by:by + 6, 33:49] -= 55
    assert retouch.panel_steps(np.clip(gel, 0, 255).astype(np.uint8)) == []


def test_duplication_ranks_high_detail_pairs_above_lower_detail_pairs():
    from integrity.detectors.duplication import _pair_sort_key

    low_detail = {"transform": "identical", "changes": [], "similarity": 0.93, "_rank": 0.71}
    high_detail = {"transform": "identical", "changes": [], "similarity": 0.91, "_rank": 0.86}
    explained = {"transform": "identical", "changes": [], "similarity": 0.99, "caption_note": "legend notes shared control", "_rank": 0.99}
    turned = {"transform": "rotated 90°", "changes": ["rotated 90°"], "similarity": 0.90, "_rank": 0.80}
    ordered = sorted([low_detail, explained, high_detail, turned], key=_pair_sort_key)
    assert ordered == [turned, high_detail, low_detail, explained]


def test_floating_protein_render_and_docking_caption_are_handled():
    from integrity.detectors.duplication import _annotate_captions, _drawn, _finding
    from integrity.model import Block, Document

    # Complex textured object (like a PyMOL 3D protein) floating on a noise-free pure-white canvas
    canvas = np.full((100, 130), 255, dtype=np.uint8)
    y, x = np.mgrid[0:100, 0:130]
    blob = ((x - 65) / 40) ** 2 + ((y - 50) / 30) ** 2 <= 1.0
    rng = np.random.default_rng(19)
    canvas[blob] = rng.integers(60, 210, size=int(blob.sum()), dtype=np.uint8)
    assert _drawn(canvas) is True

    # Molecular docking page text downgrades even slightly rotated same-page pairs to INFO
    doc = Document(
        path="dock.pdf", format="pdf",
        blocks=[Block(text="Figure 11. Molecular docking of Protein A with ligands (-8.4 kcal/mol).", page=5)],
    )
    pair = {
        "first": {"page": 5, "bbox": [10, 10, 90, 90]},
        "second": {"page": 5, "bbox": [110, 10, 190, 90]},
        "transform": "identical",
        "changes": ["turned by 5°", "partly overlapping"],
        "similarity": 0.81,
        "text": "Figure 11, page 5 and Figure 11, page 5: similarity 0.81, turned by 5°",
    }
    _annotate_captions(doc, [pair])
    assert pair.get("structure_or_schematic") is True
    finding = _finding([pair], 1)
    assert finding.strength.value == "info"

    # A multi-panel figure with a schematic in Panel A and Western blots in Panel C must NOT be excused
    mixed_doc = Document(
        path="mixed.pdf", format="pdf",
        blocks=[Block(text="Figure 3. (A) Schematic workflow of screen. (C) Western blot of Protein B levels.", page=5)],
    )
    blot_pair = {
        "first": {"page": 5, "bbox": [10, 10, 90, 90]},
        "second": {"page": 5, "bbox": [110, 10, 190, 90]},
        "transform": "identical",
        "changes": [],
        "similarity": 0.91,
        "matched_by": "whole panel",
        "text": "Figure 3, page 5 and Figure 3, page 5: similarity 0.91",
    }
    _annotate_captions(mixed_doc, [blot_pair])
    assert not blot_pair.get("structure_or_schematic")
    assert _finding([blot_pair], 1).strength.value == "weak"


def test_retouch_ignores_thin_divider_rails_and_colour_photos(tmp_path, check):
    from integrity.detectors import retouch

    # Thin 4px vertical divider rail on a dark noisy background is NOT a spliced blot
    rng = np.random.default_rng(23)
    stage = np.clip(60 + rng.normal(0, 1.0, (160, 180)), 0, 255)
    stage[:, 40:44] = 80  # 4px divider rail
    stage[:, 136:140] = 80
    assert retouch.panel_steps(stage.astype(np.uint8)) == []

    # Multi-hue rainbow overlay (like IVIS bioluminescence) is skipped even with a single step
    rgb = np.full((140, 180, 3), 55, dtype=np.uint8)
    rgb[:, 90:, :] = 68  # sharp step
    # Add rainbow spot (red, yellow, green, blue) on >2% of pixels
    rgb[40:55, 30:50] = (230, 30, 30)
    rgb[55:70, 30:50] = (230, 220, 30)
    rgb[70:85, 30:50] = (30, 210, 50)
    rgb[85:100, 30:50] = (30, 80, 230)
    path = pdf_with_images(tmp_path / "ivis.pdf", [(rgb_png(rgb), (72, 100, 252, 240))])
    assert by_category(check(path), "background_edit") == []


def test_store_finding_kinds_handles_integer_occurrences(tmp_path):
    from integrity.store import Store, finding_kinds

    findings = [{
        "category": "misidentified_cell_line",
        "strength": "moderate",
        "title": "Misidentified cell line 'KB'",
        "details": {"cell_line": "KB", "occurrences": 2},
    }]
    kinds = finding_kinds(findings)
    assert kinds["misidentified_cell_line"]["items"] == 2
    with Store(tmp_path / "cell.sqlite") as store:
        pid = store.add_report({
            "file": {"path": "x.pdf", "format": "pdf", "sha256": "abc123"},
            "paper": {"title": "KB cell study"},
            "priority": "medium",
            "findings": findings,
        })
        assert store.paper(pid) is not None


def test_text_only_images_and_text_header_overlaps_are_excluded(tmp_path, check):
    from integrity.detectors.duplication import _drawn, _overlap_subcrop_is_drawn

    # Render a realistic raster text header ("Hoechst   H2O2   Merge") on white
    doc = pymupdf.open()
    page = doc.new_page(width=280, height=34)
    page.insert_text((12, 24), "Hoechst      H2O2      Merge", fontsize=16, color=(0, 0, 0))
    pix = page.get_pixmap(dpi=120, colorspace=pymupdf.csGRAY, alpha=False)
    header = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
    doc.close()

    assert _drawn(header) is True
    # Two identical standalone text-only raster banners must NOT be flagged
    banners = [(png(header), (72, 100, 320, 130)), (png(header.copy()), (72, 200, 320, 230))]
    assert by_category(check(pdf_with_images(tmp_path / "text_banners.pdf", banners)), "image_duplication") == []

    # Same text header glued directly atop two distinct micrographs: keypoint sub-crop over the
    # header must be rejected as drawn/text-only, and the pair must NOT be flagged
    w = header.shape[1]
    a = np.vstack([header, cells(81, w)[:180, :w]])
    b = np.vstack([header, cells(82, w)[:180, :w]])
    assert _overlap_subcrop_is_drawn(a.astype(np.float32), (8.0, 2.0, float(w - 8), float(header.shape[0] - 2))) is True
    assert by_category(check(pdf_with_images(tmp_path / "hdr_overlap.pdf",
                                             [(png(a), (72, 100, 270, 260)), (png(b), (300, 100, 498, 260))])),
                       "image_duplication") == []


def test_retouch_ignores_expression_heatmap_grids():
    from integrity.detectors import retouch

    rng = np.random.default_rng(31)
    # 25x15 tiled expression heatmap (10x10 px tiles with varied intensities)
    grid = rng.integers(80, 240, size=(25, 15))
    heatmap = np.kron(grid, np.ones((10, 10), dtype=np.uint8))
    assert retouch._is_heatmap_grid(heatmap) is True
    assert retouch._is_heatmap_grid(_blot_strip(80, splice=True)[10:-10, 10:-10]) is False


def pdf_with_attached_xmp(path, body: str):
    """A PDF whose image file holds no metadata; the XMP is attached to the image object."""
    pdf_with_images(path, [(png(texture(8)), (72, 100, 232, 260))])
    pdf = pymupdf.open(path)
    image, record = pdf[0].get_images(full=True)[0][0], pdf.get_new_xref()
    pdf.update_object(record, "<</Type/Metadata/Subtype/XML>>")
    pdf.update_stream(record, f'<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF>{body}</rdf:RDF></x:xmpmeta>'.encode())
    pdf.xref_set_key(image, "Metadata", f"{record} 0 R")
    pdf.saveIncr()
    pdf.close()
    return path


def test_ai_label_in_the_metadata_attached_to_a_pdf_image(tmp_path, check):
    label = ('<rdf:Description TC260:AIGC="{&quot;Label&quot;:&quot;%s&quot;,&quot;ContentProducer&quot;:'
             '&quot;maker&quot;}"/>')
    found = by_category(check(pdf_with_attached_xmp(tmp_path / "one.pdf", label % "1")), "ai_image_metadata")
    assert len(found) == 1 and found[0]["strength"] == "moderate"
    assert found[0]["title"] == "Image metadata marks the image as AI-generated"
    found = by_category(check(pdf_with_attached_xmp(tmp_path / "two.pdf", label % "2")), "ai_image_metadata")
    assert len(found) == 1 and found[0]["strength"] == "weak" and "may be" in found[0]["title"]


def test_figure_assembled_from_an_ai_named_file(tmp_path, check):
    link = "<stRef:filePath>/assets/source/%s</stRef:filePath>"
    found = by_category(check(pdf_with_attached_xmp(tmp_path / "a.pdf", link % "Desktop/ChatGPT Image 2026_01_01 10_00_00.png")),
                        "ai_image_metadata")
    assert len(found) == 1 and found[0]["title"].startswith("Figure was assembled from a file named after")
    assert "ChatGPT Image" in found[0]["evidence"] and "/assets/source/" not in found[0]["evidence"]
    # a folder name says nothing about the picture, and other tools' files are not reported
    for name in ("ChatGPT/plot.tif", "data/assay-sora-panel.tif", "Flux-mouse.eps"):
        assert by_category(check(pdf_with_attached_xmp(tmp_path / "b.pdf", link % name)), "ai_image_metadata") == []
