# SPDX-License-Identifier: AGPL-3.0-or-later
"""A figure file keeps its own pixel size; the reduced analysis copies do not change it."""
import pymupdf

from integrity.images import _Budget, color_from_pixmap, file_figures, gray_from_pixmap


def _png(colorspace, width: int, height: int) -> bytes:
    pix = pymupdf.Pixmap(colorspace, pymupdf.IRect(0, 0, width, height), 0)
    pix.clear_with(180)
    return pix.tobytes("png")


def test_colour_file_keeps_its_size():
    # 829 px is more than twice the colour copy's side, so the copy is shrunk
    figs = file_figures("Figure 1.png", _png(pymupdf.csRGB, 730, 829), _Budget(), [])
    assert (figs[0].width, figs[0].height) == (730, 829)
    assert figs[0].color is not None and max(figs[0].color.shape[:2]) <= 384


def test_grey_file_keeps_its_size():
    figs = file_figures("blot.png", _png(pymupdf.csGRAY, 4000, 3000), _Budget(), [])
    assert (figs[0].width, figs[0].height) == (4000, 3000)
    assert max(figs[0].gray.shape) <= 1600


def test_helpers_leave_the_pixmap_alone():
    rgb = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 2000, 1000), 0)
    color_from_pixmap(rgb)
    assert rgb.width == 2000
    grey = pymupdf.Pixmap(pymupdf.csGRAY, pymupdf.IRect(0, 0, 4000, 1000), 0)
    gray_from_pixmap(grey)
    assert grey.width == 4000
