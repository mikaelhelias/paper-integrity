# SPDX-License-Identifier: AGPL-3.0-or-later
"""Figure labels from captions: which numbered figure ("Figure 3") an image on a PDF page
belongs to, so findings can name it as the paper does instead of by page alone."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

# A caption starts with the label and then a full stop, colon, bar or the caption's first
# word: "Figure 3. ...", "Fig. 3 | ...", "FIGURE 3 Viability ...", "Supplementary Figure S2: ...".
# A sentence that mentions a figure ("Figure 4A and B show ...") does not match.
LABEL = re.compile(r"^(?:Fig(?:ure)?s?|FIG(?:URE)?)\.?$", re.I)
# "Fig.3." as one word, also with a no-break or narrow space inside ("Fig. 4")
JOINED = re.compile(r"^(?:Fig(?:ure)?|FIG(?:URE)?)\.?\s*(S?\d+)([.:|])?$", re.I)
NUMBER = re.compile(r"^(S?\d+)([.:|])?$")
NEXT = re.compile(r"^(?:[|:.]|[A-Z(])")  # what follows the number in a caption
GAP_PT = 15  # a caption can start after a gap this wide on a line shared with another column
CAPTION_WIDTH_PT = 150  # assumed width of a caption, from its first word, for telling columns apart
ABOVE_PENALTY = 1.5  # captions are more often below a figure than above it


def _file_key(origin) -> tuple[str, float] | None:
    if isinstance(origin, bytes):
        return None
    p = Path(origin)
    try:
        return (str(p), p.stat().st_mtime)
    except OSError:
        return (str(p), 0.0)


def _read_captions(origin, page_no: int) -> tuple[tuple[str, tuple[float, float, float, float]], ...]:
    """(label, box) of each caption on a page."""
    import pymupdf

    try:
        pdf = pymupdf.open(stream=origin, filetype="pdf") if isinstance(origin, bytes) else pymupdf.open(origin)
    except Exception:
        return ()
    with pdf:
        if not 1 <= page_no <= pdf.page_count:
            return ()
        # wide and narrow spaces can stay attached to a word ("Fig. 4 ")
        words = [(*w[:4], w[4].strip(), *w[5:]) for w in pdf[page_no - 1].get_text("words")]
    out = []
    for i, (x0, y0, _x1, y1, word, block, line, _) in enumerate(words):
        prev = words[i - 1] if i else None
        same_line = prev is not None and prev[5:7] == (block, line)
        prefix = ""
        if same_line and prev is not None and prev[4] == "Supplementary":
            prefix = "Supplementary"
        elif (same_line and prev is not None and prev[4] == "Data" and i >= 2
              and words[i - 2][5:7] == (block, line) and words[i - 2][4] == "Extended"):
            prefix = "Extended Data"
        elif same_line and prev is not None and x0 - prev[2] < GAP_PT:
            continue  # inside a sentence: "shown in Figure 3"
        number = None
        if m := JOINED.match(word):
            number = m.group(1) if m.group(2) or (i + 1 < len(words) and NEXT.match(words[i + 1][4])) else None
        elif (LABEL.match(word) and i + 1 < len(words) and words[i + 1][5:7] == (block, line)
              and (m := NUMBER.match(words[i + 1][4]))):
            follows = words[i + 2][4] if i + 2 < len(words) else ""
            number = m.group(1) if m.group(2) or NEXT.match(follows) else None
        if number:
            label = " ".join(filter(None, [prefix, "Figure", number]))
            out.append((label, (x0, y0, x0 + CAPTION_WIDTH_PT, y1)))
    return tuple(out)


@lru_cache(maxsize=64)
def _captions_cached(path: str, _stamp: float, page_no: int):
    return _read_captions(path, page_no)


def _captions(origin, page_no: int) -> tuple[tuple[str, tuple[float, float, float, float]], ...]:
    key = _file_key(origin)
    if key is None:
        return _read_captions(origin, page_no)
    return _captions_cached(key[0], key[1], page_no)


def figure_label(origin, page_no: int, box: tuple[float, float, float, float]) -> str | None:
    """The label of the caption nearest an image box on its page, or None when the page has no
    caption (a figure continued from another page, or a PDF without numbered captions)."""
    if origin is None:
        return None
    captions = _captions(origin, page_no)
    if not captions:
        return None
    x0, y0, x1, y1 = box
    best = None
    for label, (cx0, cy0, cx1, cy1) in captions:
        if cy0 >= y1 - 2:
            dist = cy0 - y1
        elif cy1 <= y0 + 2:
            dist = ABOVE_PENALTY * (y0 - cy1)
        else:
            dist = 0.0  # a caption beside the image
        if min(x1, cx1) <= max(x0, cx0):  # not in the same column
            dist += 1000.0
        if best is None or dist < best[0]:
            best = (dist, label)
    return best[1] if best is not None else None


# Figure of a picture whose caption is set apart from it --------------------------------------
# figure_label() names a finding when it is made, and the name is part of what identifies the
# finding later, so it stays as it is. figure_of() is for showing a finding: it also reads
# captions set in spaced letters ("F I G U R E  2"), schemes, and captions on the next page.

# The letters can stay partly joined ("FI G U R E 6"); a plain "Figure 6" is left to _captions().
_SPACED = re.compile(r"^(?!FIGURE)F\s?I\s?G\s?U\s?R\s?E\s+(S?\d+)\b", re.I)
_SCHEME = re.compile(r"^(?:Scheme|SCHEME)\s+(\d+)(?:[.:|]|[\u2002-\u2009]|\s+[A-Z(])")
_OPENING_WORDS = 9  # enough words to hold a spaced label and its number
TOP_OF_PAGE = 0.15  # a caption this high on the next page has no picture of its own above it
BODY_TEXT_CHARS = 200  # a text block this long is running text, not a label inside a figure


def _display_captions(page) -> list[tuple[str, tuple[float, float, float, float]]]:
    """Captions of a page that _captions() does not read, as (label, box): in spaced letters, named
    "Scheme", or a label set off by a wide space from a caption that starts in lower case."""
    raw = page.get_text("words")
    words = [(*w[:4], w[4].strip(), *w[5:]) for w in raw]
    out = []
    for i, (x0, y0, _x1, y1, word, block, line, _) in enumerate(words):
        if i and words[i - 1][5:7] == (block, line) and x0 - words[i - 1][2] < GAP_PT:
            continue
        if word[:1] not in "FfS":
            continue
        if raw[i][4] != word and (m := JOINED.match(word)):
            out.append((f"Figure {m.group(1)}", (x0, y0, x0 + CAPTION_WIDTH_PT, y1)))
            continue
        opening = " ".join(w[4] for w in raw[i:i + _OPENING_WORDS] if w[5] == block)
        for name, pattern in (("Figure", _SPACED), ("Scheme", _SCHEME)):
            if m := pattern.match(opening):
                out.append((f"{name} {m.group(1)}", (x0, y0, x0 + CAPTION_WIDTH_PT, y1)))
    return out


def figure_of(origin, page_no: int, box: tuple[float, float, float, float]) -> str | None:
    """The figure or scheme a picture on a PDF page belongs to, or None when that is not certain.

    The caption below the picture counts first, then one beside it, then one that opens the next
    page, and last one above it."""
    import pymupdf

    try:
        pdf = pymupdf.open(stream=origin, filetype="pdf") if isinstance(origin, bytes) else pymupdf.open(origin)
    except Exception:
        return None
    with pdf:
        if not 1 <= page_no <= pdf.page_count:
            return None
        page = pdf[page_no - 1]
        captions = [*_captions(origin, page_no), *_display_captions(page)]
        panel = pymupdf.Rect(box)
        centre = pymupdf.Point((panel.x0 + panel.x1) / 2, (panel.y0 + panel.y1) / 2)
        whole = abs(page.rect)
        drawn = [pymupdf.Rect(i["bbox"]) for i in page.get_image_info()]
        around = [r for r in drawn if centre in r and abs(r) < 0.98 * whole]
        figure = max(around, key=abs) if around else panel  # a panel is often part of one large image

        below = [(y0, label, x0 < figure.x1 and x1 > figure.x0) for label, (x0, y0, x1, _) in captions if y0 >= panel.y1 - 3]
        if below:
            in_column = [c for c in below if c[2]]
            return min(in_column or below)[1]
        beside = [(y0, label) for label, (_, y0, _, _) in captions if figure.y0 - 3 <= y0 <= figure.y1]
        if beside:
            return min(beside)[1]
        if page_no < pdf.page_count:
            after = pdf[page_no]
            following = [*_captions(origin, page_no + 1), *_display_captions(after)]
            if following:
                label, (_, y0, _, _) = min(following, key=lambda c: c[1][1])
                text = " ".join(page.get_text().lower().split())
                announced = "legend on next page" in text or "caption on next page" in text
                full_page = not any(len(b[4]) > BODY_TEXT_CHARS for b in page.get_text("blocks") if b[6] == 0)
                if announced or full_page or y0 < TOP_OF_PAGE * after.rect.height:
                    return label
        above = [(y1, label) for label, (_, _, _, y1) in captions if y1 <= panel.y0 + 3]
        return max(above)[1] if above else None


# Legend text -------------------------------------------------------------------------------
# A legend is returned as runs [(text, bold), ...]: panel letters are set in bold in most
# legends ("a Experimental workflow ... b Schematic ..."), which lets a reader find the part
# of the legend that describes a given panel.

MAX_LEGEND_CHARS = 4000
_SPACES = re.compile(r"\s+")
_FIG_WORD = re.compile(r"\b(?:fig(?:ure)?s?)\b\.?", re.I)


def normalise_label(label: str) -> str:
    """'Fig. 3' / 'FIGURE 3:' / 'Figure 3' -> 'figure 3', for matching labels from different sources."""
    text = _FIG_WORD.sub("figure", label.lower())
    return _SPACES.sub(" ", text).strip(" .:|")


def jats_legends(xml_path: str | Path) -> dict[str, tuple[str, list[tuple[str, bool]]]]:
    """Legends of the figures in a JATS XML file: normalised label -> (label, runs)."""
    path = Path(xml_path)
    try:
        stamp = path.stat().st_mtime
    except OSError:
        return {}
    return _jats_legends(str(path), stamp)


_ENTITY_DECL = re.compile(rb"<!\s*ENTITY\b", re.I)
MAX_XML_BYTES = 50 * 1024 * 1024


@lru_cache(maxsize=16)
def _jats_legends(path: str, _stamp: float) -> dict[str, tuple[str, list[tuple[str, bool]]]]:
    import xml.etree.ElementTree as ET

    try:
        p = Path(path)
        if p.stat().st_size > MAX_XML_BYTES:
            return {}
        raw = p.read_bytes()
        if _ENTITY_DECL.search(raw[:65536]):
            return {}
        root = ET.fromstring(raw)
    except (ET.ParseError, OSError):
        return {}
    out = {}
    for fig in root.iter():
        if _local(fig.tag) != "fig":
            continue
        label_el = next((c for c in fig if _local(c.tag) == "label"), None)
        caption = next((c for c in fig if _local(c.tag) == "caption"), None)
        if label_el is None or caption is None:
            continue
        label = _SPACES.sub(" ", "".join(label_el.itertext())).strip()
        runs: list[tuple[str, bool]] = []
        for block in caption:
            if runs:
                runs.append(("\n", False))
            _xml_runs(block, False, runs)
        runs = _tidy(runs)
        if label and runs:
            out[normalise_label(label)] = (label, runs)
    return out


def _local(tag) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _xml_runs(el, bold: bool, runs: list) -> None:
    bold = bold or _local(el.tag) in ("bold", "b")
    if el.text:
        runs.append((el.text, bold))
    for child in el:
        _xml_runs(child, bold, runs)
        if child.tail:
            runs.append((child.tail, bold))


def _tidy(runs: list[tuple[str, bool]]) -> list[tuple[str, bool]]:
    """Joined runs of the same weight, spaces collapsed (line breaks kept), length capped."""
    out: list[list] = []
    total = 0
    for text, bold in runs:
        text = text if text == "\n" else _SPACES.sub(" ", text)
        if not text or total >= MAX_LEGEND_CHARS:
            continue
        text = text[:MAX_LEGEND_CHARS - total]
        total += len(text)
        if out and out[-1][1] == bold and text != "\n" and out[-1][0] != "\n":
            out[-1][0] += text
        else:
            out.append([text, bold])
    return [(t, b) for t, b in out if t.strip() or t == "\n"]


def pdf_legend(origin, page_no: int, label: str) -> list[tuple[str, bool]] | None:
    """The legend of the figure with this label on a PDF page: the text block the caption
    starts in, from the label on, and the blocks right below it in the same column."""
    if origin is None:
        return None
    start = next((box for lab, box in _captions(origin, page_no) if lab == label), None)
    if start is None:
        return None
    key = _file_key(origin)
    if key is None:
        return list(_read_pdf_legend(origin, page_no, start))
    return list(_pdf_legend_cached(key[0], key[1], page_no, start))


@lru_cache(maxsize=64)
def _pdf_legend_cached(path: str, _stamp: float, page_no: int, start) -> tuple[tuple[str, bool], ...]:
    return _read_pdf_legend(path, page_no, start)


def _read_pdf_legend(origin, page_no: int, start) -> tuple[tuple[str, bool], ...]:
    import pymupdf

    try:
        pdf = pymupdf.open(stream=origin, filetype="pdf") if isinstance(origin, bytes) else pymupdf.open(origin)
    except Exception:
        return ()
    with pdf:
        blocks = [b for b in pdf[page_no - 1].get_text("dict")["blocks"] if b.get("type") == 0]
    sx0, sy0 = start[0], start[1]
    first = next((k for k, b in enumerate(blocks)
                  if b["bbox"][0] - 2 <= sx0 <= b["bbox"][2] and b["bbox"][1] - 2 <= sy0 <= b["bbox"][3]), None)
    if first is None:
        return ()
    runs: list[tuple[str, bool]] = []
    left, bottom = blocks[first]["bbox"][0], blocks[first]["bbox"][3]
    line_h = max(6.0, min(14.0, _line_height(blocks[first])))
    for k, block in enumerate(blocks[first:], start=first):
        if k > first:
            x0, y0 = block["bbox"][0], block["bbox"][1]
            if abs(x0 - left) > 12 or y0 - bottom > 1.6 * line_h or y0 < bottom - 2:
                break
            text = " ".join(s["text"] for line in block["lines"] for s in line["spans"]).strip()
            if JOINED.match(text.split(" ")[0] if text else "") or _starts_caption(text):
                break  # the next figure's caption
            bottom = block["bbox"][3]
            runs.append(("\n", False))
        for line in block["lines"]:
            for span in line["spans"]:
                if k == first and span["bbox"][3] < sy0 - 1:
                    continue  # text of the block above the caption's first line
                if k == first and abs(span["bbox"][1] - sy0) < 2 and span["bbox"][2] < sx0 + 1:
                    continue  # words before the label on its line (another column)
                runs.append((span["text"], bool(span["flags"] & 16)))
            runs.append((" ", False))
    return tuple(_tidy(runs))


def _line_height(block) -> float:
    lines = block["lines"]
    if len(lines) < 2:
        return block["bbox"][3] - block["bbox"][1]
    return (lines[-1]["bbox"][1] - lines[0]["bbox"][1]) / (len(lines) - 1)


def _starts_caption(text: str) -> bool:
    words = text.split(" ")
    return len(words) > 1 and bool(LABEL.match(words[0])) and bool(NUMBER.match(words[1]))


def figure_legend(path: str | Path, fmt: str, page_no: int | None, box, label: str | None) -> dict | None:
    """The legend of the figure a finding points at: from the article's JATS XML when there is
    one (the paper itself, or `article.xml` / `*.nxml` beside its PDF), else from the caption on
    the PDF page. {"label", "runs", "source"} or None."""
    path = Path(path)
    if label is None and fmt == "pdf" and page_no and box:
        label = figure_label(path, page_no, box)
    xml = path if fmt == "jats" else next((p for p in [path.with_name("article.xml"), *path.parent.glob("*.nxml")]
                                           if p.is_file()), None) if fmt == "pdf" else None
    if xml is not None and label:
        found = jats_legends(xml).get(normalise_label(label))
        if found:
            return {"label": found[0], "runs": found[1], "source": "article XML"}
    if fmt == "pdf" and page_no and label:
        first_found: tuple[int, list[tuple[str, bool]]] | None = None
        # captions sometimes sit on the next or previous page; a continued figure ("Figure 4. Cont.")
        # has its full legend on an earlier page
        for page in (page_no, page_no + 1, page_no - 1, page_no - 2, page_no - 3, page_no - 4):
            if page < 1 or not (runs := pdf_legend(path, page, label)):
                continue
            if first_found is None:
                first_found = (page, runs)
            if not _continued(runs):
                return {"label": label, "runs": runs, "source": f"PDF, page {page}"}
        if first_found is not None:
            return {"label": label, "runs": first_found[1], "source": f"PDF, page {first_found[0]}"}
    return None


_CONTINUED = re.compile(r"\(?\b(?:cont(?:inued|\.|'d)?|continuation)\b\.?\)?\.?$", re.I)
_CAPTION_PREFIX = re.compile(r"^(?:(?:Supplementary|Extended\s+Data)\s+)?(?:Fig(?:ure)?s?\.?)\s*S?\d+[.:|]?\s*", re.I)


def _continued(runs: list[tuple[str, bool]]) -> bool:
    """A caption that only says the figure continues: 'Figure 4. Cont.', 'Fig. 2 (continued)'."""
    text = "".join(t for t, _ in runs).strip()
    rest = _CAPTION_PREFIX.sub("", text, count=1)  # without the label
    return len(rest) < 40 and bool(_CONTINUED.search(rest)) or len(rest) < 3
