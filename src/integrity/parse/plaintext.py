# SPDX-License-Identifier: AGPL-3.0-or-later
"""Plain-text parser (pasted text, extracted full text)."""
from __future__ import annotations

import re
from pathlib import Path

from ..model import Block, Document
from ..textutil import join_lines

_HEADING_REFS = re.compile(r"^\s*(?:\d+\.?)?\s*(?:references|bibliography|literature cited)\s*$", re.I)
_PARA_SPLIT = re.compile(r"\n[ \t]*\n")
MAX_TEXT_BYTES = 50 * 1024 * 1024


def parse_text(path: Path) -> Document:
    from . import ParseError

    if path.stat().st_size > MAX_TEXT_BYTES:
        raise ParseError(f"text file larger than {MAX_TEXT_BYTES // (1024 * 1024)} MB")
    raw = path.read_bytes()
    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    doc = Document(path=str(path), format="text")
    section = "body"
    line_no = 1
    for para in _PARA_SPLIT.split(text):
        start = line_no
        line_no += para.count("\n") + 2
        lines = para.split("\n")
        if not para.strip():
            continue
        if _HEADING_REFS.match(lines[0]):
            section = "references"
        doc.blocks.append(Block(text=join_lines(lines), section=section, source=f"line {start}"))
    if doc.blocks:
        first = doc.blocks[0].text
        doc.title = first[:300] if len(first) < 300 else None
    return doc
