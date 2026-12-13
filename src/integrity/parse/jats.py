# SPDX-License-Identifier: AGPL-3.0-or-later
"""JATS XML parser (PubMed Central and most publishers' full-text XML).

Body paragraphs, captions and back matter (acknowledgements, declarations, footnotes) become
text blocks; formulas are left out. The reference list becomes structured entries: title, DOI,
PMID and year come from their own elements, which makes the reference check more reliable
than reading a PDF's reference section.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

from ..model import BibEntry, Block, DataSeries, Document

_SKIP = {"math", "tex-math", "inline-formula", "disp-formula", "alternatives", "graphic", "inline-graphic",
         "object-id", "label"}
_BLOCK_TAGS = {"p", "title", "caption", "def", "td", "th", "list-item", "fn"}
_SEP_TAGS = _BLOCK_TAGS | {"sec", "app", "abstract", "article-title", "tr"}
_WS = re.compile(r"\s+")
_ENTITY_DECL = re.compile(rb"<!\s*ENTITY\b", re.I)
MAX_XML_BYTES = 50 * 1024 * 1024
MAX_DEPTH = 200


def _local(tag) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _text(el: ET.Element | None) -> str:
    """Text of an element without formulas, with spaces between block child elements."""
    if el is None:
        return ""
    parts: list[str] = []

    def walk(node: ET.Element, depth: int) -> None:
        tag = _local(node.tag)
        if tag in _SKIP or depth > MAX_DEPTH:
            return
        sep = tag in _SEP_TAGS
        if sep and parts:
            parts.append(" ")
        if node.text:
            parts.append(node.text)
        for child in node:
            walk(child, depth + 1)
            if child.tail:
                parts.append(child.tail)
        if sep and parts:
            parts.append(" ")

    if el.text and _local(el.tag) not in _SKIP:
        parts.append(el.text)
    for child in el:
        walk(child, 1)
        if child.tail:
            parts.append(child.tail)
    return _WS.sub(" ", "".join(parts)).strip()


def _find(el: ET.Element, name: str) -> ET.Element | None:
    for node in el.iter():
        if _local(node.tag) == name:
            return node
    return None


def _children(el: ET.Element, name: str) -> list[ET.Element]:
    return [c for c in el if _local(c.tag) == name]


def parse_jats(path: Path) -> Document:
    if path.stat().st_size > MAX_XML_BYTES:
        raise ValueError(f"XML file larger than {MAX_XML_BYTES // (1024 * 1024)} MB")
    raw = path.read_bytes()
    if _ENTITY_DECL.search(raw[:65536]):
        raise ValueError("XML entity declarations are not permitted")
    root = ET.fromstring(raw)
    doc = Document(path=str(path), format="jats")
    front = _find(root, "article-meta")
    if front is not None:
        doc.title = _text(_find(front, "article-title")) or None
        for art_id in _children(front, "article-id"):
            if art_id.get("pub-id-type") == "doi" and (art_id.text or "").strip():
                doc.metadata["doi"] = (art_id.text or "").strip()
                break
        doc.metadata["article_type"] = root.get("article-type") or next(
            (el.get("article-type") for el in root.iter() if _local(el.tag) == "article" and el.get("article-type")), None)
        doc.metadata["related_articles"] = [
            {"type": rel.get("related-article-type") or "", "kind": rel.get("ext-link-type") or "",
             "id": next((v for k, v in rel.attrib.items() if _local(k) == "href"), "").strip()}
            for rel in _children(front, "related-article")]
        doc.metadata["affiliations"] = [t for t in (_text(el) for el in front.iter() if _local(el.tag) == "aff") if t][:60]
        abstract = _find(front, "abstract")
        if abstract is not None:
            doc.abstract = _text(abstract)
            doc.blocks.append(Block(text=doc.abstract, section="body", source="abstract"))
    body = _find(root, "body")
    if body is not None:
        _blocks(body, doc, "body", [])
        _extract_tables(body, doc)
    back = _find(root, "back")
    if back is not None:
        for child in back:
            if _local(child.tag) == "ref-list":
                continue
            _blocks(child, doc, "body", [_text(_find(child, "title")) or _local(child.tag)])
            _extract_tables(child, doc)
        for ref_list in back.iter():
            if _local(ref_list.tag) == "ref-list":
                for ref in _children(ref_list, "ref"):
                    entry = _reference(ref)
                    if entry:
                        doc.bib_entries.append(entry)
    for entry in doc.bib_entries:
        doc.blocks.append(Block(text=entry.text, section="references", source="reference list"))
    return doc


def _blocks(el: ET.Element, doc: Document, section: str, heading: list[str], depth: int = 0) -> None:
    """One block per paragraph-like element, labelled with the section headings above it."""
    if depth > MAX_DEPTH:
        return
    for child in el:
        tag = _local(child.tag)
        if tag in _SKIP or tag == "ref-list":
            continue
        if tag == "sec" or tag == "app":
            title = _text(next(iter(_children(child, "title")), None))
            _blocks(child, doc, "appendix" if tag == "app" or section == "appendix" else section,
                    heading + [title], depth + 1)
        elif tag in _BLOCK_TAGS and not any(_local(c.tag) in ("p", "sec") for c in child):
            text = _text(child)
            if text:  # section titles too: a heading can be the very text a check looks for
                doc.blocks.append(Block(text=text, section=section, source=" › ".join(h for h in heading if h) or None))
        else:
            _blocks(child, doc, section, heading, depth + 1)


def _extract_tables(root: ET.Element, doc: Document) -> None:
    """Extract numeric columns and rows from JATS `<table>` elements into `doc.series`."""
    tbl_idx = 0
    for el in root.iter():
        if _local(el.tag) != "table":
            continue
        tbl_idx += 1
        rows: list[list[float | None]] = []
        for tr in el.iter():
            if _local(tr.tag) != "tr":
                continue
            vals: list[float | None] = []
            for cell in tr:
                if _local(cell.tag) not in ("td", "th"):
                    continue
                txt = _text(cell).replace(",", "").strip()
                try:
                    num = float(txt) if txt and len(txt) <= 40 else None
                except ValueError:
                    num = None
                vals.append(num if (num is not None and num == num and abs(num) != float("inf")) else None)
            if vals:
                rows.append(vals)
        if not rows:
            continue
        # Numeric rows
        for r_idx, row in enumerate(rows, start=1):
            nums = [v for v in row if v is not None]
            if len(nums) >= 8:
                doc.series.append(
                    DataSeries(values=nums[:256], kind="table_row", source=f"Table {tbl_idx}, row {r_idx}")
                )
        # Numeric columns
        max_cols = max(len(r) for r in rows)
        for c_idx in range(max_cols):
            col_vals: list[float] = []
            for row in rows:
                v = row[c_idx] if c_idx < len(row) else None
                if v is not None:
                    col_vals.append(v)
                else:
                    if len(col_vals) >= 8:
                        doc.series.append(
                            DataSeries(values=col_vals[:256], kind="table_col", source=f"Table {tbl_idx}, col {c_idx + 1}")
                        )
                    col_vals = []
            if len(col_vals) >= 8:
                doc.series.append(
                    DataSeries(values=col_vals[:256], kind="table_col", source=f"Table {tbl_idx}, col {c_idx + 1}")
                )


def _reference(ref: ET.Element) -> BibEntry | None:
    cite = None
    for name in ("element-citation", "mixed-citation", "citation", "nlm-citation"):
        cite = _find(ref, name)
        if cite is not None:
            break
    if cite is None:
        return None
    fields: dict[str, str] = {}
    title = _find(cite, "article-title")
    if title is None:
        title = _find(cite, "chapter-title")
    title_from_source = False
    if title is not None and _text(title):
        fields["title"] = _text(title)
    elif cite.get("publication-type") == "book" and _find(cite, "source") is not None:
        fields["title"] = _text(_find(cite, "source"))
        title_from_source = True
    for pub_id in cite.iter():
        if _local(pub_id.tag) == "pub-id":
            kind = (pub_id.get("pub-id-type") or "").lower()
            value = (pub_id.text or "").strip()
            if kind == "doi" and value:
                fields["doi"] = value
            elif kind == "pmid" and value.isdigit():
                fields["pmid"] = value
            elif kind == "arxiv" and value:
                fields["eprint"], fields["eprinttype"] = value, "arxiv"
    year = _find(cite, "year")
    if year is not None and _text(year):
        fields["year"] = _text(year)
    if _local(cite.tag) == "mixed-citation":
        text = _text(cite)
    else:  # element-citation: build the printed form from its parts
        names = []
        for n in cite.iter():
            if _local(n.tag) in ("name", "string-name"):
                sur = _find(n, "surname")
                giv = _find(n, "given-names")
                if sur is not None:
                    full = _text(sur) + (" " + _text(giv) if giv is not None else "")
                else:
                    full = _text(n)
                if full:
                    names.append(full)
        collab = [_text(c) for c in cite.iter() if _local(c.tag) == "collab"]
        src_el = _find(cite, "source")
        venue = _text(src_el) if ("title" in fields and not title_from_source and src_el is not None) else ""
        parts = [", ".join(names + collab), f"({fields['year']})" if "year" in fields else "",
                 fields.get("title", ""), venue,
                 _text(_find(cite, "volume")), _text(_find(cite, "fpage"))]
        text = ". ".join(p for p in parts if p)
        if "doi" in fields:
            text += f". doi:{fields['doi']}"
    text = _WS.sub(" ", text).strip()
    return BibEntry(text=text, source="reference list", fields=fields) if text else None
