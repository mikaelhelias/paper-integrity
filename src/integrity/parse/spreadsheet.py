# SPDX-License-Identifier: AGPL-3.0-or-later
"""Spreadsheet and delimited Source Data parser (.xlsx, .csv, .tsv) using Python stdlib only.

Extracts numeric columns and rows as `DataSeries` for PRNG/synthetic-data and numerical checks,
and records sheet names, column headers, and text rows as `Block` entries so simulation/methods
context can still be inspected. Enforces zip-bomb and XXE guards matching `parse.docx`.
"""
from __future__ import annotations

import csv
import io
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from ..model import Block, DataSeries, Document

MAX_FILE_BYTES = 25 * 1024 * 1024
MAX_ARCHIVE_BYTES = 100 * 1024 * 1024
MAX_XML_BYTES = 30 * 1024 * 1024
MAX_ZIP_MEMBERS = 2000
MAX_SHEETS = 50
MAX_ROWS = 50_000
MAX_COLS = 256
MAX_SERIES_PER_FILE = 2000
MIN_SERIES_LEN = 8
MAX_SERIES_LEN = 512
MAX_TEXT_BLOCKS = 300

_ENTITY_DECL = re.compile(rb"<!\s*ENTITY\b", re.I)
_CELL_REF = re.compile(r"^([A-Za-z]{1,3})(\d+)$")
_WS = re.compile(r"\s+")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _col_to_index(col: str) -> int:
    idx = 0
    for ch in col.upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _index_to_col(idx: int) -> str:
    out: list[str] = []
    n = idx + 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out.append(chr(ord("A") + rem))
    return "".join(reversed(out))


def _parse_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s or len(s) > 40:
        return None
    # Strip trailing percent or thousands commas only when unambiguous
    if "," in s and "." in s:
        s = s.replace(",", "")
    try:
        v = float(s)
    except ValueError:
        return None
    if not math.isfinite(v):
        return None
    return v


def _read_xml(zf: zipfile.ZipFile, name: str) -> ET.Element | None:
    try:
        info = zf.getinfo(name)
    except KeyError:
        return None
    if info.file_size > MAX_XML_BYTES:
        raise ValueError(f"{name} larger than {MAX_XML_BYTES // (1024 * 1024)} MB")
    with zf.open(info) as fh:
        raw = fh.read(MAX_XML_BYTES + 1)
    if len(raw) > MAX_XML_BYTES:
        raise ValueError(f"{name} larger than {MAX_XML_BYTES // (1024 * 1024)} MB")
    if _ENTITY_DECL.search(raw[:65536]):
        raise ValueError(f"{name}: XML entity declarations are not permitted")
    return ET.fromstring(raw)


def _shared_strings(zf: zipfile.ZipFile) -> list[str]:
    root = _read_xml(zf, "xl/sharedStrings.xml")
    if root is None:
        return []
    out: list[str] = []
    for si in root:
        if _local(si.tag) != "si":
            continue
        parts: list[str] = []
        for node in si.iter():
            if _local(node.tag) == "t" and node.text:
                parts.append(node.text)
        out.append("".join(parts))
    return out


def _workbook_sheets(zf: zipfile.ZipFile) -> list[tuple[str, str]]:
    """Return [(sheet_name, zip_member_path), ...] in workbook order."""
    wb = _read_xml(zf, "xl/workbook.xml")
    if wb is None:
        return []
    rels_map: dict[str, str] = {}
    rels = _read_xml(zf, "xl/_rels/workbook.xml.rels")
    if rels is not None:
        for rel in rels:
            if _local(rel.tag) != "Relationship":
                continue
            rid = rel.attrib.get("Id")
            target = rel.attrib.get("Target")
            if rid and target:
                clean = target.lstrip("/")
                if not clean.startswith("xl/"):
                    clean = "xl/" + clean
                rels_map[rid] = clean

    sheets: list[tuple[str, str]] = []
    for el in wb.iter():
        if _local(el.tag) != "sheet":
            continue
        name = el.attrib.get("name") or f"Sheet{len(sheets) + 1}"
        rid = None
        for k, v in el.attrib.items():
            if _local(k) == "id":
                rid = v
                break
        target = rels_map.get(rid or "")
        if target and target in zf.namelist():
            sheets.append((name, target))
        if len(sheets) >= MAX_SHEETS:
            break
    if not sheets:
        for member in sorted(zf.namelist()):
            if member.startswith("xl/worksheets/sheet") and member.endswith(".xml"):
                sheets.append((Path(member).stem, member))
                if len(sheets) >= MAX_SHEETS:
                    break
    return sheets


def _parse_sheet_grid(root: ET.Element, sst: list[str]) -> list[list[str]]:
    """Parse an OOXML worksheet into a dense list of row strings (capped at MAX_ROWS x MAX_COLS)."""
    rows_out: list[list[str]] = []
    sheet_data = None
    for el in root:
        if _local(el.tag) == "sheetData":
            sheet_data = el
            break
    if sheet_data is None:
        return rows_out

    for row_el in sheet_data:
        if _local(row_el.tag) != "row":
            continue
        if len(rows_out) >= MAX_ROWS:
            break
        cells: dict[int, str] = {}
        next_col = 0
        for c_el in row_el:
            if _local(c_el.tag) != "c":
                continue
            ref = c_el.attrib.get("r", "")
            m = _CELL_REF.match(ref)
            col_idx = _col_to_index(m.group(1)) if m else next_col
            next_col = col_idx + 1
            if col_idx < 0 or col_idx >= MAX_COLS:
                continue
            ctype = c_el.attrib.get("t", "n")
            val = ""
            if ctype == "inlineStr":
                parts = [n.text for n in c_el.iter() if _local(n.tag) == "t" and n.text]
                val = "".join(parts)
            else:
                v_el = None
                for child in c_el:
                    if _local(child.tag) == "v":
                        v_el = child
                        break
                if v_el is not None and v_el.text is not None:
                    raw = v_el.text
                    if ctype == "s":
                        try:
                            idx = int(raw)
                            val = sst[idx] if 0 <= idx < len(sst) else ""
                        except ValueError:
                            val = ""
                    else:
                        val = raw
            if val != "":
                cells[col_idx] = val
        if not cells:
            rows_out.append([])
            continue
        width = min(MAX_COLS, max(cells) + 1)
        row_list = [""] * width
        for ci, cv in cells.items():
            if ci < width:
                row_list[ci] = cv
        rows_out.append(row_list)
    return rows_out


def _extract_grid_series(
    grid: list[list[str]],
    sheet_label: str,
    series_out: list[DataSeries],
    blocks_out: list[Block],
) -> None:
    """Extract contiguous numeric columns and rows plus descriptive header/text blocks."""
    if not grid:
        return
    if len(blocks_out) < MAX_TEXT_BLOCKS:
        blocks_out.append(Block(text=f"Sheet: {sheet_label}", section="body", source=sheet_label))

    # Record non-numeric text/header rows for context (e.g., simulation labels, legends)
    max_cols = min(MAX_COLS, max((len(r) for r in grid), default=0))
    headers: dict[int, str] = {}
    for r_idx, row in enumerate(grid):
        text_cells = [c.strip() for c in row if c.strip() and _parse_float(c) is None]
        if text_cells:
            if r_idx < 5:
                for c_idx, cell in enumerate(row):
                    if c_idx not in headers and cell.strip() and _parse_float(cell) is None:
                        headers[c_idx] = _WS.sub(" ", cell.strip())[:60]
            if len(blocks_out) < MAX_TEXT_BLOCKS:
                line_text = " | ".join(text_cells[:16])[:500]
                blocks_out.append(
                    Block(text=line_text, section="body", source=f"{sheet_label}, row {r_idx + 1}")
                )

    # 1. Extract contiguous numeric runs along each column
    for c_idx in range(max_cols):
        if len(series_out) >= MAX_SERIES_PER_FILE:
            break
        run_vals: list[float] = []
        run_start = 0

        def _flush_col(start_r: int, vals: list[float], ci: int = c_idx) -> None:
            if len(vals) < MIN_SERIES_LEN or len(series_out) >= MAX_SERIES_PER_FILE:
                return
            col_name = _index_to_col(ci)
            hdr = headers.get(ci)
            src = f"{sheet_label}!{col_name}{start_r + 1}:{col_name}{start_r + len(vals)}"
            if hdr:
                src += f" ({hdr})"
            series_out.append(
                DataSeries(values=vals[:MAX_SERIES_LEN], kind="spreadsheet_col", source=src)
            )

        for r_idx, row in enumerate(grid):
            cell = row[c_idx] if c_idx < len(row) else ""
            num = _parse_float(cell)
            if num is not None:
                if not run_vals:
                    run_start = r_idx
                run_vals.append(num)
            else:
                if run_vals:
                    _flush_col(run_start, run_vals)
                    run_vals = []
        if run_vals:
            _flush_col(run_start, run_vals)

    # 2. Extract contiguous numeric runs along each row (e.g. wide-format time series / gene tables)
    for r_idx, row in enumerate(grid):
        if len(series_out) >= MAX_SERIES_PER_FILE:
            break
        row_label = ""
        if row and row[0].strip() and _parse_float(row[0]) is None:
            row_label = _WS.sub(" ", row[0].strip())[:60]
        run_vals_r: list[float] = []
        run_start_c = 0

        def _flush_row(start_c: int, vals: list[float], ri: int = r_idx, lbl: str = row_label) -> None:
            if len(vals) < MIN_SERIES_LEN or len(series_out) >= MAX_SERIES_PER_FILE:
                return
            src = f"{sheet_label}!{_index_to_col(start_c)}{ri + 1}:{_index_to_col(start_c + len(vals) - 1)}{ri + 1}"
            if lbl:
                src += f" ({lbl})"
            series_out.append(
                DataSeries(values=vals[:MAX_SERIES_LEN], kind="spreadsheet_row", source=src)
            )

        for c_idx, cell in enumerate(row):
            num = _parse_float(cell)
            if num is not None:
                if not run_vals_r:
                    run_start_c = c_idx
                run_vals_r.append(num)
            else:
                if run_vals_r:
                    _flush_row(run_start_c, run_vals_r)
                    run_vals_r = []
        if run_vals_r:
            _flush_row(run_start_c, run_vals_r)


def _decode_text(raw: bytes) -> str:
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def is_xlsx(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path, "r") as zf:
            return "xl/workbook.xml" in zf.namelist()
    except (OSError, zipfile.BadZipFile):
        return False


def parse_spreadsheet(path: Path) -> Document:
    """Parse an .xlsx, .csv, or .tsv source-data file into a `Document`."""
    from . import ParseError

    doc = Document(path=str(path), format="spreadsheet", title=path.name)
    suffix = path.suffix.lower()
    if suffix == ".xlsx" or is_xlsx(path):
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise ParseError(f"cannot stat spreadsheet: {exc}") from exc
        if size > MAX_ARCHIVE_BYTES:
            raise ParseError(f"XLSX archive exceeds {MAX_ARCHIVE_BYTES // (1024 * 1024)} MB")
        try:
            with zipfile.ZipFile(path, "r") as zf:
                infos = zf.infolist()
                if len(infos) > MAX_ZIP_MEMBERS:
                    raise ParseError(f"XLSX archive has more than {MAX_ZIP_MEMBERS} members")
                sst = _shared_strings(zf)
                sheets = _workbook_sheets(zf)
                if not sheets:
                    raise ParseError("XLSX workbook contains no readable worksheets")
                for name, member in sheets:
                    try:
                        root = _read_xml(zf, member)
                    except (ValueError, ET.ParseError) as exc:
                        doc.warnings.append(f"sheet {name}: {exc}")
                        continue
                    if root is None:
                        continue
                    grid = _parse_sheet_grid(root, sst)
                    _extract_grid_series(grid, name, doc.series, doc.blocks)
        except ParseError:
            raise
        except (OSError, zipfile.BadZipFile, ET.ParseError, ValueError) as exc:
            raise ParseError(f"cannot read XLSX: {exc}") from exc
        return doc

    # Delimited text (.csv / .tsv)
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise ParseError(f"cannot stat data file: {exc}") from exc
    if size > MAX_FILE_BYTES:
        raise ParseError(f"data file exceeds {MAX_FILE_BYTES // (1024 * 1024)} MB")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ParseError(f"cannot read data file: {exc}") from exc
    text = _decode_text(raw)
    if suffix == ".tsv":
        delim = "\t"
    else:
        sample = text[:8192]
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",\t;")
            delim = dialect.delimiter
        except csv.Error:
            delim = "\t" if sample.count("\t") > sample.count(",") else ","
    reader = csv.reader(io.StringIO(text), delimiter=delim)
    grid = []
    for row in reader:
        if len(grid) >= MAX_ROWS:
            break
        grid.append(row[:MAX_COLS])
    _extract_grid_series(grid, path.name, doc.series, doc.blocks)
    return doc
