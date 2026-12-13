# SPDX-License-Identifier: AGPL-3.0-or-later
"""LaTeX source parser (a .tex file, a folder, or an arXiv source archive).

Archives are read in memory; nothing is extracted to disk. The parser records
readable paragraphs, `%` comments, and text that LaTeX commands make invisible
in the compiled PDF (white colour, near-zero size or opacity, invisible
rendering mode, phantom boxes).
"""
from __future__ import annotations

import bisect
import gzip
import io
import re
import tarfile
import unicodedata
import zlib
from pathlib import Path

from ..model import BibEntry, Block, Comment, DataSeries, Document, TextSpan
from ..textutil import contrast, letters, line_at, line_offsets, normalize

MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_TOTAL_BYTES = 50 * 1024 * 1024
MAX_ARCHIVE_BYTES = 200 * 1024 * 1024
MAX_TAR_MEMBERS = 5000
_SOURCE_SUFFIXES = (".tex", ".bbl", ".ltx", ".bib")
_PT_PER = {"pt": 1.0, "bp": 1.00375, "mm": 2.84528, "cm": 28.4528, "in": 72.27, "em": 10.0, "ex": 4.3, "sp": 1 / 65536}
_WIDTH_MACROS = re.compile(r"\\(?:textwidth|linewidth|columnwidth|hsize|paperwidth)")


# Loading ----------------------------------------------------------------------

def _decode(raw: bytes) -> str:
    """UTF-8 when the file is valid UTF-8, otherwise Windows-1252/Latin-1 (older .tex and .bbl files)."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = raw.decode("cp1252")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _safe_gzip_read(raw: bytes, limit: int) -> bytes:
    with gzip.GzipFile(fileobj=io.BytesIO(raw)) as gz:
        return gz.read(limit + 1)


def _load_files(path: Path, warnings: list[str]) -> list[tuple[str, str]]:
    files: list[tuple[str, str]] = []
    total = 0
    capped = False

    def add(name: str, raw: bytes) -> bool:
        nonlocal total, capped
        if len(raw) > MAX_FILE_BYTES:
            warnings.append(f"{name}: skipped, larger than {MAX_FILE_BYTES // (1024 * 1024)} MB")
            return True
        if total + len(raw) > MAX_TOTAL_BYTES:
            if not capped:
                warnings.append(f"{name}: skipped, source total over {MAX_TOTAL_BYTES // (1024 * 1024)} MB")
                capped = True
            return False
        total += len(raw)
        files.append((name, _decode(raw)))
        return True

    if path.is_dir():
        root = path.resolve()
        for p in sorted(path.rglob("*")):
            if p.is_symlink() or not p.is_file() or p.suffix.lower() not in _SOURCE_SUFFIXES:
                continue
            try:
                if not p.resolve().is_relative_to(root):
                    continue
                size = p.stat().st_size
            except OSError:
                continue
            rel = p.relative_to(path).as_posix()
            if size > MAX_FILE_BYTES:
                warnings.append(f"{rel}: skipped, larger than {MAX_FILE_BYTES // (1024 * 1024)} MB")
                continue
            if not add(rel, p.read_bytes()):
                break
        return files

    if path.stat().st_size > MAX_ARCHIVE_BYTES:
        warnings.append(f"{path.name}: skipped, archive larger than {MAX_ARCHIVE_BYTES // (1024 * 1024)} MB")
        return files
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        try:
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
                return _from_tar(tar, add, files, warnings)
        except tarfile.TarError:
            try:
                data = _safe_gzip_read(raw, MAX_FILE_BYTES)
            except (OSError, EOFError, zlib.error):
                return files
            add(path.name.removesuffix(".gz") or "main.tex", data)
            return files
    try:
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tar:
            return _from_tar(tar, add, files, warnings)
    except tarfile.TarError:
        add(path.name, raw)
        return files


def _from_tar(tar: tarfile.TarFile, add, files, warnings: list[str] | None = None):
    seen = 0
    for member in tar:
        seen += 1
        if seen > MAX_TAR_MEMBERS:
            if warnings is not None:
                warnings.append(f"archive truncated after {MAX_TAR_MEMBERS} entries")
            break
        if member.isfile() and member.name.lower().endswith(_SOURCE_SUFFIXES):
            fh = tar.extractfile(member)
            if fh is not None:
                if not add(member.name, fh.read(MAX_FILE_BYTES + 1)):
                    break
    return files


def _load_figures(path: Path, warnings: list[str]):
    """Image files (and PDF figures) in a source folder or archive, read in memory."""
    from ..images import IMAGE_SUFFIXES, _Budget, file_figures

    suffixes = IMAGE_SUFFIXES + (".pdf",)
    budget = _Budget()
    out = []
    max_fig = MAX_FILE_BYTES * 8
    if path.is_dir():
        root = path.resolve()
        for p in sorted(path.rglob("*")):
            if p.is_symlink() or not p.is_file() or p.suffix.lower() not in suffixes:
                continue
            try:
                if not p.resolve().is_relative_to(root) or p.stat().st_size > max_fig:
                    continue
                data = p.read_bytes()
            except OSError:
                continue
            out.extend(file_figures(p.relative_to(path).as_posix(), data, budget, warnings))
        return out
    try:
        with tarfile.open(path, mode="r:*") as tar:
            seen = 0
            for member in tar:
                seen += 1
                if seen > MAX_TAR_MEMBERS:
                    break
                if member.isfile() and member.name.lower().endswith(suffixes) and member.size <= max_fig:
                    fh = tar.extractfile(member)
                    if fh is not None:
                        data = fh.read(max_fig + 1)
                        if len(data) <= max_fig:
                            out.extend(file_figures(member.name, data, budget, warnings))
    except (tarfile.TarError, OSError):
        pass  # a single .tex file (plain or gzipped) has no images
    return out


def _load_vector_figures(path: Path, code: str, warnings: list[str]) -> list[DataSeries]:
    """Extract vector plot DataSeries from .pdf and .svg figures in a LaTeX folder or archive."""
    from .vectors import extract_pdf_bytes_vectors, extract_svg_bytes_vectors

    def stem(name: str) -> str:
        name = name.strip().replace("\\", "/").lstrip("./").lower()
        return re.sub(r"\.(?:png|jpe?g|jp2|tiff?|bmp|gif|pdf|eps|svg)$", "", name)

    wanted = {stem(m.group(1)) for m in _INCLUDE.finditer(code)}

    def is_included(name: str) -> bool:
        if not wanted:
            return True
        s = stem(name)
        return any(s == w or s.endswith("/" + w) for w in wanted)

    suffixes = (".pdf", ".svg")
    max_fig = MAX_FILE_BYTES * 4
    max_files = 60
    raw_items: list[tuple[str, bytes]] = []
    if path.is_dir():
        root = path.resolve()
        for p in sorted(path.rglob("*")):
            if len(raw_items) >= max_files:
                break
            if p.is_symlink() or not p.is_file() or p.suffix.lower() not in suffixes:
                continue
            try:
                if not p.resolve().is_relative_to(root) or p.stat().st_size > max_fig:
                    continue
                rel = p.relative_to(path).as_posix()
                raw_items.append((rel, p.read_bytes()))
            except OSError:
                continue
    else:
        try:
            with tarfile.open(path, mode="r:*") as tar:
                seen = 0
                for member in tar:
                    seen += 1
                    if seen > MAX_TAR_MEMBERS or len(raw_items) >= max_files:
                        break
                    if member.isfile() and member.name.lower().endswith(suffixes) and member.size <= max_fig:
                        fh = tar.extractfile(member)
                        if fh is not None:
                            data = fh.read(max_fig + 1)
                            if len(data) <= max_fig:
                                raw_items.append((member.name, data))
        except (tarfile.TarError, OSError):
            return []

    kept = [(n, b) for n, b in raw_items if is_included(n)] or raw_items
    out: list[DataSeries] = []
    for name, data in kept:
        try:
            if name.lower().endswith(".svg"):
                out.extend(extract_svg_bytes_vectors(data, name))
            else:
                out.extend(extract_pdf_bytes_vectors(data, name))
        except Exception as exc:
            warnings.append(f"{name}: vector extraction failed ({exc})")
    return out


_INCLUDE = re.compile(r"\\includegraphics\*?\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}")


def _included(figures, code: str):
    """The figures the paper includes; sources often hold unused or older versions of images.
    All of them when no \\includegraphics name matches a file."""
    def stem(name: str) -> str:
        name = name.strip().replace("\\", "/").lstrip("./").lower()
        return re.sub(r"\.(?:png|jpe?g|jp2|tiff?|bmp|gif|pdf|eps)$", "", name)

    wanted = {stem(m.group(1)) for m in _INCLUDE.finditer(code)}
    if not wanted:
        return figures

    def used(fig) -> bool:
        name = stem(fig.source or "")
        return any(name == w or name.endswith("/" + w) for w in wanted)

    kept = [f for f in figures if used(f)]
    return kept or figures


# Helpers ----------------------------------------------------------------------

_COMMENT = re.compile(r"(?<!\\)(?:\\\\)*%")


def _split_comments(text: str) -> tuple[str, list[tuple[int, str]]]:
    """Return code with comments blanked (line structure kept) and (line, comment) pairs."""
    code_lines, comments = [], []
    for n, line in enumerate(text.split("\n"), start=1):
        m = _COMMENT.search(line)
        if m:
            pct = m.end() - 1
            comments.append((n, line[m.end():].strip()))
            line = line[:pct]
        code_lines.append(line)
    return "\n".join(code_lines), comments


_FILE_ARGUMENT = re.compile(r"\\[A-Za-z]+\*?\s*\{([^{}]+)\}")


def _pulled_in(body: str, files: list[tuple[str, str]]) -> str:
    """The text of the source files that a passage only pulls in, by \\input{sections/abstract}
    or by a project macro such as \\includesection{00_abstract}."""
    out = []
    for arg in _FILE_ARGUMENT.findall(body):
        want = arg.strip().replace("\\", "/").removesuffix(".tex")
        for name, code in files:
            stem = name.replace("\\", "/").removesuffix(".tex")
            if stem == want or stem.endswith("/" + want) or stem.rsplit("/", 1)[-1] == want.rsplit("/", 1)[-1]:
                out.append(code)
                break
    return "\n".join(out)


def _macro_value(text: str, code: str) -> str:
    """A title given as one macro (\\title{\\papertitle}) replaced by that macro's definition."""
    m = re.fullmatch(r"\s*\\([A-Za-z]+)\s*", text)
    if not m:
        return text
    name = re.escape(m.group(1))
    d = (re.search(r"\\(?:re)?newcommand\*?\s*\{?\s*\\" + name + r"\s*\}?\s*\{", code)
         or re.search(r"\\def\s*\\" + name + r"\s*\{", code))
    if not d:
        return text
    return code[d.end() : _brace_group(code, d.end() - 1) - 1]


def _brace_group(src: str, open_idx: int) -> int:
    """Index just past the group that starts with '{' at open_idx (or len(src))."""
    depth, i = 0, open_idx
    while i < len(src):
        c = src[i]
        if c == "\\":
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return len(src)


def _until_group_end(src: str, start: int, limit: int = 3000) -> int:
    """End of the scope a declaration such as \\color{white} applies to."""
    depth, i, stop = 0, start, min(len(src), start + limit)
    while i < stop:
        c = src[i]
        if c == "\\":
            if depth == 0 and src.startswith("\\end{", i):
                return i
            i += 2
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            if depth == 0:
                return i
            depth -= 1
        i += 1
    return stop


def _skip_ws(src: str, i: int) -> int:
    while i < len(src) and src[i] in " \t\n":
        i += 1
    return i


_NUM_RE = r"-?(?:\d+(?:\.\d+)?|\.\d+)"
_LENGTH_RE = re.compile(r"^(" + _NUM_RE + r")\s*(pt|bp|mm|cm|in|em|ex|sp)?")
_GLUE_RE = re.compile(
    _NUM_RE + r"\s*(?:em|pt|ex)\s+plus\s+" + _NUM_RE + r"\s*(?:em|pt|ex|fil+)"
    + r"(?:\s+minus\s+" + _NUM_RE + r"\s*(?:em|pt|ex))?"
)
_ESCAPED_SPECIAL = re.compile(r"\\([%&#_$])")


def _length_pt(spec: str) -> float | None:
    spec = spec.strip()
    m = _LENGTH_RE.match(spec)
    if not m:
        return None
    value = float(m.group(1))
    if _WIDTH_MACROS.search(spec):
        return value * 345.0
    return value * _PT_PER.get(m.group(2) or "pt", 1.0)


_INLINE_MATH = re.compile(r"(?<!\\)\$\$.*?(?<!\\)\$\$|(?<!\\)\$[^$]*?(?<!\\)\$|\\\(.*?\\\)|\\\[.*?\\\]", re.S)
_DROP_WITH_ARG = re.compile(
    r"\\(?:cite[a-zA-Z]*|ref|eqref|autoref|cref|Cref|label|url|includegraphics|bibliography|"
    r"bibliographystyle|input|include|usepackage|documentclass|newcommand|renewcommand|"
    r"providecommand|def|definecolor|colorlet|hypersetup|vspace|hspace|setlength|addtolength)\*?"
    r"(?:\[[^\]]*\])*(?:\{[^{}]*\})*"
)
# Colour, size and scale arguments: dropped, while the text they apply to is kept.
_DROP_SPEC = re.compile(
    r"\\(?:textcolor|color|colorbox|texttransparent)\s*(?:\[[^\]]*\])?\s*\{[^}]*\}"
    r"|\\fontsize\s*\{[^}]*\}\s*\{[^}]*\}"
    r"|\\(?:transparent|scalebox)\s*\{[^}]*\}"
    r"|\\resizebox\*?\s*\{[^}]*\}\s*\{[^}]*\}"
)
_ENV = re.compile(r"\\(?:begin|end)\{[^}]*\}(?:\[[^\]]*\])?(?:\{[^}]*\})?")
_COMMAND = re.compile(r"\\[a-zA-Z@]+\*?(?:\[[^\]]*\])?")


_ACCENTS = {"'": "\u0301", "`": "\u0300", "^": "\u0302", '"': "\u0308", "~": "\u0303", "=": "\u0304",
            ".": "\u0307", "c": "\u0327", "v": "\u030c", "u": "\u0306", "H": "\u030b", "k": "\u0328"}
_ACCENT = re.compile(r"\\(['`^\"~=.]|[cvuHk](?=\s*\{))\s*(?:\{\\?([A-Za-z])\}|([A-Za-z]))")
_SPECIAL_LETTERS = {r"\ss": "ß", r"\o": "ø", r"\O": "Ø", r"\ae": "æ", r"\AE": "Æ", r"\aa": "å", r"\AA": "Å",
                    r"\l": "ł", r"\L": "Ł", r"\i": "i", r"\j": "j"}
_SPECIAL_PATTERNS = [(re.compile(re.escape(cmd) + r"(?![A-Za-z])\s*(?:\{\})?"), letter)
                     for cmd, letter in _SPECIAL_LETTERS.items()]


def _accents(s: str) -> str:
    """LaTeX accent commands to letters: Garc\\'{\\i}a -> García, Nystr\\"om -> Nyström."""
    s = _ACCENT.sub(lambda m: unicodedata.normalize("NFC", (m.group(2) or m.group(3)) + _ACCENTS[m.group(1)]), s)
    for pat, letter in _SPECIAL_PATTERNS:
        s = pat.sub(letter, s)
    return s


def detex(src: str) -> str:
    """Rough plain text from LaTeX: enough for phrase and pattern matching."""
    s = _INLINE_MATH.sub(" ", _accents(src))
    # TeX glue left by bibliography styles: "\hskip 1em plus 0.5em minus 0.4em\relax"
    s = _GLUE_RE.sub(" ", s)
    s = _DROP_SPEC.sub(" ", s)
    s = _DROP_WITH_ARG.sub(" ", s)
    s = _ENV.sub(" ", s)
    s = s.replace("\\\\", "\n").replace("~", " ").replace("``", '"').replace("''", '"')
    s = _ESCAPED_SPECIAL.sub(r"\1", s)
    s = _COMMAND.sub(" ", s)
    s = s.replace("{", "").replace("}", "").replace("---", "-").replace("--", "-")
    return normalize(s)


# Colour definitions ---------------------------------------------------------------

WHITE = (1.0, 1.0, 1.0)
_BASE_COLOURS = {
    "white": WHITE, "black": (0.0, 0.0, 0.0), "gray": (0.5, 0.5, 0.5), "grey": (0.5, 0.5, 0.5),
    "lightgray": (0.75, 0.75, 0.75), "lightgrey": (0.75, 0.75, 0.75), "darkgray": (0.25, 0.25, 0.25),
    "darkgrey": (0.25, 0.25, 0.25), "red": (1.0, 0.0, 0.0), "green": (0.0, 1.0, 0.0), "blue": (0.0, 0.0, 1.0),
    "cyan": (0.0, 1.0, 1.0), "magenta": (1.0, 0.0, 1.0), "yellow": (1.0, 1.0, 0.0), "orange": (1.0, 0.5, 0.0),
    "brown": (0.75, 0.5, 0.25), "lime": (0.75, 1.0, 0.0), "olive": (0.5, 0.5, 0.0), "pink": (1.0, 0.75, 0.75),
    "purple": (0.75, 0.0, 0.25), "teal": (0.0, 0.5, 0.5), "violet": (0.5, 0.0, 0.5),
}
_HIDDEN_CONTRAST = 1.25  # against a white page; same threshold as for PDFs


def _spec_rgb(model: str, spec: str) -> tuple[float, float, float] | None:
    model = model.split("/")[0].strip()
    try:
        if model == "HTML":
            h = spec.strip().lstrip("#")
            if len(h) != 6:
                return None
            return (int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255)
        nums = [float(v) for v in spec.split(",")]
    except ValueError:
        return None
    if model == "rgb" and len(nums) == 3:
        return (nums[0], nums[1], nums[2])
    if model == "RGB" and len(nums) == 3:
        return (nums[0] / 255, nums[1] / 255, nums[2] / 255)
    if model in ("gray", "Gray") and len(nums) == 1:
        g = nums[0] / (15 if model == "Gray" else 1)
        return (g, g, g)
    if model == "cmyk" and len(nums) == 4:
        c, m, y, k = nums
        return ((1 - c) * (1 - k), (1 - m) * (1 - k), (1 - y) * (1 - k))
    if model == "cmy" and len(nums) == 3:
        return (1 - nums[0], 1 - nums[1], 1 - nums[2])
    return None


def _expr_rgb(expr: str, defs: dict) -> tuple[float, float, float] | None:
    """Evaluate an xcolor expression: name, name!p (mixed with white), name!p!name2, chains."""
    parts = [p.strip() for p in expr.strip().split("!")]

    def lookup(name: str):
        return defs.get(name) or _BASE_COLOURS.get(name.lower())

    colour = lookup(parts[0])
    if colour is None:
        return None
    i = 1
    while i < len(parts):
        try:
            pct = float(parts[i]) / 100
        except ValueError:
            return None
        other = lookup(parts[i + 1]) if i + 1 < len(parts) else WHITE
        if other is None:
            return None
        colour = tuple(pct * a + (1 - pct) * b for a, b in zip(colour, other))
        i += 2
    return colour


_DEFINECOLOR = re.compile(r"\\(?:define|provide)color\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}\s*\{([^}]+)\}\s*\{([^}]*)\}")
_COLORLET = re.compile(r"\\colorlet\s*\{([^}]+)\}\s*(?:\[[^\]]*\]\s*)?\{([^}]+)\}")
_TEXTCOLOR = re.compile(r"\\textcolor\s*(?:\[([^\]]+)\]\s*)?\{([^}]*)\}")
_COLOR_DECL = re.compile(r"\\color\s*(?:\[([^\]]+)\]\s*)?\{([^}]*)\}")
_COLOR_RESET = re.compile(r"\\color(?![A-Za-z@])")
_PHANTOM = re.compile(r"\\[hv]?phantom\s*\{")
_FONTSIZE = re.compile(r"\\fontsize\s*\{([^}]*)\}\s*\{[^}]*\}")
_SCALEBOX = re.compile(r"\\scalebox\s*\{([^}]*)\}\s*(?:\[[^\]]*\]\s*)?")
_RESIZEBOX = re.compile(r"\\resizebox\*?\s*\{([^}]*)\}\s*\{([^}]*)\}\s*")
_TRANSPARENT = re.compile(r"\\transparent\s*\{([^}]*)\}")
_TEXTTRANSPARENT = re.compile(r"\\texttransparent\s*\{([^}]*)\}\s*")
_INVIS_RENDER = re.compile(
    r"\\(?:pdfliteral(?:\s+(?:direct|page|shipout))?|pdfextension\s+literal|special)\s*\{[^}]*\b3\s+Tr\b[^}]*\}"
    r"|\\pdfrender\s*\{[^}]*TextRenderingMode\s*=\s*(?:3|invisible)[^}]*\}"
)
_INVIS_RESET = re.compile(r"\b0\s+Tr\b|TextRenderingMode\s*=\s*(?:0|fill)")


def _colour_defs(src: str) -> dict:
    defs: dict = {}
    for m in _DEFINECOLOR.finditer(src):
        rgb = _spec_rgb(m.group(2), m.group(3))
        if rgb is not None:
            defs[m.group(1).strip()] = rgb
    for _ in range(5):  # \colorlet may refer to colours defined by other \colorlet commands
        changed = False
        for m in _COLORLET.finditer(src):
            name = m.group(1).strip()
            rgb = _expr_rgb(m.group(2), defs)
            if rgb is not None and defs.get(name) != rgb:
                defs[name] = rgb
                changed = True
        if not changed:
            break
    return defs


def _colour_of(model: str | None, spec: str, defs: dict):
    return _spec_rgb(model, spec) if model else _expr_rgb(spec, defs)


def _hiding_colour(model: str | None, spec: str, defs: dict) -> str | None:
    rgb = _colour_of(model, spec, defs)
    if rgb is None or contrast(rgb, WHITE) >= _HIDDEN_CONTRAST:
        return None
    return "white text colour" if min(rgb) >= 0.99 else "near-white text colour"


# Hidden-text commands -----------------------------------------------------------

_BACKGROUND_CMD = re.compile(
    r"\\(?:cellcolor|rowcolor|columncolor|colorbox|fcolorbox|pagecolor)\s*(?:\[(\w+)\])?\s*\{([^}]*)\}"
    r"|fill\s*=\s*([\w!.]+)"
)


def _dark_background_near(context: str, defs: dict) -> bool:
    """A cell, box or page colour command nearby that is not itself (near-)white."""
    for m in _BACKGROUND_CMD.finditer(context):
        rgb = _colour_of(m.group(1), m.group(2), defs) if m.group(2) is not None else _expr_rgb(m.group(3), defs)
        if rgb is None or contrast(rgb, WHITE) >= _HIDDEN_CONTRAST:
            return True
    return False


_MACRO_DEF = re.compile(
    r"\\(?:(?:re)?newcommand|providecommand|DeclareRobustCommand)\*?\s*\{?\s*\\([A-Za-z@]+)\s*\}?\s*"
    r"(?:\[(\d)\])?\s*(?:\[[^\]]*\])?\s*(?=\{)"
    r"|\\[gex]?def\s*\\([A-Za-z@]+)\s*((?:#\d)*)\s*(?=\{)"
)
_PAYLOAD = "QQHIDDENPAYLOADQQ"


def _macro_definitions(code: str) -> list[tuple[str, int, str]]:
    out = []
    for m in _MACRO_DEF.finditer(code):
        name = m.group(1) or m.group(3)
        nargs = int(m.group(2)) if m.group(2) else (len(m.group(4) or "") // 2)
        body_end = _brace_group(code, m.end())
        out.append((name, nargs, code[m.end() + 1 : body_end - 1]))
    return out


def _hiding_macros(code: str, defs: dict) -> dict[str, tuple[str, str]]:
    """Macros that hide their first argument ('arg') or the rest of their group ('decl')."""
    macros: dict[str, tuple[str, str]] = {}
    definitions = _macro_definitions(code)
    for _ in range(5):  # macros built from other hiding macros
        changed = False
        for name, nargs, body in definitions:
            if name in macros:
                continue
            probe = body if nargs >= 1 else body + " " + _PAYLOAD
            target = "#1" if nargs >= 1 else _PAYLOAD
            for start, end, reason in _hidden_segments(probe, defs, macros):
                if target in probe[start:end]:
                    macros[name] = ("arg" if nargs >= 1 else "decl", reason.split(" (via")[0])
                    changed = True
                    break
        if not changed:
            break
    return macros


def _hidden_segments(code: str, defs: dict, macros: dict | None = None) -> list[tuple[int, int, str]]:
    """(start, end, reason) for text the commands hide in the compiled output."""
    found: list[tuple[int, int, str]] = []

    # \textcolor{c}{text} and \textcolor[model]{spec}{text}
    for m in _TEXTCOLOR.finditer(code):
        reason = _hiding_colour(m.group(1), m.group(2), defs)
        i = _skip_ws(code, m.end())
        if reason and i < len(code) and code[i] == "{":
            found.append((i + 1, _brace_group(code, i) - 1, reason))

    # \color{c} / \color[model]{spec}: until the end of the enclosing group
    for m in _COLOR_DECL.finditer(code):
        reason = _hiding_colour(m.group(1), m.group(2), defs)
        if reason:
            end = _until_group_end(code, m.end(), limit=20000)
            nxt = _COLOR_RESET.search(code, m.end(), end)
            found.append((m.end(), nxt.start() if nxt else end, reason))

    # Uses of macros that wrap one of the hiding commands
    if macros:
        macro_re = re.compile(r"\\(" + "|".join(re.escape(n) for n in sorted(macros, key=len, reverse=True)) + r")(?![A-Za-z@])\s*")
        for m in macro_re.finditer(code):
            name = m.group(1)
            kind, reason = macros[name]
            if kind == "arg":
                if m.end() < len(code) and code[m.end()] == "{":
                    found.append((m.end() + 1, _brace_group(code, m.end()) - 1, f"{reason} (via \\{name})"))
            else:
                found.append((m.end(), _until_group_end(code, m.end(), limit=20000), f"{reason} (via \\{name})"))

    # \phantom{...}: invisible box; only long text is suspicious
    for m in _PHANTOM.finditer(code):
        start = m.end() - 1
        end = _brace_group(code, start)
        found.append((start + 1, end - 1, "phantom (invisible) box"))

    # \fontsize{size}{skip}
    for m in _FONTSIZE.finditer(code):
        size = _length_pt(m.group(1))
        if size is not None and size < 1.0:
            found.append((m.end(), _until_group_end(code, m.end(), limit=20000), f"font size {size:g} pt"))

    # \scalebox{factor}{text}
    for m in _SCALEBOX.finditer(code):
        try:
            factor = float(m.group(1))
        except ValueError:
            continue
        if abs(factor) < 0.05 and m.end() < len(code) and code[m.end()] == "{":
            found.append((m.end() + 1, _brace_group(code, m.end()) - 1, f"scaled to {factor:g}"))

    # \resizebox{w}{h}{text}
    for m in _RESIZEBOX.finditer(code):
        dims = [_length_pt(g) for g in (m.group(1), m.group(2)) if g.strip() != "!"]
        if any(d is not None and abs(d) < 1.0 for d in dims) and m.end() < len(code) and code[m.end()] == "{":
            found.append((m.end() + 1, _brace_group(code, m.end()) - 1, "resized below 1 pt"))

    # \transparent{v} and \texttransparent{v}{text}
    for m in _TRANSPARENT.finditer(code):
        v = _num(m.group(1))
        if v is not None and v < 0.1:
            found.append((m.end(), _until_group_end(code, m.end(), limit=20000), "transparent text"))
    for m in _TEXTTRANSPARENT.finditer(code):
        v = _num(m.group(1))
        if v is not None and v < 0.1 and m.end() < len(code) and code[m.end()] == "{":
            found.append((m.end() + 1, _brace_group(code, m.end()) - 1, "transparent text"))

    # Invisible rendering mode: \pdfliteral{3 Tr}, \pdfrender{TextRenderingMode=3}, \special{pdf: 3 Tr}
    for m in _INVIS_RENDER.finditer(code):
        end = _until_group_end(code, m.end(), limit=20000)
        reset = _INVIS_RESET.search(code, m.end(), end)
        found.append((m.end(), reset.start() if reset else end, "invisible rendering mode"))

    return found


def _merge_segments(segments: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """Merge overlapping hidden segments (white colour + tiny font on the same text) into one,
    listing every reason; reasons are joined with '; '."""
    merged: list[list] = []
    for start, end, reason in sorted(segments):
        if merged and start < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
            if reason not in merged[-1][2]:
                merged[-1][2].append(reason)
        else:
            merged.append([start, end, [reason]])
    return [(s, e, "; ".join(r)) for s, e, r in merged]


def _num(text: str) -> float | None:
    try:
        return float(text.strip())
    except ValueError:
        return None


# Parser -----------------------------------------------------------------------

_PARAGRAPH = re.compile(r"\S(?:(?!\n[ \t]*\n).)*", re.S)


def parse_latex(path: Path, *, need_images: bool = True, need_vectors: bool = True) -> Document:
    from . import ParseError
    from .bibtex import cited_entries

    doc = Document(path=str(path), format="latex")
    files = _load_files(path, doc.warnings)
    bib_files = [(n, t) for n, t in files if n.lower().endswith(".bib")]
    files = [(n, t) for n, t in files if not n.lower().endswith(".bib")]
    if not files:
        raise ParseError("no LaTeX source files (.tex, .bbl) found")
    files.sort(key=lambda f: (0 if "\\documentclass" in f[1] else 1, f[0]))

    all_code = []
    split = []
    for name, text in files:
        code, comments = _split_comments(text)
        code, excluded = _split_excluded(code)
        split.append((name, code))
        all_code.append(code)
        for line, comment in comments + excluded:
            if letters(comment) >= 3:
                doc.comments.append(Comment(text=comment, source=f"{name}:{line}"))
    joined = "\n".join(all_code)
    defs = _colour_defs(joined)
    macros = _hiding_macros(joined, defs)
    for name, text in files:
        doc.bib_entries.extend(bib_entries(name, text))
    if not doc.bib_entries and bib_files:
        # No compiled bibliography (.bbl) in the source: use the cited .bib entries.
        doc.bib_entries = cited_entries(bib_files, joined)
        from_bib = [Block(text=e.text, section="references", source=e.source) for e in doc.bib_entries]
    else:
        from_bib = []

    for name, code in split:
        line_starts = [0] + [i + 1 for i, c in enumerate(code) if c == "\n"]

        def line_of(offset: int) -> int:
            return bisect.bisect_right(line_starts, offset)

        is_bbl = name.lower().endswith(".bbl")
        body_start = code.find("\\begin{document}")
        body_start = body_start + len("\\begin{document}") if body_start != -1 else 0
        if doc.title is None:
            m = re.search(r"\\title\s*(?:\[[^\]]*\])?\s*\{", code)
            if m:
                end = _brace_group(code, m.end() - 1)
                doc.title = detex(_macro_value(code[m.end() : end - 1], joined))[:300] or None
        if doc.abstract is None:
            m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", code, re.S)
            if m:
                body = m.group(1)
                if letters(detex(body)) < 40:  # the abstract is kept in a file of its own
                    body = _pulled_in(body, split) or body
                doc.abstract = detex(body)[:3000] or None

        appendix_at = code.find("\\appendix", body_start)
        bib_at = code.find("\\begin{thebibliography}", body_start)

        for pm in _PARAGRAPH.finditer(code, body_start):
            start = pm.start()
            text = detex(pm.group(0))
            if letters(text) < 3:
                continue
            if is_bbl or (bib_at != -1 and start >= bib_at):
                section = "references"
            elif appendix_at != -1 and start >= appendix_at:
                section = "appendix"
            else:
                section = "body"
            doc.blocks.append(Block(text=text, section=section, source=f"{name}:{line_of(start)}"))

        for start, end, reason in _merge_segments(_hidden_segments(code, defs, macros)):
            raw = code[start:end]
            text = detex(raw)
            if not text or re.fullmatch(r"[#\d\s]*", text):  # empty, or a macro parameter in a definition
                continue
            if reason == "phantom (invisible) box" and letters(text) < 20:
                continue
            context = code[max(0, start - 300) : start]
            doc.spans.append(
                TextSpan(
                    text=text,
                    source=f"{name}:{line_of(start)}",
                    hidden_by=reason,
                    near_colored_background=_dark_background_near(context, defs),
                )
            )
    doc.blocks.extend(from_bib)
    if need_images:
        try:
            doc.figures = _included(_load_figures(path, doc.warnings), joined)
        except Exception as exc:
            doc.warnings.append(f"images could not be read ({exc})")
    if need_vectors:
        try:
            doc.series.extend(_load_vector_figures(path, joined, doc.warnings))
        except Exception as exc:
            doc.warnings.append(f"vector figures could not be read ({exc})")
    return doc


# Reference lists -------------------------------------------------------------------

_BIBITEM = re.compile(r"\\bibitem\s*(?:\[(?:[^\[\]]|\[[^\]]*\])*\])?\s*\{([^}]*)\}")
_DOI_IN_TEX = re.compile(r"\\(?:doi|href)\s*\{(?:https?://(?:dx\.)?doi\.org/)?(10\.\d{4,9}/[^}\s]+)\}|\bdoi:?\s*\{?(10\.\d{4,9}/[^}\s]+)", re.I)
_URL_IN_TEX = re.compile(r"\\(?:url|href)\s*\{([^}]+)\}")
_TRAIL_COMMENT = re.compile(r"(?<!\\)\s%.*$")
_THEBIB = re.compile(r"\\begin\{thebibliography\}(.*?)(?:\\end\{thebibliography\}|$)", re.S)
_NEWBLOCK = re.compile(r"\\newblock")
_BIBLATEX_ENTRY = re.compile(r"\\entry\{([^}]*)\}\{([^}]*)\}.*?\\endentry", re.S)
_BIBLATEX_FIELD = re.compile(r"\\field\{(title|year|journaltitle|booktitle|eprint|eprinttype)\}\{((?:[^{}]|\{[^{}]*\})*)\}")
_BIBLATEX_VERB = re.compile(r"\\verb\{(doi|url)\}\s*\\verb\s*(\S+)\s*\\endverb")
_BIBLATEX_FAMILY = re.compile(r"family=\{([^}]*)\}")


def _strip_bib_comments(text: str) -> str:
    """Drop % comments: whole lines, and trailing comments after a space. A % inside a
    URL or DOI ('%20') is not preceded by a space and is kept."""
    lines = (line for line in text.split("\n") if not line.lstrip().startswith("%"))
    return "\n".join(_TRAIL_COMMENT.sub("", line) for line in lines)


def bib_entries(name: str, text: str) -> list[BibEntry]:
    """Entries of \\begin{thebibliography} lists and .bbl files (natbib/plain styles and biblatex)."""
    text = _strip_bib_comments(text)
    if "\\entry{" in text and "\\endentry" in text:
        return _biblatex_entries(name, text)
    offsets = line_offsets(text)
    out = []
    for lm in _THEBIB.finditer(text):
        body = lm.group(1)
        offset = lm.start(1)
        items = list(_BIBITEM.finditer(body))
        for i, m in enumerate(items):
            raw = body[m.end() : items[i + 1].start() if i + 1 < len(items) else len(body)]
            fields: dict[str, str] = {"key": m.group(1)}
            parts = _NEWBLOCK.split(raw)
            if len(parts) >= 2:
                fields["authors"] = detex(parts[0]).rstrip(". ")
                fields["title"] = detex(parts[1]).strip().rstrip(".,").strip()
            dm = _DOI_IN_TEX.search(raw)
            if dm:
                fields["doi"] = (dm.group(1) or dm.group(2)).rstrip(".,;")
            um = _URL_IN_TEX.search(raw)
            if um:
                fields["url"] = um.group(1)
            line = line_at(offsets, offset + m.start())
            entry_text = detex(raw)
            if letters(entry_text) >= 10:
                out.append(BibEntry(text=entry_text, source=f"{name}:{line}", fields=fields))
    return out


def _biblatex_entries(name: str, text: str) -> list[BibEntry]:
    offsets = line_offsets(text)
    out = []
    for m in _BIBLATEX_ENTRY.finditer(text):
        body = m.group(0)
        fields: dict[str, str] = {"key": m.group(1), "type": m.group(2)}
        for fm in _BIBLATEX_FIELD.finditer(body):
            fields[fm.group(1)] = detex(fm.group(2))
        for vm in _BIBLATEX_VERB.finditer(body):
            fields[vm.group(1)] = vm.group(2)
        families = _BIBLATEX_FAMILY.findall(body)
        if families:
            fields["authors"] = ", ".join(detex(f) for f in families)
        venue = fields.get("journaltitle") or fields.get("booktitle") or ""
        entry_text = ". ".join(filter(None, [fields.get("authors"), fields.get("title"), venue, fields.get("year")]))
        if fields.get("eprinttype", "").lower() == "arxiv" and fields.get("eprint"):
            entry_text += f". arXiv:{fields['eprint']}"
        if fields.get("doi"):
            entry_text += f". doi:{fields['doi']}"
        line = line_at(offsets, m.start())
        if letters(entry_text) >= 10:
            out.append(BibEntry(text=entry_text, source=f"{name}:{line}", fields=fields))
    return out


_COMMENT_ENV = re.compile(r"\\begin\{comment\}(.*?)\\end\{comment\}", re.S)
_IF_TOKEN = re.compile(r"\\(?:iffalse|iftrue|ifx|ifnum|ifdim|ifmmode|ifdefined|ifcsname|if[a-zA-Z]+|fi)(?![A-Za-z@])")


def _split_excluded(code: str) -> tuple[str, list[tuple[int, str]]]:
    """Remove \\iffalse…\\fi (including nested \\if…\\fi) and comment environments; keep line numbers."""
    excluded: list[tuple[int, str]] = []
    offsets = line_offsets(code)

    def blank_comment(m: re.Match) -> str:
        excluded.append((line_at(offsets, m.start()), detex(m.group(1))))
        return "\n" * m.group(0).count("\n")

    code = _COMMENT_ENV.sub(blank_comment, code)
    if "\\iffalse" not in code:
        return code, excluded

    offsets = line_offsets(code)
    out: list[str] = []
    pos = 0
    while (start := code.find("\\iffalse", pos)) != -1:
        end_kw = start + len("\\iffalse")
        if end_kw < len(code) and (code[end_kw].isalpha() or code[end_kw] == "@"):
            out.append(code[pos:end_kw])
            pos = end_kw
            continue
        depth = 1
        end = len(code)
        for m in _IF_TOKEN.finditer(code, end_kw):
            tok = m.group(0)
            if tok == "\\fi":
                depth -= 1
                if depth == 0:
                    end = m.end()
                    break
            else:
                depth += 1
        body = code[end_kw : (end - 3 if depth == 0 else end)]
        excluded.append((line_at(offsets, start), detex(body)))
        out.append(code[pos:start])
        out.append("\n" * code[start:end].count("\n"))
        pos = end
    out.append(code[pos:])
    return "".join(out), excluded
