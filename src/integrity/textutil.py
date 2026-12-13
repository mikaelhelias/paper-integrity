# SPDX-License-Identifier: AGPL-3.0-or-later
"""Text normalisation and colour helpers shared by parsers and detectors."""
from __future__ import annotations

import base64
import binascii
import bisect
import re
import unicodedata

_CHAR_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u00ad": "",
    }
)
_WS = re.compile(r"\s+")
# Characters that display as nothing: zero-width spaces and joiners, direction marks/isolates,
# word joiners, variation selectors, byte-order marks and Unicode tag characters.
_INVISIBLE = re.compile(
    "[\u034f\u061c\u180e\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufe00-\ufe0f\ufeff"
    "\U000E0000-\U000E007F\U000E0100-\U000E01EF]"
)

# Letters from other scripts that look like Latin letters.
_CONFUSABLES = str.maketrans(
    {
        "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H",
        "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X", "І": "I",
        "Ј": "J", "Ѕ": "S", "а": "a", "е": "e", "о": "o", "р": "p",
        "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j", "ѕ": "s",
        "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I",
        "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T",
        "Υ": "Y", "Χ": "X", "ο": "o", "ι": "i", "κ": "k", "ν": "v",
    }
)
_BASE64 = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")

LLM_TOPIC = re.compile(
    r"\b(?:(?:large[- ])?language[- ]models?|LLMs?|ChatGPT|GPT-?\d|generative "
    r"(?:AI|artificial intelligence|pre-?trained)|chatbots?|chat models?|frontier models?|"
    r"reasoning models?|chain[- ]of[- ]thought|instruction[- ]tun(?:ed|ing)|"
    r"prompt injection|jailbreak(?:s|ing)?|AI[- ]generated (?:text|content|(?:peer )?reviews?)|"
    r"machine-generated text|AI peer review(?:s|ing)?|AI writing)\b",
    re.I,
)


def normalize(text: str) -> str:
    """Unicode NFKC, invisible characters removed, straight quotes and hyphens, single spaces."""
    text = _INVISIBLE.sub("", unicodedata.normalize("NFKC", text)).translate(_CHAR_MAP)
    return _WS.sub(" ", text).strip()


def fold_confusables(text: str) -> str:
    """Replace Cyrillic and Greek look-alike letters with Latin ones (for matching only)."""
    return text.translate(_CONFUSABLES)


def squash(text: str) -> str:
    """Lower-case letters and digits only: defeats letter spacing and inserted punctuation."""
    return "".join(ch for ch in fold_confusables(normalize(text)).lower() if ch.isalnum())


def decoded_base64(text: str) -> list[str]:
    """Readable ASCII decoded from base64-looking tokens in `text`."""
    out = []
    for m in _BASE64.finditer(text):
        token = m.group(0)
        try:
            raw = base64.b64decode(token + "=" * (-len(token) % 4), validate=True)
        except (binascii.Error, ValueError):
            continue
        try:
            decoded = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if decoded and sum(ch.isprintable() for ch in decoded) / len(decoded) > 0.95 and letters(decoded) >= 10:
            out.append(decoded)
    return out


def join_lines(lines: list[str]) -> str:
    """Join text lines into a paragraph, undoing end-of-line hyphenation."""
    parts: list[str] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if not parts:
            parts.append(line)
        else:
            prev = parts[-1]
            if prev.endswith("\u00ad"):
                parts[-1] = prev[:-1] + line
            elif len(prev) >= 2 and prev[-1] == "-" and prev[-2].isascii() and prev[-2].isalpha() and line[:1].islower():
                parts[-1] = prev[:-1] + line
            else:
                parts.append(" ")
                parts.append(line)
    return "".join(parts)


def line_offsets(text: str) -> list[int]:
    """Byte/character offsets of the start of each 1-based line in `text`."""
    starts = [0]
    pos = text.find("\n")
    while pos != -1:
        starts.append(pos + 1)
        pos = text.find("\n", pos + 1)
    return starts


def line_at(offsets: list[int], pos: int) -> int:
    """1-based line number for `pos` using precomputed `line_offsets`."""
    return bisect.bisect_right(offsets, pos)


def snippet(text: str, start: int, end: int, width: int = 70) -> str:
    lo, hi = max(0, start - width), min(len(text), end + width)
    return ("…" if lo > 0 else "") + text[lo:hi] + ("…" if hi < len(text) else "")


def letters(text: str) -> int:
    return sum(ch.isalpha() for ch in text)


def inside_quotes(text: str, pos: int) -> bool:
    """True when `pos` follows an unclosed double quote in the same paragraph."""
    return text.count('"', 0, pos) % 2 == 1


# Colour ---------------------------------------------------------------------

def to_rgb(color) -> tuple[float, float, float]:
    """Convert a gray, RGB or CMYK tuple (0..1) to RGB."""
    if color is None:
        return (0.0, 0.0, 0.0)
    c = tuple(float(v) for v in color)
    if len(c) == 1:
        return (c[0], c[0], c[0])
    if len(c) == 3:
        return (c[0], c[1], c[2])
    if len(c) == 4:
        cy, m, y, k = c
        return ((1 - cy) * (1 - k), (1 - m) * (1 - k), (1 - y) * (1 - k))
    return (0.0, 0.0, 0.0)


def luminance(rgb) -> float:
    def lin(v: float) -> float:
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    r, g, b = (lin(min(max(v, 0.0), 1.0)) for v in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(a, b) -> float:
    """WCAG contrast ratio: 1 (identical) to 21 (black on white)."""
    la, lb = luminance(a), luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)
