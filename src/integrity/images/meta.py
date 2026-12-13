# SPDX-License-Identifier: AGPL-3.0-or-later
"""Metadata stored in image files: EXIF text tags, XMP, PNG text chunks and C2PA
manifests (content credentials). Read from the bytes only; nothing is decoded or run.

C2PA manifests are found and their readable strings collected; their signatures are
not validated, so a manifest is a statement by whoever made the file, not proof."""
from __future__ import annotations

import html
import re
import struct
import zlib
from dataclasses import dataclass, field

_EXIF_TEXT_TAGS = {0x010E: "ImageDescription", 0x010F: "Make", 0x0110: "Model", 0x0131: "Software",
                   0x013B: "Artist", 0x8298: "Copyright", 0x9286: "UserComment"}
_XMP_PACKET = re.compile(rb"<x:xmpmeta\b.*?</x:xmpmeta>", re.S)
_PRINTABLE = re.compile(rb"[\x20-\x7e]{4,}")
MAX_TEXT = 20000
MAX_PNG_TEXT_CHUNKS = 200
# files a picture was assembled from, as Adobe programs record them
_LINKED_FILE = re.compile(r"""stRef:filePath\s*(?:>([^<]*)<|="([^"]*)"|='([^']*)')""")
_THUMBNAIL = re.compile(r"<xmpGImg:image>.*?</xmpGImg:image>", re.S)
MAX_LINKED = 500
MAX_XMP = 200_000
_C2PA_FALLBACK = re.compile(rb"c2pa(?:\.|_)|urn:c2pa|jumb.{0,32}c2pa", re.S)


def _safe_zlib(raw: bytes, limit: int) -> bytes:
    """Decompress at most `limit` bytes to defeat PNG zlib bombs."""
    decomp = zlib.decompressobj()
    return decomp.decompress(raw, limit)


@dataclass
class ImageMeta:
    exif: dict[str, str] = field(default_factory=dict)
    xmp: str = ""
    text: dict[str, str] = field(default_factory=dict)  # PNG text chunks
    linked: list[str] = field(default_factory=list)  # names of the files the picture was assembled from
    c2pa: list[str] = field(default_factory=list)  # readable strings of a C2PA manifest

    def fields(self) -> list[tuple[str, str]]:
        """(where, text) pairs to search."""
        out = [(f"EXIF {k}", v) for k, v in self.exif.items()]
        out += [(f"PNG text '{k}'", v) for k, v in self.text.items()]
        if self.xmp:
            out.append(("XMP metadata", self.xmp))
        out += [("linked file name", name) for name in self.linked]
        if self.c2pa:
            out.append(("C2PA manifest", " ".join(self.c2pa)))
        return out


def _set_xmp(meta: ImageMeta, raw: bytes) -> None:
    """Keep an XMP packet's text and, apart from it, the names of the files it links. Folders are
    dropped: they say where a file was kept, not what it is, and can hold a user's name."""
    utf16 = raw[:2] in (b"\xff\xfe", b"\xfe\xff")
    text = _THUMBNAIL.sub("", raw.decode("utf-16" if utf16 else "utf-8", "replace"))
    for m in _LINKED_FILE.finditer(text):
        name = re.split(r"[\\/]", html.unescape(next(g for g in m.groups() if g is not None)).strip())[-1]
        if name and name not in meta.linked and len(meta.linked) < MAX_LINKED:
            meta.linked.append(name)
    text = html.unescape(_LINKED_FILE.sub(" ", text))
    meta.xmp = f"{meta.xmp}\n{text}".strip()[: 2 * MAX_XMP] if meta.xmp else text[:MAX_XMP]


def read_meta(data: bytes, record: bytes = b"") -> ImageMeta:
    """Metadata of an image file and, for an image in a PDF, of the XMP record attached to it."""
    meta = ImageMeta()
    try:
        if data[:2] == b"\xff\xd8":
            _jpeg(data, meta)
        elif data[:8] == b"\x89PNG\r\n\x1a\n":
            _png(data, meta)
    except (struct.error, IndexError, ValueError, zlib.error):
        pass  # truncated or malformed metadata: keep what was read
    if not meta.xmp:
        mv = memoryview(data)[: 4 * 1024 * 1024]
        if m := _XMP_PACKET.search(mv):
            _set_xmp(meta, bytes(m.group(0)))
    if record:
        _set_xmp(meta, record)
    if not meta.c2pa:
        mv = memoryview(data)[: 8 * 1024 * 1024]
        if m := _C2PA_FALLBACK.search(mv):
            at = m.start()
            meta.c2pa = _strings(data[max(0, at - 64) : at + 200_000])
    return meta


def _strings(blob: bytes) -> list[str]:
    return [s.decode("ascii") for s in _PRINTABLE.findall(blob)][:2000]


def _jpeg(data: bytes, meta: ImageMeta) -> None:
    pos, jumbf = 2, bytearray()
    n = len(data)
    while pos + 2 <= n:
        if data[pos] != 0xFF:
            break
        while pos < n and data[pos] == 0xFF:  # legal 0xFF fill bytes before marker
            pos += 1
        if pos >= n:
            break
        marker = data[pos]
        pos += 1
        if marker in (0xD9, 0xDA):  # end of image, start of scan
            break
        if 0xD0 <= marker <= 0xD7 or marker == 0x01 or marker == 0x00:
            continue
        if pos + 2 > n:
            break
        length = struct.unpack(">H", data[pos : pos + 2])[0]
        if length < 2:
            break
        body = data[pos + 2 : pos + length]
        if marker == 0xE1 and body.startswith(b"Exif\x00\x00"):
            _tiff(body[6:], meta)
        elif marker == 0xE1 and body.startswith(b"http://ns.adobe.com/xap/1.0/\x00"):
            _set_xmp(meta, body[29:])
        elif marker == 0xEB and body[:2] == b"JP":  # JUMBF (C2PA) segments
            jumbf += body[8:]
        pos += length
    if b"c2pa" in jumbf:
        meta.c2pa = _strings(bytes(jumbf))


def _png(data: bytes, meta: ImageMeta) -> None:
    pos = 8
    text_chunks = 0
    while pos + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[pos : pos + 8])
        body = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        try:
            if kind == b"tEXt" and text_chunks < MAX_PNG_TEXT_CHUNKS:
                text_chunks += 1
                key, _, value = body.partition(b"\x00")
                meta.text[key.decode("latin-1")] = value[:MAX_TEXT].decode("latin-1")
            elif kind == b"zTXt" and text_chunks < MAX_PNG_TEXT_CHUNKS:
                text_chunks += 1
                key, sep, rest = body.partition(b"\x00")
                if sep and len(rest) >= 2:
                    meta.text[key.decode("latin-1")] = _safe_zlib(rest[1:], MAX_TEXT).decode("latin-1")
            elif kind == b"iTXt" and text_chunks < MAX_PNG_TEXT_CHUNKS:
                text_chunks += 1
                key, sep, rest = body.partition(b"\x00")
                if not sep or len(rest) < 2:
                    continue
                compressed = rest[0] == 1
                _lang, _, rest = rest[2:].partition(b"\x00")
                _translated, _, raw_text = rest.partition(b"\x00")
                if compressed:
                    raw_text = _safe_zlib(raw_text, MAX_TEXT * 2)
                decoded = raw_text[:MAX_TEXT * 2].decode("utf-8", "replace")
                if key == b"XML:com.adobe.xmp":
                    meta.xmp = decoded[:MAX_TEXT]
                else:
                    meta.text[key.decode("latin-1")] = decoded[:MAX_TEXT]
            elif kind == b"eXIf":
                _tiff(body, meta)
            elif kind == b"caBX":
                meta.c2pa = _strings(body)
            elif kind == b"IEND":
                break
        except (struct.error, IndexError, ValueError, zlib.error):
            continue


def _tiff(tiff: bytes, meta: ImageMeta) -> None:
    if len(tiff) < 8:
        return
    order = {b"II": "<", b"MM": ">"}.get(tiff[:2])
    if order is None:
        return

    def ifd(offset: int, depth: int = 0) -> None:
        if depth > 2 or offset + 2 > len(tiff):
            return
        count = struct.unpack(order + "H", tiff[offset : offset + 2])[0]
        for i in range(min(count, 500)):
            at = offset + 2 + 12 * i
            if at + 12 > len(tiff):
                break
            tag, kind, n, value = struct.unpack(order + "HHII", tiff[at : at + 12])
            if tag == 0x8769:  # Exif sub-IFD
                ifd(value, depth + 1)
            elif tag in _EXIF_TEXT_TAGS and kind in (2, 7) and n:
                capped = min(n, MAX_TEXT * 2 + 8)
                raw = tiff[at + 8 : at + 8 + capped] if n <= 4 else tiff[value : value + capped]
                if tag == 0x9286 and len(raw) >= 8:
                    prefix, payload = raw[:8], raw[8:]
                    if prefix.startswith(b"UNICODE"):
                        enc = "utf-16-le" if order == "<" else "utf-16-be"
                        text = payload.decode(enc, "replace").replace("\x00", " ").strip()
                    else:
                        text = payload.replace(b"\x00", b" ").decode("utf-8", "replace").strip()
                else:
                    text = raw.replace(b"\x00", b" ").decode("utf-8", "replace").strip()
                if text:
                    meta.exif[_EXIF_TEXT_TAGS[tag]] = text[:MAX_TEXT]

    ifd(struct.unpack(order + "I", tiff[4:8])[0])
