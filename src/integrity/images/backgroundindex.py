# SPDX-License-Identifier: AGPL-3.0-or-later
"""Blot backgrounds across a collection: one background under different bands.

Each membrane's background texture is kept in the review database. A new one is compared with
all earlier ones in two steps: a small coarse copy picks the candidates, the full texture decides.
Backgrounds that agree form a group. Images that agree in their bands as well are one picture
shown again (on another product page, say) and count once: a group matters when it holds
different pictures.

A group can have thousands of members, so each background keeps only its closest few matches, and
the reports of a group's members are brought up to date together at the end of a run."""
from __future__ import annotations

import json
import sqlite3
import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..model import Document, Finding, Location, Strength
from . import membrane
from .membrane import Texture

NAME = "blot_background_reuse"
CATEGORY = "blot_background_reuse"
COARSE_AGREEMENT = 0.3  # of the coarse copies, for a pair to be compared in full
AGREEMENT = 0.55  # of two backgrounds, to be the same one
MAX_CANDIDATES = 40  # compared in full for one background, best first
KEPT_MATCHES = 6  # stored per background
MAX_MEMBRANES = 4  # per image
MAX_PER_WORK = 60
MAX_PAIRS = 8  # listed in one finding
STRONG_PICTURES = 3  # different pictures on one background
_CHUNK = 20000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS blot_backgrounds (
    id INTEGER PRIMARY KEY,
    sha256 TEXT NOT NULL,
    work TEXT NOT NULL,
    location TEXT NOT NULL,
    box TEXT NOT NULL,
    width INTEGER NOT NULL,
    coarse BLOB NOT NULL,
    texture BLOB NOT NULL,
    mask BLOB NOT NULL,
    picture INTEGER NOT NULL DEFAULT 0,
    grp INTEGER NOT NULL DEFAULT 0,
    stale INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS blot_backgrounds_sha ON blot_backgrounds(sha256);
CREATE INDEX IF NOT EXISTS blot_backgrounds_grp ON blot_backgrounds(grp);
CREATE TABLE IF NOT EXISTS blot_background_matches (
    a INTEGER NOT NULL,
    b INTEGER NOT NULL,
    similarity REAL NOT NULL,
    bands REAL NOT NULL,
    one_picture INTEGER NOT NULL  -- the bands agree as well
);
CREATE INDEX IF NOT EXISTS blot_background_matches_a ON blot_background_matches(a);
CREATE INDEX IF NOT EXISTS blot_background_matches_b ON blot_background_matches(b);
"""


@dataclass
class Background:
    location: dict[str, Any]
    box: tuple[int, int, int, int]  # the membrane in the image's grey copy
    size: tuple[int, int]  # width and height of that copy
    coarse: np.ndarray  # int8
    texture: Texture


def backgrounds(doc: Document) -> list[Background]:
    """The comparable blot backgrounds of a document."""
    from ..detectors.imagemeta import figure_location

    out: list[Background] = []
    for fig in doc.figures:
        if fig.gray is None or not membrane.may_be_blot(doc, fig):
            continue
        for m in membrane.membranes(fig.gray)[:MAX_MEMBRANES]:
            t = membrane.texture(m)
            if t is None:
                continue
            h, w = fig.gray.shape
            where = {**figure_location(fig, m.box).to_dict(), "level": round(m.level)}
            out.append(Background(where, m.box, (w, h), _quantise(t.coarse()), t))
            if len(out) >= MAX_PER_WORK:
                return out
    return out


def _quantise(v: np.ndarray) -> np.ndarray:
    top = float(np.abs(v).max())
    return np.rint(v / top * 127).astype(np.int8) if top > 1e-9 else np.zeros(v.shape, np.int8)


def _pack(t: Texture) -> tuple[int, bytes, bytes]:
    values = np.rint(t.values / 3 * 127).astype(np.int8)
    return t.values.shape[1], zlib.compress(values.tobytes(), 6), zlib.compress(np.packbits(t.mask).tobytes(), 6)


def _unpack(width: int, values: bytes, mask: bytes) -> Texture:
    n = membrane.HEIGHT * width
    v = np.frombuffer(zlib.decompress(values), np.int8).reshape(membrane.HEIGHT, width).astype(np.float32) * (3 / 127)
    m = np.unpackbits(np.frombuffer(zlib.decompress(mask), np.uint8), count=n).reshape(membrane.HEIGHT, width) > 0
    return Texture(v, m)


class BackgroundIndex:
    """The background tables of a review database. Not thread-safe: the store serialises calls."""

    def __init__(self, db: sqlite3.Connection):
        self.db = db
        for stmt in _SCHEMA.strip().split(";"):
            if stmt.strip():
                db.execute(stmt)
        db.commit()
        self._ids: list[int] = []
        self._works: list[tuple[str, str]] = []  # sha256, work
        self._coarse = np.zeros((0, membrane.COARSE[0] * membrane.COARSE[1]), np.int8)
        self._norms = np.zeros(0, np.float32)
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        rows = self.db.execute("SELECT id, sha256, work, coarse FROM blot_backgrounds ORDER BY id").fetchall()
        self._ids, self._works = [], []
        self._coarse = self._coarse[:0]
        self._norms = self._norms[:0]
        if rows:
            self._append([(r[0], r[1], r[2]) for r in rows], np.stack([np.frombuffer(r[3], np.int8) for r in rows]))
        self._loaded = True

    def _append(self, keys: list[tuple[int, str, str]], coarse: np.ndarray) -> None:
        n = len(self._ids)
        need = n + len(keys)
        if need > len(self._coarse):
            grown = np.zeros((max(need, 2 * len(self._coarse), 256), coarse.shape[1]), np.int8)
            grown[:n] = self._coarse[:n]
            norms = np.ones(len(grown), np.float32)
            norms[:n] = self._norms[:n]
            self._coarse, self._norms = grown, norms
        self._coarse[n:need] = coarse
        self._norms[n:need] = np.maximum(np.linalg.norm(coarse.astype(np.float32), axis=1), 1e-3)
        self._ids.extend(k[0] for k in keys)
        self._works.extend((k[1], k[2]) for k in keys)

    def _candidates(self, item: Background, sha256: str, work: str) -> list[int]:
        """Stored backgrounds whose coarse copy agrees. Other versions of the same page are left
        out; other images of the same page are not."""
        n = len(self._ids)
        q = item.coarse.astype(np.float32)
        q /= max(float(np.linalg.norm(q)), 1e-3)
        scores = np.concatenate([self._coarse[i:min(i + _CHUNK, n)].astype(np.float32) @ q
                                 for i in range(0, n, _CHUNK)]) / self._norms[:n] if n else np.zeros(0)
        out: list[int] = []
        for i in np.argsort(-scores):
            if scores[i] < COARSE_AGREEMENT or len(out) >= MAX_CANDIDATES:
                break
            other_sha, other_work = self._works[i]
            if other_work == work and other_sha != sha256:
                continue
            out.append(self._ids[i])
        return out

    def replace(self, sha256: str, work: str, items: list[Background]) -> None:
        """Store a document's backgrounds in place of those kept for it before, and match them."""
        self._load()
        self._remove(sha256)
        for item in items:
            candidates = self._candidates(item, sha256, work)
            matches = []
            for off in range(0, len(candidates), 500):
                part = candidates[off:off + 500]
                for other, width, values, mask in self.db.execute(
                        f"SELECT id, width, texture, mask FROM blot_backgrounds WHERE id IN ({','.join('?' * len(part))})",
                        part).fetchall():
                    found = membrane.agreement(item.texture, _unpack(width, values, mask))
                    if found.background >= AGREEMENT:
                        matches.append((other, found))
            width, values, mask = _pack(item.texture)
            new = int(self.db.execute(
                "INSERT INTO blot_backgrounds (sha256, work, location, box, width, coarse, texture, mask) VALUES (?,?,?,?,?,?,?,?)",
                (sha256, work, json.dumps(item.location), json.dumps([*item.box, *item.size]), width,
                 item.coarse.tobytes(), values, mask)).lastrowid or 0)
            self._append([(new, sha256, work)], item.coarse[None])
            self._join(new, matches)

    def _join(self, new: int, matches: list[tuple[int, membrane.Agreement]]) -> None:
        picture = group = new
        if matches:
            ids = [m[0] for m in matches]
            rows = {r[0]: (r[1], r[2]) for r in self.db.execute(
                f"SELECT id, picture, grp FROM blot_backgrounds WHERE id IN ({','.join('?' * len(ids))})", ids)}
            same = [m for m in matches if m[1].one_picture]
            if same:
                picture = rows[max(same, key=lambda m: m[1].background + m[1].bands)[0]][0]
            groups = sorted({g for _, g in rows.values()})
            group = groups[0]
            for g in groups[1:]:
                self.db.execute("UPDATE blot_backgrounds SET grp = ? WHERE grp = ?", (group, g))
            # different pictures first: they are what a reviewer needs to see
            kept = sorted(matches, key=lambda m: (m[1].one_picture, -m[1].background))[:KEPT_MATCHES]
            self.db.executemany("INSERT INTO blot_background_matches (a, b, similarity, bands, one_picture) VALUES (?,?,?,?,?)",
                                [(new, b, round(m.background, 3), round(m.bands, 3), int(m.one_picture)) for b, m in kept])
        self.db.execute("UPDATE blot_backgrounds SET picture = ?, grp = ? WHERE id = ?", (picture, group, new))
        if matches:
            self.db.execute("UPDATE blot_backgrounds SET stale = 1 WHERE grp = ?", (group,))

    def _remove(self, sha256: str) -> None:
        old = [r[0] for r in self.db.execute("SELECT id FROM blot_backgrounds WHERE sha256 = ?", (sha256,))]
        if not old:
            return
        marks = ",".join("?" * len(old))
        self.db.execute(f"UPDATE blot_backgrounds SET stale = 1 WHERE grp IN (SELECT grp FROM blot_backgrounds WHERE id IN ({marks}))", old)
        self.db.execute(f"DELETE FROM blot_background_matches WHERE a IN ({marks}) OR b IN ({marks})", old + old)
        self.db.execute(f"DELETE FROM blot_backgrounds WHERE id IN ({marks})", old)
        self._loaded = False
        self._load()

    def take_stale(self) -> list[str]:
        """Documents whose group changed since their report was last brought up to date."""
        out = [r[0] for r in self.db.execute("SELECT DISTINCT sha256 FROM blot_backgrounds WHERE stale = 1")]
        self.db.execute("UPDATE blot_backgrounds SET stale = 0 WHERE stale = 1")
        return out

    def shared_by(self, sha256: str) -> dict[str, Any] | None:
        """What this document shares with others: pairs of different pictures on one background,
        and the size of the largest group. None when there is no such pair."""
        mine = {r[0]: r for r in self.db.execute(
            "SELECT id, location, box, grp FROM blot_backgrounds WHERE sha256 = ?", (sha256,))}
        if not mine:
            return None
        marks = ",".join("?" * len(mine))
        ids = list(mine)
        pairs: dict[tuple[int, int], dict[str, Any]] = {}
        for a, b, similarity, bands in self.db.execute(
                f"SELECT a, b, similarity, bands FROM blot_background_matches WHERE (a IN ({marks}) OR b IN ({marks})) "
                "AND one_picture = 0", (*ids, *ids)):
            own, other = (a, b) if a in mine else (b, a)
            pairs[(own, other)] = {"own": own, "other": other, "similarity": similarity, "bands": bands}
        if not pairs:
            return None
        found = sorted(pairs.values(), key=lambda p: -p["similarity"])
        groups = {mine[p["own"]][3] for p in found}
        gm = ",".join("?" * len(groups))
        size = max(self.db.execute(
            f"SELECT count(DISTINCT picture), count(DISTINCT work) FROM blot_backgrounds WHERE grp IN ({gm}) GROUP BY grp",
            list(groups)).fetchall(), key=lambda r: r[0])
        out = []
        for p in found[:MAX_PAIRS]:
            row = self.db.execute("SELECT sha256, location, box FROM blot_backgrounds WHERE id = ?", (p["other"],)).fetchone()
            if row is not None:
                out.append({"first": json.loads(mine[p["own"]][1]), "first_box": json.loads(mine[p["own"]][2]),
                            "sha256": row[0], "second": json.loads(row[1]), "second_box": json.loads(row[2]),
                            "similarity": p["similarity"], "bands": p["bands"]})
        return {"pairs": out, "total": len(found), "pictures": size[0], "works": size[1]}


def finding(shared: dict[str, Any] | None, sha256: str, papers: dict[str, dict[str, Any]]) -> Finding | None:
    """One finding for the backgrounds a document shares with differently banded images."""
    if not shared or not shared["pairs"]:
        return None
    pairs = []
    for p in shared["pairs"]:
        own, theirs = Location.from_dict(p["first"]), Location.from_dict(p["second"])
        second = {**p["second"], "box": p["second_box"]}
        title = ""
        if p["sha256"] != sha256:
            other = papers.get(p["sha256"]) or {}
            title = other.get("title") or "another page"
            second.update(paper=other.get("id"), format=other.get("format"), title=title)
        pairs.append({
            "first": {**p["first"], "box": p["first_box"]}, "second": second, "transform": "identical", "changes": [],
            "similarity": p["similarity"], "bands_in_common": p["bands"], "matched_by": "blot background",
            "text": f"{own.describe()} and {theirs.describe()}" + (f" of “{title[:80]}”" if title else "")
                    + f": background agreement {p['similarity']:.2f}, band areas in common {p['bands'] * 100:.0f}%"})
    pictures = shared["pictures"]
    return Finding(
        detector=NAME, category=CATEGORY,
        strength=Strength.STRONG if pictures >= STRONG_PICTURES else Strength.MODERATE,
        title=f"The same blot background appears under different bands ({pictures} different images in this collection)",
        evidence="; ".join(p["text"] for p in pairs[:3]) + ("; …" if len(pairs) > 3 else ""),
        location=Location.from_dict(shared["pairs"][0]["first"]),
        explanation=("The faint texture of a blot's background (grain, dust, uneven exposure) is different on every "
                     "membrane and every exposure. Here it is the same in images whose bands differ, so bands or "
                     "background were moved between images. Compare both images with the contrast raised. A membrane "
                     "stripped and probed again, or two crops of one exposure, can share a background legitimately: "
                     "ask for the uncropped original of each."),
        details={"pairs": pairs, "total_pairs": shared["total"], "pictures": pictures, "works": shared["works"]},
    )
