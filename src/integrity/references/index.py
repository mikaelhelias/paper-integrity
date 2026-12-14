# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local reference index built from the OpenAlex works snapshot.

The snapshot (CC0, about 465 million works) is read part by part straight from the public
bucket: each part is downloaded as a stream, only the fields needed to match a reference are
kept (title, first author, year, DOI, arXiv ID, PMID, type, retraction flag, volume, first
page), and nothing else is written to disk. Lookups then take milliseconds and need no network.

Layout of the index folder:
    works.sqlite    the records, with indexes on the identifiers and a full-text title index
    status.json     progress of the current or last update
    settings.json   user settings (automatic updates)

The first build loads rows without indexes and builds them at the end, which is much faster.
Later updates read only the parts that are new in the snapshot's manifest and upsert by
OpenAlex ID, so a work that changed replaces its old record.
"""
from __future__ import annotations

import gzip
import importlib
import json
import multiprocessing
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable

from .. import __version__
from ..net import open_url
from .extract import Reference, tokens
from .sources import Candidate, _first_page

_loads: Callable[[Any], Any]
_gzip: Any
try:  # optional speed-ups (extra "index"): about 2.5x faster JSON, faster gunzip
    import orjson as _orjson

    _loads = _orjson.loads
except ImportError:  # pragma: no cover - exercised only without the extra
    _loads = json.loads
try:
    _gzip = importlib.import_module("isal.igzip")
except ImportError:  # pragma: no cover
    _gzip = gzip

BUCKET = "https://openalex.s3.amazonaws.com/"
MANIFEST = BUCKET + "data/jsonl/works/manifest.json"
USER_AGENT = f"integrity/{__version__} (reference index builder)"
# Types that a reference list does not cite; everything else is kept.
SKIP_TYPES = {"paratext", "peer-review", "grant", "libguides", "supplementary-materials", "erratum", "retraction"}
FREE_SPACE_FIRST_BUILD = 200 * 10**9  # bytes needed before a first build starts
AUTO_UPDATE_DAYS = 7
_ARXIV_URL = re.compile(r"arxiv\.org/(?:abs|pdf)/([a-z\-]+(?:\.[A-Z]{2})?/\d{7}|\d{4}\.\d{4,5})", re.I)
_NUMBER = re.compile(r"(?<![\w.])([A-Za-z]?\d{1,6})(?![\w.])")


def default_index_dir() -> Path:
    if os.environ.get("INTEGRITY_INDEX"):
        return Path(os.environ["INTEGRITY_INDEX"])
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "integrity" / "index"
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "integrity" / "index"


# Records -----------------------------------------------------------------------------

_DOI_PREFIX = re.compile(r"(?i)^https?://(?:dx\.)?doi\.org/")


def record_row(rec: dict) -> tuple | None:
    """The indexed fields of one snapshot record, or None for records a reference cannot cite."""
    if rec.get("type") in SKIP_TYPES or rec.get("is_paratext"):
        return None
    title = (rec.get("title") or rec.get("display_name") or "").strip()
    if len(title) < 3:
        return None
    try:
        oa = int(str(rec.get("id", "")).rsplit("/W", 1)[1])
    except (IndexError, ValueError):
        return None
    doi = _DOI_PREFIX.sub("", (rec.get("doi") or "").strip()).lower() or None
    arxiv = None
    if doi and doi.startswith("10.48550/arxiv."):
        arxiv = doi[len("10.48550/arxiv."):]
    else:
        for loc in rec.get("locations") or ():
            for key in ("landing_page_url", "pdf_url"):
                m = _ARXIV_URL.search(loc.get(key) or "")
                if m:
                    arxiv = m.group(1).lower()
                    break
            if arxiv:
                break
    pmid = None
    raw_pmid = (rec.get("ids") or {}).get("pmid") or ""
    if m := re.search(r"(\d+)\s*$", raw_pmid):
        pmid = int(m.group(1))
    author = None
    authorships = rec.get("authorships") or ()
    if authorships:
        name = ((authorships[0] or {}).get("author") or {}).get("display_name") or ""
        author = name.split()[-1] if name.split() else None
    biblio = rec.get("biblio") or {}
    volume = str(biblio["volume"])[:20] if biblio.get("volume") else None
    return (oa, title[:1000], author, rec.get("publication_year"), doi, arxiv, pmid, rec.get("type"),
            1 if rec.get("is_retracted") else 0, volume, _first_page(biblio.get("first_page")))


def read_part(url: str, opener: Callable[[str], Any] | None = None, retries: int = 3) -> tuple[str, list[tuple], int]:
    """Download one snapshot part as a stream and return (url, rows, compressed bytes read)."""
    opener = opener or _open_url
    delay = 5.0
    for attempt in range(retries + 1):
        rows: list[tuple] = []
        try:
            with opener(url) as resp:
                counter = _CountingReader(resp)
                with _gzip.GzipFile(fileobj=counter) as gz:
                    for line in gz:
                        if not line.strip():
                            continue
                        row = record_row(_loads(line))
                        if row:
                            rows.append(row)
            return url, rows, counter.count
        except (urllib.error.URLError, TimeoutError, OSError, EOFError, ValueError):
            if attempt == retries:
                raise
            time.sleep(delay)
            delay *= 3
    raise RuntimeError("unreachable")


class _CountingReader:
    def __init__(self, raw):
        self.raw, self.count = raw, 0

    def read(self, n: int = -1) -> bytes:
        data = self.raw.read(n)
        self.count += len(data)
        return data

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    def readable(self) -> bool:
        return True


def _open_url(url: str):
    if url.startswith("s3://openalex/"):
        url = BUCKET + url[len("s3://openalex/"):]
    if not url.startswith(BUCKET):
        raise ValueError(f"disallowed OpenAlex snapshot URL: {url!r}")
    return open_url(url, headers={"User-Agent": USER_AGENT}, timeout=120, https_only=True)


def fetch_manifest(opener: Callable[[str], Any] | None = None) -> dict:
    with (opener or _open_url)(MANIFEST) as resp:
        return json.loads(resp.read())


# Store -------------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS works (
    oa INTEGER PRIMARY KEY, title TEXT NOT NULL, author TEXT, year INTEGER, doi TEXT, arxiv TEXT,
    pmid INTEGER, kind TEXT, retracted INTEGER, volume TEXT, page TEXT);
CREATE TABLE IF NOT EXISTS parts (url TEXT PRIMARY KEY, records INTEGER, bytes INTEGER, loaded_at REAL);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""
_INDEXES = """
CREATE UNIQUE INDEX IF NOT EXISTS works_oa ON works(oa);
CREATE INDEX IF NOT EXISTS works_doi ON works(doi) WHERE doi IS NOT NULL;
CREATE INDEX IF NOT EXISTS works_arxiv ON works(arxiv) WHERE arxiv IS NOT NULL;
CREATE INDEX IF NOT EXISTS works_pmid ON works(pmid) WHERE pmid IS NOT NULL;
CREATE INDEX IF NOT EXISTS works_page ON works(page, volume) WHERE page IS NOT NULL AND volume IS NOT NULL;
"""
_FTS = """
CREATE VIRTUAL TABLE IF NOT EXISTS titles USING fts5(
    title, content='works', content_rowid='rowid', detail='none', tokenize='unicode61 remove_diacritics 2');
"""
_TRIGGERS = """
CREATE TRIGGER IF NOT EXISTS works_ai AFTER INSERT ON works BEGIN
    INSERT INTO titles(rowid, title) VALUES (new.rowid, new.title); END;
CREATE TRIGGER IF NOT EXISTS works_ad AFTER DELETE ON works BEGIN
    INSERT INTO titles(titles, rowid, title) VALUES ('delete', old.rowid, old.title); END;
CREATE TRIGGER IF NOT EXISTS works_au AFTER UPDATE OF title ON works BEGIN
    INSERT INTO titles(titles, rowid, title) VALUES ('delete', old.rowid, old.title);
    INSERT INTO titles(rowid, title) VALUES (new.rowid, new.title); END;
"""
_COLUMNS = "oa, title, author, year, doi, arxiv, pmid, kind, retracted, volume, page"
_UPSERT = (f"INSERT INTO works ({_COLUMNS}) VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(oa) DO UPDATE SET "
           "title=excluded.title, author=excluded.author, year=excluded.year, doi=excluded.doi, arxiv=excluded.arxiv, "
           "pmid=excluded.pmid, kind=excluded.kind, retracted=excluded.retracted, volume=excluded.volume, page=excluded.page")
_INSERT = f"INSERT OR REPLACE INTO works ({_COLUMNS}) VALUES (?,?,?,?,?,?,?,?,?,?,?)"


def _connect(path: Path, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        uri = path.resolve().as_uri() + "?mode=ro"
        db = sqlite3.connect(uri, uri=True, check_same_thread=False)
        db.execute("PRAGMA busy_timeout=5000")
        db.execute("PRAGMA mmap_size=268435456")
    else:
        db = sqlite3.connect(path, check_same_thread=False)
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA synchronous=NORMAL")
        db.execute("PRAGMA busy_timeout=5000")
    db.execute("PRAGMA cache_size=-262144")  # 256 MB
    return db


def _meta(db: sqlite3.Connection) -> dict[str, str]:
    try:
        return dict(db.execute("SELECT key, value FROM meta"))
    except sqlite3.OperationalError:
        return {}


# Lookups -----------------------------------------------------------------------------

class ReferenceIndex:
    """Read-only lookups in a finished index."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.path = self.folder / "works.sqlite"
        if not self.path.is_file():
            raise FileNotFoundError(f"no reference index in {self.folder}")
        self._db = _connect(self.path, readonly=True)
        self._lock = threading.Lock()
        meta = _meta(self._db)
        if meta.get("state") != "ready":
            self._db.close()
            raise FileNotFoundError(f"the reference index in {self.folder} is not finished yet")
        self.snapshot_date = meta.get("snapshot_date", "")
        self.records = int(meta.get("records", "0") or 0)
        self.snapshot_year = int(self.snapshot_date[:4]) if self.snapshot_date[:4].isdigit() else 0

    @classmethod
    def open(cls, folder: str | Path | None) -> "ReferenceIndex | None":
        """The index in `folder`, or None when there is no finished index there."""
        try:
            return cls(folder or default_index_dir())
        except (FileNotFoundError, sqlite3.Error):
            return None

    def __enter__(self) -> "ReferenceIndex":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @property
    def label(self) -> str:
        return f"local OpenAlex index (snapshot {self.snapshot_date})"

    def _rows(self, sql: str, params: Iterable) -> list[Candidate]:
        with self._lock:
            rows = self._db.execute(sql, tuple(params)).fetchall()
        return [Candidate(title, author, year, doi, "openalex-local", kind, bool(retracted), volume, page)
                for (title, author, year, doi, kind, retracted, volume, page) in rows]

    _SELECT = "SELECT title, author, year, doi, kind, retracted, volume, page FROM works"

    def by_doi(self, doi: str) -> Candidate | None:
        rows = self._rows(f"{self._SELECT} WHERE doi = ? LIMIT 1", [doi.lower().strip()])
        return rows[0] if rows else None

    def by_arxiv(self, arxiv_id: str) -> Candidate | None:
        aid = re.sub(r"v\d+$", "", arxiv_id.lower().strip())
        rows = self._rows(f"{self._SELECT} WHERE arxiv = ? ORDER BY kind = 'preprint' LIMIT 1", [aid])
        return rows[0] if rows else None

    def by_pmid(self, pmid: str) -> Candidate | None:
        if not str(pmid).isdigit():
            return None
        rows = self._rows(f"{self._SELECT} WHERE pmid = ? LIMIT 1", [int(pmid)])
        return rows[0] if rows else None

    def search_title(self, title: str, limit: int = 30) -> list[Candidate]:
        """Records whose titles contain every word of `title`; if none, its five longest words."""
        words = list(dict.fromkeys(w for w in tokens(title) if len(w) >= 2))[:12]
        if len(words) < 2:
            return []
        attempts = [words]
        if len(words) > 5:
            attempts.append(sorted(words, key=len, reverse=True)[:5])
        for attempt in attempts:
            query = " ".join(f'"{w}"' for w in attempt)
            found = self._rows(
                f"{self._SELECT} WHERE rowid IN (SELECT rowid FROM titles WHERE titles MATCH ? ORDER BY rank LIMIT ?)",
                [query, limit])
            if found:
                return found
        return []

    def search_numbers(self, raw: str, limit: int = 40) -> list[Candidate]:
        """Records whose volume and first page appear next to each other in the reference
        (references without titles: "Surname J., 2019, ApJ, 870, 12")."""
        numbers = _NUMBER.findall(raw)
        pairs: list[tuple[str, str]] = []
        seen_pairs: set[tuple[str, str]] = set()
        for i in range(len(numbers) - 1):
            if re.fullmatch(r"(?:1[89]|20)\d\d", numbers[i]):
                continue
            pair = (numbers[i], numbers[i + 1])
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                pairs.append(pair)
        out: list[Candidate] = []
        for volume, page in pairs[:12]:
            out += self._rows(f"{self._SELECT} WHERE page = ? AND volume = ? LIMIT ?", [page, volume, limit])
        return out

    def search(self, ref: Reference) -> list[Candidate]:
        out = self.search_title(ref.title) if ref.title else []
        if not ref.title or ref.years:
            out += self.search_numbers(ref.raw)
        return out


# Building and updating ---------------------------------------------------------------

def _lower_priority() -> None:
    """Run worker processes below normal priority so a build never slows other programs."""
    try:
        if sys.platform == "win32":
            import ctypes

            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
        else:
            nice = getattr(os, "nice", None)
            if nice is not None:
                nice(10)
    except (OSError, AttributeError):
        pass


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5  # access denied: it exists
        code = ctypes.c_ulong()
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _part_date(url: str) -> str:
    m = re.search(r"updated_date=([\d-]+)", url)
    return m.group(1) if m else ""


_ACTIVE = ("checking", "running", "finalizing")


class IndexUpdater:
    """Builds or updates the index in `folder` from the snapshot. One run at a time per folder.

    `run()` blocks; `start()` runs it in a thread. `status` (also written to status.json) tells
    how far it has got; `stop()` ends it after the parts being read, which are read again next time.
    """

    def __init__(self, folder: str | Path | None = None, workers: int = 2,
                 opener: Callable[[str], Any] | None = None, use_processes: bool = True):
        self.folder = Path(folder) if folder else default_index_dir()
        self.workers = max(1, min(int(workers), 4))
        self.opener = opener
        self.use_processes = use_processes
        self._stop = threading.Event()
        self._state_lock = threading.RLock()
        self._run_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._status: dict[str, Any] = self._read_json("status.json") or {"state": "idle"}
        if self._status.get("state") in _ACTIVE and not self.running_elsewhere():
            self._status["state"] = "stopped"  # a previous run ended without finishing; it resumes

    # Another process (the command line, another review screen) may be running the update.
    @property
    def _lock(self) -> Path:
        return self.folder / "update.lock"

    def running_elsewhere(self) -> bool:
        if self.running:
            return False
        try:
            pid = int(self._lock.read_text(encoding="utf-8").strip() or 0)
        except (OSError, ValueError):
            return False
        return _pid_alive(pid) and pid != os.getpid()

    @property
    def status(self) -> dict[str, Any]:
        if self.running_elsewhere():
            return self._read_json("status.json") or dict(self._status)
        with self._state_lock:
            return dict(self._status)

    # Settings and status -------------------------------------------------------------
    def _read_json(self, name: str) -> dict | None:
        try:
            return json.loads((self.folder / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def _write_json(self, name: str, data: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, indent=1)
        target = self.folder / name
        with self._state_lock:
            fd, tmp_name = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=self.folder)
            tmp = Path(tmp_name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(payload)
                for attempt in range(5):
                    try:
                        tmp.replace(target)
                        return
                    except PermissionError:
                        if attempt == 4:
                            raise
                        time.sleep(0.05 * (attempt + 1))
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise

    @property
    def settings(self) -> dict:
        return {"auto_update": False, "last_check": 0.0, **(self._read_json("settings.json") or {})}

    def set_auto_update(self, enabled: bool) -> dict:
        with self._state_lock:
            settings = self.settings
            settings["auto_update"] = bool(enabled)
            self._write_json("settings.json", settings)
            return settings

    def _set(self, **changes) -> None:
        with self._state_lock:
            self._status.update(changes, updated=time.time())
            snapshot = dict(self._status)
        self._write_json("status.json", snapshot)

    @property
    def running(self) -> bool:
        """An update is running in this process."""
        with self._state_lock:
            return self._thread is not None and self._thread.is_alive()

    def _stop_requested(self) -> bool:
        return self._stop.is_set() or (self.folder / "stop.request").exists()

    def info(self) -> dict:
        """Everything the review screen shows about the index."""
        meta: dict[str, str] = {}
        path = self.folder / "works.sqlite"
        if path.is_file():
            db = None
            try:
                db = _connect(path, readonly=True)
                meta = _meta(db)
            except sqlite3.Error:
                meta = {}
            finally:
                if db is not None:
                    db.close()
        return {
            "folder": str(self.folder),
            "ready": meta.get("state") == "ready",
            "snapshot_date": meta.get("snapshot_date"),
            "records": int(meta.get("records", "0") or 0),
            "built_at": float(meta["built_at"]) if meta.get("built_at") else None,
            "running": self.running or self.running_elsewhere(),
            "status": self.status,
            **{k: v for k, v in self.settings.items() if k in ("auto_update", "last_check")},
        }

    # Planning ------------------------------------------------------------------------
    def plan(self, manifest: dict | None = None) -> dict:
        """What an update would read: the manifest's parts not yet loaded."""
        manifest = manifest or fetch_manifest(self.opener)
        loaded: set[str] = set()
        path = self.folder / "works.sqlite"
        if path.is_file():
            db = _connect(path, readonly=True)
            try:
                loaded = {u for (u,) in db.execute("SELECT url FROM parts")}
            except sqlite3.OperationalError:
                loaded = set()
            finally:
                db.close()
        new = [f for f in manifest.get("files", []) if f["url"] not in loaded]
        new.sort(key=lambda f: _part_date(f["url"]))
        with self._state_lock:
            settings = self.settings
            settings["last_check"] = time.time()
            self._write_json("settings.json", settings)
        return {
            "snapshot_date": manifest.get("date"),
            "parts": new,
            "bytes": sum(f["meta"].get("content_length", 0) for f in new),
            "records": sum(f["meta"].get("record_count", 0) for f in new),
            "loaded_parts": len(loaded),
        }

    def due_for_auto_update(self) -> bool:
        s = self.settings
        return bool(s["auto_update"]) and time.time() - float(s.get("last_check") or 0) > AUTO_UPDATE_DAYS * 86400

    # Running -------------------------------------------------------------------------
    def start(self, on_done: Callable[[dict], None] | None = None) -> bool:
        """Start an update in a background thread; False if one is already running."""
        with self._state_lock:
            if self.running or self.running_elsewhere():
                return False
            self._stop.clear()

            def target():
                try:
                    self.run()
                finally:
                    if on_done:
                        on_done(self.status)

            self._thread = threading.Thread(target=target, name="index-update", daemon=True)
            self._thread.start()
            return True

    def stop(self) -> None:
        """Stop the update, in this process or another one (through a request file)."""
        self._stop.set()
        if self.running_elsewhere():
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder / "stop.request").touch()

    def join(self, timeout: float | None = None) -> None:
        with self._state_lock:
            t = self._thread
        if t is not None:
            t.join(timeout)

    def auto_update(self) -> bool:
        """Start an update if automatic updates are on, a week has passed since the last check,
        and the snapshot has new parts. Only an existing index is updated this way; the first
        build is started by hand. Returns True if an update started."""
        if self.running or self.running_elsewhere() or not self.due_for_auto_update() or not self.info()["ready"]:
            return False
        try:
            if not self.plan()["parts"]:
                return False
        except (OSError, ValueError):
            return False
        return self.start()

    def _acquire_file_lock(self) -> bool:
        lock = self._lock
        for _ in range(2):
            try:
                fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:
                    pid = int(lock.read_text(encoding="utf-8").strip() or 0)
                except (OSError, ValueError):
                    pid = 0
                if _pid_alive(pid):
                    return False
                # Stale lock left by a dead process; remove only if still stale.
                lock.unlink(missing_ok=True)
                continue
            try:
                os.write(fd, str(os.getpid()).encode())
            finally:
                os.close(fd)
            return True
        return False

    def run(self) -> dict:
        if not self._run_lock.acquire(blocking=False):
            return {"state": "error", "message": "another update is already running on this index"}
        try:
            lock = self._lock
            self.folder.mkdir(parents=True, exist_ok=True)
            if not self._acquire_file_lock():
                return {"state": "error", "message": "another update is already running on this index"}
            (self.folder / "stop.request").unlink(missing_ok=True)
            try:
                return self._run()
            except Exception as exc:  # reported on the status; the run can be resumed
                self._set(state="error", message=f"{type(exc).__name__}: {exc}")
                return self.status
            finally:
                lock.unlink(missing_ok=True)
                (self.folder / "stop.request").unlink(missing_ok=True)
        finally:
            self._run_lock.release()

    def _run(self) -> dict:
        self._set(state="checking", message="reading the snapshot manifest", started=time.time())
        plan = self.plan()
        path = self.folder / "works.sqlite"
        db = _connect(path)
        try:
            db.executescript(_SCHEMA)
            meta = _meta(db)
            first_build = meta.get("state") != "ready"
            if not plan["parts"] and not (first_build and plan["loaded_parts"]):
                self._set(state="done", message=f"up to date (snapshot {plan['snapshot_date']})", parts_done=0, parts_total=0)
                return self.status
            # (no parts but an unfinished first build: every part is loaded, only finishing is left)
            if first_build and not plan["loaded_parts"]:
                free = shutil.disk_usage(self.folder).free
                if free < FREE_SPACE_FIRST_BUILD:
                    self._set(state="error", message=f"not enough free disk space: {free / 1e9:.0f} GB free, "
                                                     f"{FREE_SPACE_FIRST_BUILD / 1e9:.0f} GB needed")
                    return self.status
            db.execute("INSERT OR REPLACE INTO meta VALUES ('state', ?)", ("building" if first_build else "ready",))
            db.commit()
            parts = plan["parts"]
            self._set(state="running", snapshot_date=plan["snapshot_date"], parts_total=len(parts), parts_done=0,
                      bytes_total=plan["bytes"], bytes_done=0, records_done=0, first_build=first_build,
                      message=("first build" if first_build else "update") + f": {len(parts)} parts, "
                              f"{plan['bytes'] / 1e9:.1f} GB to read")
            has_oa_index = bool(db.execute("SELECT 1 FROM sqlite_master WHERE type='index' AND name='works_oa'").fetchone())
            insert = _INSERT if (first_build and not has_oa_index) else _UPSERT
            started = time.time()
            bytes_done = parts_done = records_done = 0
            for url, rows, nbytes in self._read_parts([p["url"] for p in parts]):
                with db:
                    db.executemany(insert, rows)
                    db.execute("INSERT OR REPLACE INTO parts VALUES (?, ?, ?, ?)", (url, len(rows), nbytes, time.time()))
                bytes_done += nbytes
                parts_done += 1
                records_done += len(rows)
                rate = bytes_done / max(time.time() - started, 1e-6)
                rem = max(0, plan["bytes"] - bytes_done)
                self._set(parts_done=parts_done, bytes_done=bytes_done,
                          records_done=records_done,
                          eta_s=int(rem / rate) if rate else None)
                if self._stop_requested():
                    break
            if self._stop_requested():
                self._set(state="stopped", message="stopped; the next update continues where this one ended")
                return self.status
            if first_build:
                self._finalize(db)
            self._set(state="finalizing", message="counting records")
            records = db.execute("SELECT count(*) FROM works").fetchone()[0]
            with db:
                db.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", [
                    ("state", "ready"), ("snapshot_date", plan["snapshot_date"] or ""), ("records", str(records)),
                    ("built_at", str(time.time()))])
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self._set(state="done", message=f"index ready: {records:,} works (snapshot {plan['snapshot_date']})", eta_s=0)
            return self.status
        finally:
            db.close()

    def _finalize(self, db: sqlite3.Connection) -> None:
        self._set(state="finalizing", message="indexing identifiers")
        try:
            db.executescript(_INDEXES)
        except sqlite3.IntegrityError:  # a work loaded twice in a legacy table: keep its latest row
            self._set(state="finalizing", message="removing duplicate records")
            db.executescript("DROP INDEX IF EXISTS works_oa;"
                             "DELETE FROM works WHERE rowid NOT IN (SELECT max(rowid) FROM works GROUP BY oa);")
            db.executescript(_INDEXES)
        for message, sql in [("building the title index", _FTS),
                             ("building the title index", "INSERT INTO titles(titles) VALUES ('rebuild')"),
                             ("adding update triggers", _TRIGGERS)]:
            if self._stop_requested():
                raise RuntimeError("stopped while finalizing; the next update finishes the index")
            self._set(state="finalizing", message=message)
            db.executescript(sql)
            db.commit()

    def _read_parts(self, urls: list[str]):
        if not self.use_processes or self.opener is not None:
            for url in urls:
                if self._stop_requested():
                    return
                yield read_part(url, self.opener)
            return
        ctx = multiprocessing.get_context("spawn")
        pool = ctx.Pool(self.workers, initializer=_lower_priority)
        try:
            # Bound in-flight parts to at most 2 * workers so RAM never balloons if SQLite falls behind.
            in_flight: list = []
            it = iter(urls)
            for _ in range(self.workers * 2):
                first_url = next(it, None)
                if first_url is None:
                    break
                in_flight.append(pool.apply_async(read_part, (first_url,)))
            while in_flight:
                if self._stop_requested():
                    break
                res = in_flight.pop(0).get()
                yield res
                if not self._stop_requested():
                    nxt = next(it, None)
                    if nxt is not None:
                        in_flight.append(pool.apply_async(read_part, (nxt,)))
        finally:
            pool.terminate()
            pool.join()
