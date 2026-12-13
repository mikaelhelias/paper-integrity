# SPDX-License-Identifier: AGPL-3.0-or-later
"""HTTP client for the lookup services: per-host rate limits, retries, and a SQLite
cache so that a paper (or a batch) is never looked up twice."""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .. import __version__
from ..net import RateGate as _Gate
from ..net import open_url, parse_retry_after

# Requests per second per host, within each service's published limit. Crossref announces its
# current limits in every response (X-Rate-Limit-*, X-Concurrency-Limit); the client follows them.
RATE = {
    "api.crossref.org": 1.0,
    "api.openalex.org": 5.0,
    "export.arxiv.org": 1 / 3,
    "doi.org": 3.0,
    "eutils.ncbi.nlm.nih.gov": 2.0,
    # no published limit found for these two: one request a second, one at a time
    "www.ebi.ac.uk": 1.0,
    "clinicaltrials.gov": 1.0,
}
# Requests in flight at the same time per host.
CONCURRENCY = {"api.crossref.org": 1, "export.arxiv.org": 1, "eutils.ncbi.nlm.nih.gov": 1,
               "www.ebi.ac.uk": 1, "clinicaltrials.gov": 1}
CACHE_DAYS = 30
MAX_WAIT = 30.0  # longest Retry-After honoured; a longer one means the service is closed to us for now
MAX_RESPONSE_BYTES = 10 * 1024 * 1024  # 10 MB cap for API responses stored in lookups.sqlite


@dataclass
class Response:
    status: int  # 0 = network failure
    body: str

    def json(self):
        try:
            return json.loads(self.body)
        except ValueError:
            return None


def default_cache_dir() -> Path:
    if os.environ.get("INTEGRITY_CACHE"):
        return Path(os.environ["INTEGRITY_CACHE"])
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "integrity" / "cache"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "integrity"


class HttpClient:
    def __init__(self, cache_dir: str | Path | None = None, contact: str | None = None, timeout: float = 30.0,
                 openalex_key: str | None = None):
        self.contact = contact
        self.timeout = timeout
        self.openalex_key = openalex_key or os.environ.get("INTEGRITY_OPENALEX_KEY") or None
        self._gates: dict[str, _Gate] = {}
        self._lock = threading.Lock()
        self.requests = 0
        self.cache_hits = 0
        self.blocked: dict[str, str] = {}  # host -> reason; no further requests this run
        cache_dir = Path(cache_dir) if cache_dir else default_cache_dir()
        cache_dir.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(cache_dir / "lookups.sqlite", check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.execute("PRAGMA busy_timeout=5000")
        self._db.execute("CREATE TABLE IF NOT EXISTS http (url TEXT PRIMARY KEY, status INTEGER, body TEXT, fetched REAL)")
        self._db.commit()

    def __enter__(self) -> "HttpClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def user_agent(self) -> str:
        ua = f"integrity/{__version__} (research-integrity reference screening)"
        return ua + (f" mailto:{self.contact}" if self.contact else "")

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def blocked_hosts(self) -> dict[str, str]:
        with self._lock:
            return dict(self.blocked)

    def _gate(self, host: str) -> _Gate:
        with self._lock:
            if host not in self._gates:
                self._gates[host] = _Gate(RATE.get(host, 2.0), CONCURRENCY.get(host, 2))
            return self._gates[host]

    def get(self, url: str, params: dict | None = None) -> Response:
        if params:
            url = url + ("&" if "?" in url else "?") + urllib.parse.urlencode(params)
        row = None
        try:
            with self._lock:
                row = self._db.execute("SELECT status, body, fetched FROM http WHERE url = ?", (url,)).fetchone()
        except sqlite3.Error:
            row = None
        if row and time.time() - row[2] < CACHE_DAYS * 86400:
            with self._lock:
                self.cache_hits += 1
            return Response(row[0], row[1])
        response = self._fetch(url)
        if response.status in (200, 404):  # final answers; 400/5xx/429 are not cached for 30 days
            try:
                with self._lock:
                    self._db.execute(
                        "INSERT OR REPLACE INTO http (url, status, body, fetched) VALUES (?, ?, ?, ?)",
                        (url, response.status, response.body, time.time()),
                    )
                    self._db.commit()
            except sqlite3.Error:
                pass
        return response

    def _fetch(self, url: str) -> Response:
        host = urllib.parse.urlsplit(url).hostname or ""
        with self._lock:
            if host in self.blocked:
                return Response(429, self.blocked[host])
        headers = {"User-Agent": self.user_agent, "Accept": "application/json, */*"}
        if host == "api.openalex.org" and self.openalex_key:
            headers["Authorization"] = f"Bearer {self.openalex_key}"  # a header keeps the key out of cached URLs
        gate = self._gate(host)
        delay = 2.0
        for attempt in range(4):
            with self._lock:
                if host in self.blocked:
                    return Response(429, self.blocked[host])
                self.requests += 1
            try:
                with gate:
                    with self._lock:
                        if host in self.blocked:
                            return Response(429, self.blocked[host])
                    with open_url(url, headers=headers, timeout=self.timeout) as r:
                        gate.adopt(r.headers)
                        data = r.read(MAX_RESPONSE_BYTES + 1)
                        if len(data) > MAX_RESPONSE_BYTES:
                            return Response(0, "")
                        return Response(r.status, data.decode("utf-8", errors="replace"))
            except urllib.error.HTTPError as exc:
                raw = exc.read(256 * 1024) if exc.fp else b""
                body = raw.decode("utf-8", errors="replace")
                retry = exc.headers.get("Retry-After") if exc.headers else None
                wait = parse_retry_after(retry, delay)
                if exc.headers:
                    gate.adopt(exc.headers)
                if exc.code == 429 and wait > MAX_WAIT:
                    with self._lock:
                        self.blocked[host] = body[:500] or "rate limit"
                    return Response(429, body)
                if exc.code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(min(wait, MAX_WAIT))
                    delay *= 2
                    continue
                return Response(exc.code, body)
            except (urllib.error.URLError, TimeoutError, OSError, ValueError):
                if attempt < 3:
                    time.sleep(delay)
                    delay *= 2
                    continue
                return Response(0, "")
        return Response(0, "")


class FakeClient:
    """Answers from a dict {url-substring: (status, body)}; for tests and offline replays."""

    def __init__(self, answers: dict[str, tuple[int, str | dict]]):
        self.answers = answers
        self._lock = threading.Lock()
        self.urls: list[str] = []
        self.requests = 0
        self.cache_hits = 0

    def get(self, url: str, params: dict | None = None) -> Response:
        if params:
            url = url + ("&" if "?" in url else "?") + urllib.parse.urlencode(params)
        with self._lock:
            self.urls.append(url)
            self.requests += 1
        decoded = urllib.parse.unquote_plus(url)
        for key, (status, body) in self.answers.items():
            if key in decoded:
                return Response(status, body if isinstance(body, str) else json.dumps(body))
        return Response(404, "")

    def close(self) -> None:
        pass
