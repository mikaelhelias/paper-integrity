# SPDX-License-Identifier: AGPL-3.0-or-later
"""Downloads for the harvester: one rate and concurrency limit per service, shared by all
threads; files are streamed to disk with a size limit and written atomically."""
from __future__ import annotations

import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .. import __version__
from ..net import RateGate as _Gate
from ..net import open_url, parse_retry_after

# (requests per second, requests at the same time). arXiv's terms: one request every three
# seconds and one connection at a time, for all of a user's machines together.
LIMITS = {
    "arxiv": (1 / 3, 1),
    "eutils.ncbi.nlm.nih.gov": (2.0, 1),
    "pmc-oa-opendata.s3.amazonaws.com": (5.0, 2),
    "api.biorxiv.org": (2.0, 1),
    "www.biorxiv.org": (1.0, 1),
    "www.medrxiv.org": (1.0, 1),
    "api.openalex.org": (5.0, 2),
}
MAX_BYTES = 200 * 1024 * 1024
MAX_TEXT_BYTES = 20 * 1024 * 1024


class FetchFailed(Exception):
    """A file or page could not be fetched; the job can be retried later."""


def _group(host: str) -> str:
    return "arxiv" if host == "arxiv.org" or host.endswith(".arxiv.org") else host


class Fetcher:
    def __init__(self, timeout: float = 60.0, max_bytes: int = MAX_BYTES, retries: int = 3):
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.retries = retries
        self._gates: dict[str, _Gate] = {}
        self._lock = threading.Lock()
        self.requests = 0
        self.bytes = 0

    @property
    def user_agent(self) -> str:
        return f"integrity/{__version__} (research-integrity screening)"

    def _gate(self, url: str) -> _Gate:
        group = _group(urllib.parse.urlsplit(url).hostname or "")
        with self._lock:
            if group not in self._gates:
                rate, concurrency = LIMITS.get(group, (2.0, 2))
                self._gates[group] = _Gate(rate, concurrency)
            return self._gates[group]

    def _open(self, url: str, sink, *, max_bytes: int | None = None) -> int:
        """Fetch `url` into `sink(chunk)` with retries; returns the number of bytes."""
        limit = self.max_bytes if max_bytes is None else min(self.max_bytes, max_bytes)
        headers = {"User-Agent": self.user_agent}
        gate = self._gate(url)
        delay = 5.0
        for attempt in range(self.retries + 1):
            size = 0
            try:
                with self._lock:
                    self.requests += 1
                with gate, open_url(url, headers=headers, timeout=self.timeout) as resp:
                    sink(None)  # start (again) from empty
                    while chunk := resp.read(1 << 16):
                        size += len(chunk)
                        if size > limit:
                            raise FetchFailed(f"larger than {limit // (1024 * 1024)} MB")
                        sink(chunk)
                with self._lock:
                    self.bytes += size
                return size
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.retries:
                    retry = exc.headers.get("Retry-After") if exc.headers else None
                    time.sleep(min(parse_retry_after(retry, delay), 120.0))
                    delay *= 2
                    continue
                raise FetchFailed(f"HTTP {exc.code}") from exc
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                if attempt < self.retries:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise FetchFailed(str(exc)) from exc
        raise FetchFailed("no answer")

    def text(self, url: str) -> str:
        chunks: list[bytes] = []
        self._open(url, lambda c: chunks.clear() if c is None else chunks.append(c), max_bytes=MAX_TEXT_BYTES)
        return b"".join(chunks).decode("utf-8", errors="replace")

    def download(self, url: str, dest: Path) -> int:
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        state: dict = {"fh": None}

        def sink(chunk):
            if chunk is None:
                if state["fh"]:
                    state["fh"].close()
                state["fh"] = part.open("wb")
            else:
                state["fh"].write(chunk)

        try:
            size = self._open(url, sink)
        except BaseException:
            if state["fh"]:
                state["fh"].close()
                state["fh"] = None
            part.unlink(missing_ok=True)
            raise
        finally:
            if state["fh"]:
                state["fh"].close()
        if size == 0:
            part.unlink(missing_ok=True)
            raise FetchFailed("empty file")
        part.replace(dest)
        return size
