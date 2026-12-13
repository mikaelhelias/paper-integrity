# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared HTTP helpers: rate/concurrency gate, Retry-After parsing, URL validation, and safe redirects."""
from __future__ import annotations

import datetime
import email.utils
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


class RateGate:
    """Rate and concurrency limit for one host, shared by all threads."""

    def __init__(self, rate: float, concurrency: int):
        self.interval = 1.0 / rate
        self.limit = concurrency
        self.active = 0
        self.next_slot = 0.0
        self.cond = threading.Condition()

    def __enter__(self):
        with self.cond:
            while self.active >= self.limit:
                self.cond.wait()
            self.active += 1
            slot = max(time.monotonic(), self.next_slot)
            self.next_slot = slot + self.interval
        delay = slot - time.monotonic()
        if delay > 0:
            try:
                time.sleep(delay)
            except BaseException:
                with self.cond:
                    self.active -= 1
                    self.cond.notify()
                raise
        return self

    def __exit__(self, *exc):
        with self.cond:
            self.active -= 1
            self.cond.notify()

    def adopt(self, headers) -> None:
        """Follow the rate and concurrency limits a service announces in its response headers."""
        try:
            limit = int(headers.get("X-Rate-Limit-Limit") or 0)
            interval = float((headers.get("X-Rate-Limit-Interval") or "1s").rstrip("s") or 1)
            concurrency = int(headers.get("X-Concurrency-Limit") or 0)
        except (TypeError, ValueError):
            return
        with self.cond:
            if limit > 0 and interval > 0:
                self.interval = max(interval / limit, 0.02)
            if concurrency > 0:
                self.limit = concurrency
                self.cond.notify_all()


def parse_retry_after(value: str | None, default: float) -> float:
    """Parse an HTTP Retry-After header (seconds, float, or RFC 9110 HTTP-date)."""
    if not value:
        return default
    text = value.strip()
    if not text:
        return default
    try:
        secs = float(text)
        return max(0.0, secs) if secs == secs else default
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        now = datetime.datetime.now(datetime.timezone.utc)
        return max(0.0, (dt - now).total_seconds())
    except (TypeError, ValueError):
        return default


def validate_url(url: str, *, https_only: bool = False) -> urllib.parse.SplitResult:
    """Ensure `url` is a valid HTTP(S) URL with a non-empty hostname (blocks file://, ftp://, etc.)."""
    parsed = urllib.parse.urlsplit(url)
    allowed = ("https",) if https_only else ("https", "http")
    if parsed.scheme.lower() not in allowed or not parsed.hostname:
        raise ValueError(f"disallowed URL scheme or host: {url!r}")
    return parsed


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block redirects to non-HTTP(S) schemes and strip Authorization when crossing origins."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urljoin(req.full_url, newurl)
        new_p = validate_url(target)
        old_p = urllib.parse.urlsplit(req.full_url)
        new_req = super().redirect_request(req, fp, code, msg, headers, target)
        if new_req is not None:
            same_origin = (
                old_p.scheme.lower() == new_p.scheme.lower()
                and (old_p.hostname or "").lower() == (new_p.hostname or "").lower()
                and old_p.port == new_p.port
            )
            if not same_origin:
                new_req.remove_header("Authorization")
                new_req.unredirected_hdrs.pop("Authorization", None)
        return new_req


_OPENER = urllib.request.build_opener(_SafeRedirectHandler())
_POOL = None
_POOL_LOCK = threading.Lock()


def _urllib3_pool():
    global _POOL
    if _POOL is None:
        with _POOL_LOCK:
            if _POOL is None:
                try:
                    import urllib3  # optional speed-up for HTTP keep-alive connection pooling

                    _POOL = urllib3.PoolManager(num_pools=16, maxsize=8, retries=False)
                except ImportError:
                    _POOL = False
    return _POOL or None


class _PooledResponse:
    """File-like wrapper around a urllib3 HTTPResponse matching urllib's interface."""

    def __init__(self, resp):
        self._resp = resp
        self.status = resp.status
        self.headers = resp.headers

    def read(self, amt: int | None = None) -> bytes:
        return self._resp.read(amt, decode_content=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        self._resp.release_conn()


def open_url(url: str, headers: dict[str, str] | None = None, *, timeout: float = 30.0,
             https_only: bool = False, max_redirects: int = 5, data: bytes | None = None) -> Any:
    """Open an HTTP(S) URL with connection pooling (when urllib3 is installed), safe redirect
    handling (no file:// redirects, Authorization stripped across origins), and HTTP error raising."""
    validate_url(url, https_only=https_only)
    hdrs = dict(headers or {})
    pool = _urllib3_pool()
    if pool is None:
        req = urllib.request.Request(url, data=data, headers=hdrs)
        return _OPENER.open(req, timeout=timeout)

    import urllib3.exceptions

    cur_url = url
    cur_headers = dict(hdrs)
    cur_body = data
    method = "POST" if data is not None else "GET"
    for _ in range(max_redirects + 1):
        try:
            resp = pool.request(
                method,
                cur_url,
                body=cur_body,
                headers=cur_headers,
                timeout=timeout,
                preload_content=False,
                redirect=False,
            )
        except urllib3.exceptions.HTTPError as exc:
            raise urllib.error.URLError(str(exc)) from exc

        if resp.status in (301, 302, 303, 307, 308):
            location = resp.headers.get("Location")
            status_code = resp.status
            resp.release_conn()
            if not location:
                raise urllib.error.HTTPError(cur_url, status_code, "redirect without Location", resp.headers, None)
            if status_code in (301, 302, 303):
                method = "GET"
                cur_body = None
            next_url = urllib.parse.urljoin(cur_url, location)
            new_p = validate_url(next_url, https_only=https_only)
            old_p = urllib.parse.urlsplit(cur_url)
            if (
                old_p.scheme.lower() != new_p.scheme.lower()
                or (old_p.hostname or "").lower() != (new_p.hostname or "").lower()
                or old_p.port != new_p.port
            ):
                cur_headers = {k: v for k, v in cur_headers.items() if k.lower() != "authorization"}
            cur_url = next_url
            continue

        if resp.status >= 400:
            body = resp.read(256 * 1024, decode_content=True)
            resp.release_conn()
            import io

            raise urllib.error.HTTPError(cur_url, resp.status, resp.reason or "", resp.headers, io.BytesIO(body))

        return _PooledResponse(resp)

    raise urllib.error.URLError("too many redirects")
