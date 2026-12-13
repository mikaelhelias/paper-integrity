# SPDX-License-Identifier: AGPL-3.0-or-later
"""Figures from company web sites: product pages with their validation images, and the posters and
application notes they link to. The crawl itself is in `web_spider` (Scrapy, optional `web` extra)."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import urlsplit

from .. import __version__
from ..parse.webpage import PAGE_FILE
from .model import Work

REGISTRY = Path(__file__).resolve().parent.parent / "rules" / "vendor_sites.json"
USER_AGENT = f"integrity/{__version__} (research-integrity screening)"
DELAY = 2.0  # seconds between requests to one host, unless the site asks for more
SOURCE = "web"


class NotAllowed(Exception):
    """The site does not permit automated access."""


@dataclass
class Crawl:
    works: list[Work]
    refused: str | None = None


def is_available() -> bool:
    return importlib.util.find_spec("scrapy") is not None


def sites() -> dict[str, dict[str, Any]]:
    """The known vendor sites, by short name."""
    entries = json.loads(REGISTRY.read_text(encoding="utf-8"))["sites"]
    for site in entries.values():
        site["name"] = site["hosts"][0].removeprefix("www.")
    return entries


def resolve(name: str) -> tuple[dict[str, Any], list[str]]:
    """The site for a short name, a host or a page URL, and the pages to start from."""
    known = sites()
    if name.lower() in known:
        return known[name.lower()], []
    url = name if "://" in name else f"https://{name}"
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    if parts.scheme not in ("http", "https") or "." not in host:
        raise ValueError(f"neither a known vendor nor a web address: {name!r} (known: {', '.join(sorted(known))})")
    start = [url] if parts.path.strip("/") else []
    for site in known.values():
        if any(host == h or host.endswith("." + h) for h in site["hosts"]):
            return site, start
    bare = host.removeprefix("www.")
    return {"name": host, "hosts": [host] if host == bare else [host, bare], "access": "unknown",
            "root": f"{parts.scheme}://{parts.netloc}/"}, start


def check_access(site: dict[str, Any], have_permission: bool = False) -> None:
    if site.get("access") == "forbidden" and not have_permission:
        raise NotAllowed(f"{site['name']}: {site.get('note', 'its terms forbid automated access')} ({site.get('terms', '')}). "
                         "Ask the company for permission (then use --have-permission), or save the images by hand and "
                         "check the folder with `integrity review FOLDER --images`.")
    if site.get("access") == "blocked":
        raise NotAllowed(f"{site['name']}: {site.get('note', 'the site turns automated clients away')}. "
                         "Save the images by hand and check the folder with `integrity review FOLDER --images`.")


def _source(site: dict[str, Any]) -> str:
    return re.sub(r"[^a-z0-9.-]+", "_", site["hosts"][0].removeprefix("www."))


def crawl(name: str, folder: Path, *, limit: int = 50, match: str | None = None, documents: bool = True,
          max_images: int = 30, depth: int = 3, delay: float | None = None, sample: int | None = None,
          have_permission: bool = False, log: Callable[[str], None] | None = None) -> Crawl:
    """Crawl a site into `folder` and return the pages and documents as works for the job queue.
    `sample` is a seed: pages are then drawn at random from the sitemaps instead of in order."""
    if not is_available():
        raise RuntimeError("crawling web sites uses the optional Scrapy package: pip install -e .[web]")
    site, start = resolve(name)
    check_access(site, have_permission)
    if match:
        re.compile(match)
    source = _source(site)
    base = folder.resolve() / SOURCE
    base.mkdir(parents=True, exist_ok=True)
    cfg = {
        "site": site, "start": start, "limit": limit, "match": match, "documents": documents, "max_images": max_images,
        "depth": depth, "delay": max(DELAY if delay is None else delay, float(site.get("delay") or 0)), "seed": sample,
        "user_agent": USER_AGENT, "folder": str(base), "cache": str(base.parent / "web-cache"),
        "captures": str(base.parent / "web-captures.jsonl"),
    }
    with tempfile.TemporaryDirectory(dir=base.parent, prefix="crawl-") as tmp:
        out = Path(tmp) / "found.jsonl"
        out.touch()
        config = Path(tmp) / "config.json"
        config.write_text(json.dumps({**cfg, "out": str(out)}), encoding="utf-8")
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(
            [str(Path(__file__).resolve().parents[2]), *filter(None, [os.environ.get("PYTHONPATH")])])}
        with subprocess.Popen([sys.executable, "-m", "integrity.harvest.web_spider", str(config)], env=env,
                              stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace") as proc:
            assert proc.stderr is not None
            for line in proc.stderr:
                if log:
                    log(line.rstrip())
        found = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines() if x.strip()]
    works = list(_works(found, source))
    refused = next((r["reason"] for r in found if r["type"] == "refused"), None)
    if proc.returncode and not works and not refused:
        raise RuntimeError(f"the crawl failed (exit code {proc.returncode})")
    return Crawl(works, refused)


def _works(found: list[dict[str, Any]], source: str) -> Iterator[Work]:
    for r in found:
        if r["type"] == "page":
            yield Work(key=f"{SOURCE}:{source}:{r['ident']}", source=SOURCE, ident=r["ident"], title=r["title"],
                       landing=r["url"], files={"page": PAGE_FILE}, group=f"{SOURCE}:{source}:{r['page']}")
        elif r["type"] == "document":
            ident = re.sub(r"[^\w.-]+", "_", urlsplit(r["url"]).path.strip("/"))[-120:]
            yield Work(key=f"{SOURCE}-doc:{source}:{ident}", source=f"{SOURCE}-doc", ident=f"{source}_{ident}",
                       title=r["title"], landing=r["landing"], files={"pdf": r["url"]})
