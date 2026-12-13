# SPDX-License-Identifier: AGPL-3.0-or-later
"""The crawl behind `integrity harvest web`, run by `harvest.web` in a process of its own
(Scrapy's event loop can be started once per process):

    python -m integrity.harvest.web_spider CONFIG.json

Pages come from the site's sitemaps, or from following links when it has none. Each page with
images becomes a folder holding the original image files and a `page.json`; linked PDF documents
(posters, application notes) are listed for the normal paper pipeline. Scrapy supplies the polite
part: robots.txt, one request at a time per host, pauses that grow when the site slows down,
retries. A site that refuses (403, 429, a challenge page) is left alone, never worked around."""
from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urldefrag, urljoin, urlsplit

import scrapy
from protego import Protego
from scrapy.crawler import CrawlerProcess
from scrapy.exceptions import CloseSpider
from scrapy.http import Response, TextResponse
from scrapy.pipelines.files import FilesPipeline
from scrapy.selector import Selector

from ..parse.webpage import MARKER, PAGE_FILE

IMAGE_URL = re.compile(r"\.(?:jpe?g|jfif|png|webp|gif|tiff?|bmp)(?:$|[?#])", re.I)
IN_SCRIPT = re.compile(r"(?:https?:)?//[^\s\"'<>()\\]+?\.(?:jpe?g|jfif|png|webp|gif|tiff?)(?:\?[^\s\"'<>()\\]*)?", re.I)
NOT_DATA = re.compile(r"(?:logo|icon|sprite|banner|flag|avatar|placeholder|spinner|loading|social|payment|cart|badge|"
                      r"button|arrow|favicon|newsletter|captcha|pixel|tracking)", re.I)
DOCUMENT = re.compile(r"poster|application[ _-]?note|app[ _-]?note|white[ _-]?paper|technical[ _-]?note|tech[ _-]?note|"
                      r"validation|case[ _-]?study|brochure|publication", re.I)
ASSAYS = (
    ("blot", re.compile(r"western|immunoblot|(?:^|[^a-z])(?:wb|blots?|blotting|sds-?page|gel)(?:[^a-z]|$)", re.I)),
    ("microscopy", re.compile(r"immunofluor|immunocyto|immunohisto|confocal|microscop|fluorescen|micrograph|"
                              r"(?:^|[^a-z])(?:if|icc|ihc|ihc-?p|ihc-?f|staining)(?:[^a-z]|$)", re.I)),
    ("other", re.compile(r"elisa|(?:^|[^a-z])(?:q?rt-?q?pcr|qpcr|dose[ -]response|standard curve|graph|chart|ladder|(?:protein|peptide|dot)[ -]array)(?:[^a-z]|$)", re.I)),
    ("flow cytometry", re.compile(r"flow cytometr|cytometry|(?:^|[^a-z])(?:facs|fc|fcm)(?:[^a-z]|$)", re.I)),
)
REFUSED = (401, 403, 429, 503)
SLOW_DOWN = (429, 503)  # asks for fewer requests: the page is tried once more after a pause
MAX_REFUSALS = 3  # in a row, then the crawl stops
MIN_PAUSE, MAX_PAUSE = 20.0, 180.0  # seconds between requests once a site asked for fewer
MAX_ROBOTS_BYTES = 1024 * 1024
MAX_SITEMAP_BYTES = 200 * 1024 * 1024
MAX_CAPTION = 600


def assay(text: str) -> str | None:
    """What kind of experiment a caption or file name speaks of."""
    return next((name for name, regex in ASSAYS if regex.search(text)), None)


def _clean(text: str | None) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text or "")).strip()


def _largest(srcset: str) -> str | None:
    best: tuple[float, str] | None = None
    for part in srcset.split(", "):
        bits = part.strip().split()
        if not bits:
            continue
        size = 1.0
        if len(bits) > 1:
            try:
                size = float(bits[1].rstrip("wxh"))
            except ValueError:
                pass
        if best is None or size > best[0]:
            best = (size, bits[0].rstrip(","))
    return best[1] if best else None


def _json_images(node: Any) -> Iterator[tuple[str, str]]:
    """(URL, caption) of the images named in a page's JSON-LD."""
    if isinstance(node, list):
        for x in node:
            yield from _json_images(x)
    elif isinstance(node, dict):
        kind = node.get("@type")
        if kind == "ImageObject" or (isinstance(kind, list) and "ImageObject" in kind):
            url = node.get("contentUrl") or node.get("url")
            if isinstance(url, str):
                yield url, _clean(str(node.get("caption") or node.get("description") or node.get("name") or ""))
        value = node.get("image")
        for x in value if isinstance(value, list) else [value]:
            if isinstance(x, str):
                yield x, ""
        for x in node.values():
            if isinstance(x, (dict, list)):
                yield from _json_images(x)


def read_sitemap(body: bytes) -> tuple[list[str], list[str]]:
    """(sitemaps, pages) listed in a sitemap, plain or gzipped."""
    if body[:2] == b"\x1f\x8b":
        body = zlib.decompressobj(wbits=31).decompress(body, MAX_SITEMAP_BYTES)
    xml = Selector(body=body, type="xml")
    xml.remove_namespaces()
    return tuple([u.strip() for u in xml.xpath(f"//{kind}/loc/text()").getall()] for kind in ("sitemap", "url"))  # type: ignore[return-value]


def page_images(response: TextResponse, site: dict[str, Any]) -> list[dict[str, str]]:
    """The figures of a page: URL of the largest version offered, caption, kind of experiment."""
    include = re.compile(site["images"]) if site.get("images") else None
    exclude = re.compile(site["not_images"]) if site.get("not_images") else None
    found: dict[str, dict[str, str]] = {}

    def add(url: str | None, caption: str) -> None:
        if not url or url.startswith("data:"):
            return
        url = urldefrag(response.urljoin(url.strip()))[0]
        for old, new in site.get("larger") or []:
            url = re.sub(old, new, url)
        if not url.startswith(("http://", "https://")) or not (IMAGE_URL.search(url) or (include and include.search(url))):
            return
        if (include and not include.search(url)) or (exclude and exclude.search(url)):
            return
        if not include and (NOT_DATA.search(urlsplit(url).path) or NOT_DATA.search(caption[:60])):
            return
        key = url.split("?")[0] if IMAGE_URL.search(url.split("?")[0]) else url
        caption = _clean(caption)[:MAX_CAPTION]
        kept = found.setdefault(key, {"url": url, "caption": ""})
        if len(caption) > len(kept["caption"]):
            kept["caption"] = caption

    for img in response.css("img"):
        a = img.attrib
        caption = max((_clean(x) for x in (
            a.get("data-caption"), a.get("alt"), a.get("title"),
            " ".join(img.xpath("ancestor::figure[1]//figcaption//text()").getall()))), key=len)
        linked = img.xpath("ancestor::a[1]/@href").get()
        if linked and IMAGE_URL.search(linked):  # a thumbnail linked to the full image
            add(linked, caption)
            continue
        large = next((a[k] for k in ("data-zoom-image", "data-large", "data-full", "data-original") if a.get(k)), None)
        sets = a.get("srcset") or a.get("data-srcset")
        add(large or (_largest(sets) if sets else None) or a.get("data-src") or a.get("data-lazy") or a.get("src"), caption)
    for link in response.css("a[href]"):
        if IMAGE_URL.search(link.attrib["href"]):
            add(link.attrib["href"], link.attrib.get("title") or link.attrib.get("data-caption") or " ".join(link.css("::text").getall()))
    for script in response.css('script[type="application/ld+json"]::text').getall():
        try:
            for url, caption in _json_images(json.loads(script)):
                add(url, caption)
        except (ValueError, RecursionError):
            continue
    if include:  # images that only a script on the page names
        for url in IN_SCRIPT.findall(response.text.replace("\\/", "/").replace("\\u002F", "/").replace("\\u003d", "=")):
            add(url, "")
    else:
        add(response.css('meta[property="og:image"]::attr(content)').get(), "")
    out = list(found.values())
    for f in out:
        name = re.sub(r"[-_+.%]", " ", urlsplit(f["url"]).path.rsplit("/", 1)[-1])
        f["assay"] = assay(f["caption"]) or assay(name) or ""
    out.sort(key=lambda f: f["assay"] == "")  # recognised data figures first
    return out


class Originals(FilesPipeline):
    """Keeps each image exactly as served. Scrapy's image pipeline would save it again as JPEG,
    which destroys the fine traces the checks look for."""

    def file_path(self, request, response=None, info=None, *, item=None):
        suffix = Path(urlsplit(request.url).path).suffix.lower()
        suffix = suffix if re.fullmatch(r"\.\w{3,5}", suffix) else ".img"
        return f"{hashlib.sha1(request.url.encode()).hexdigest()}{suffix}"


# pages without figures of products, not worth a request
ASIDE = re.compile(r"/(?:account|log-?in|sign-?in|register|cart|basket|checkout|wish-?list|compare|privacy[\w-]*|cookies?[\w-]*|"
                   r"careers?|jobs|contact(?:-us)?|newsletter)(?:[/?.]|$)", re.I)


def largest_versions(files: list[tuple[dict[str, str], Path]]) -> list[tuple[dict[str, str], Path]]:
    """Without the smaller versions of an image: sites serve one file name from a folder per size."""
    best: dict[str, int] = {}
    for f, path in files:
        name = urlsplit(f["url"]).path.rsplit("/", 1)[-1]
        best[name] = max(best.get(name, 0), path.stat().st_size)
    out = []
    for f, path in files:
        name = urlsplit(f["url"]).path.rsplit("/", 1)[-1]
        telling = len(name) >= 12 and any(c.isdigit() for c in name)  # not "image.jpg", "wb.png"
        if not telling or path.stat().st_size == best[name]:
            out.append((f, path))
    return out


class PageFolders:
    """Writes each page's folder once its images have arrived."""

    def open_spider(self, spider=None):
        self.seen: set[str] = set()

    def process_item(self, item, spider=None):
        cfg = item.pop("_config")
        store, out = Path(cfg["cache"]), Path(cfg["folder"])
        by_url = {f["url"]: f for f in item.get("files") or []}
        arrived = [(f, store / by_url[f["url"]]["path"]) for f in item["images"] if f["url"] in by_url]
        arrived = largest_versions([(f, source) for f, source in arrived if source.is_file()])
        images, got = [], {}
        for f, source in arrived:
            data = source.read_bytes()
            sha = hashlib.sha256(data).hexdigest()
            if sha in got:
                continue
            suffix = source.suffix if source.suffix != ".img" else ".jpg"
            suffix = ".jpg" if suffix == ".jfif" else suffix
            stem = re.sub(r"[^\w.-]+", "_", Path(urlsplit(f["url"]).path).stem)[:60].strip("._") or "image"
            got[sha] = name = f"{len(images) + 1:02d}_{stem}{suffix}"
            images.append({"file": name, "url": f["url"], "caption": f["caption"], "assay": f["assay"], "sha256": sha,
                           "_from": source})
        if not images:
            return item
        page = {MARKER: 1, "url": item["url"], "site": item["site"], "title": item["title"],
                "images": [{k: v for k, v in i.items() if k != "_from"} for i in images]}
        text = json.dumps(page, ensure_ascii=False, indent=1)
        # the page as it is now: a later crawl that finds other images is a new work, and both are kept
        version = hashlib.sha256("".join(i["sha256"] for i in images).encode()).hexdigest()[:8]
        ident = f"{item['ident']}-{version}"
        folder = out / ident
        folder.mkdir(parents=True, exist_ok=True)
        for i in images:
            shutil.copyfile(i["_from"], folder / i["file"])
        (folder / PAGE_FILE).write_text(text, encoding="utf-8")
        with open(cfg["captures"], "a", encoding="utf-8") as fh:  # when each version was seen
            fh.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ident": ident,
                                 "url": item["url"], "images": {i["url"]: i["sha256"] for i in images}}) + "\n")
        emit(cfg, {"type": "page", "ident": ident, "page": item["ident"], "url": item["url"], "title": item["title"],
                   "images": len(images)})
        return item


def emit(cfg: dict[str, Any], record: dict[str, Any]) -> None:
    with open(cfg["out"], "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


class WebSpider(scrapy.Spider):
    name = "integrity"
    handle_httpstatus_list = list(REFUSED)

    def __init__(self, config: dict[str, Any], robots: Protego, **kwargs: Any):
        super().__init__(**kwargs)
        self.cfg = config
        self.site = config["site"]
        self.hosts = [h.lower() for h in self.site["hosts"]]
        self.root = site_root(self.site)
        self.robots = robots
        self.limit = int(config["limit"])
        self.taken = 0  # pages asked for
        self.saved = 0
        self.documents: set[str] = set()
        self.refusals = 0
        self.pages = re.compile(self.site["pages"]) if self.site.get("pages") else None
        self.lists = re.compile(self.site["lists"]) if self.site.get("lists") else None
        self.listed = 0  # listing pages asked for
        self.match = re.compile(config["match"], re.I) if config.get("match") else None
        self.random = random.Random(config["seed"]) if config.get("seed") is not None else None
        self.todo: list[str] = []  # sitemaps still to read, one at a time
        self.seen: set[str] = set()

    async def start(self):
        if self.cfg.get("start"):
            for url in self.cfg["start"]:
                if (r := self._page(url, 0)) is not None:
                    yield r
            return
        self.todo = list(self.site.get("sitemaps") or []) or list(self.robots.sitemaps)
        first = self._next_sitemap() if self.todo else self._list(self.root, 0) if self.lists else self._page(self.root, 0)
        if first is not None:
            yield first

    def _allowed(self, url: str) -> bool:
        host = (urlsplit(url).hostname or "").lower()
        return any(host == h or host.endswith("." + h) for h in self.hosts)

    # sitemaps: read one after the other, only until enough pages are found
    def _next_sitemap(self):
        while self.todo and self.taken < self.limit:
            url = self.todo.pop(0)
            if url not in self.seen:
                self.seen.add(url)
                return scrapy.Request(url, self.read_sitemap, errback=self.sitemap_failed, dont_filter=True)
        return None

    def sitemap_failed(self, failure):
        if (r := self._next_sitemap()) is not None:
            yield r

    def read_sitemap(self, response: Response):
        if self._refused(response):
            if (r := self._again(response)) is not None:
                yield r
            return
        try:
            more, urls = read_sitemap(response.body)
        except (ValueError, zlib.error) as exc:
            self.logger.warning("unreadable sitemap %s: %s", response.url, exc)
            more, urls = [], []
        if self.random:
            self.random.shuffle(more)
            self.random.shuffle(urls)
        likely = [u for u in more if re.search(r"product|antibod|catalog|item", u, re.I)]
        self.todo = likely + [u for u in more if u not in likely] + self.todo
        for url in urls:
            if self.taken >= self.limit:
                break
            if self._allowed(url) and (not self.pages or self.pages.search(url)) and (not self.match or self.match.search(url)) \
                    and (r := self._page(url, None)) is not None:
                yield r
        if (r := self._next_sitemap()) is not None:
            yield r

    def _page(self, url: str, depth: int | None):
        url = urldefrag(url)[0]
        if url in self.seen or self.taken >= self.limit:
            return None
        self.seen.add(url)
        self.taken += 1
        return scrapy.Request(url, self.parse, meta={"level": depth}, priority=-(depth or 0))

    def _list(self, url: str, depth: int):
        """A page that lists products: read for its links, not counted as one of the pages asked for."""
        if url in self.seen or self.taken >= self.limit or self.listed >= self.limit:
            return None
        self.seen.add(url)
        self.listed += 1
        return scrapy.Request(url, self.parse, meta={"level": depth}, priority=-depth)

    def _links(self, response: Response) -> list[str]:
        """The pages a page links to, in order; at random when a random sample was asked for."""
        urls = [urldefrag(response.urljoin(a.attrib["href"]))[0] for a in response.css("a[href]")]
        urls = [u for u in dict.fromkeys(urls) if u.startswith(("http://", "https://")) and not ASIDE.search(u)]
        if self.random:
            self.random.shuffle(urls)
        return urls

    def _refused(self, response: Response) -> bool:
        if response.status not in REFUSED:
            self.refusals = 0
            return False
        self.refusals += 1
        if self.refusals >= MAX_REFUSALS:
            emit(self.cfg, {"type": "refused", "reason": f"the site answered HTTP {response.status} {self.refusals} times in a row"})
            raise CloseSpider("refused")
        return True

    def _again(self, response: Response):
        """A page asked for once more, at a much slower pace, when the site said it was too fast."""
        if response.status not in SLOW_DOWN or response.request is None or response.meta.get("again"):
            return None
        asked = (response.headers.get("Retry-After") or b"").decode("latin-1").strip()
        pause = min(MAX_PAUSE, max(MIN_PAUSE, float(asked) if asked.isdigit() else 0.0))
        for slot in self.crawler.engine.downloader.slots.values():
            slot.delay = max(slot.delay, pause)
        return response.request.replace(dont_filter=True, meta={"level": response.meta.get("level"), "again": True})

    def parse(self, response: Response, **kwargs: Any):
        if self._refused(response):
            if (r := self._again(response)) is not None:
                yield r
            return
        if not isinstance(response, TextResponse):
            return
        title = _clean(response.css('meta[property="og:title"]::attr(content)').get() or
                       " ".join(response.css("h1 ::text").getall()) or response.css("title::text").get())[:300]
        listing = self.lists is not None and not (self.pages and self.pages.search(response.url))
        images = [] if listing else page_images(response, self.site)[:int(self.cfg["max_images"])]
        if images:
            slug = re.sub(r"[^\w]+", "-", urlsplit(response.url).path).strip("-")[-60:].strip("-") or "home"
            yield {"_config": self.cfg, "url": response.url, "site": self.site["name"], "title": title or response.url,
                   "ident": f"{slug}-{hashlib.sha1(response.url.encode()).hexdigest()[:8]}",
                   "images": images, "file_urls": [f["url"] for f in images]}
        for link in response.css("a[href]"):
            url = urldefrag(response.urljoin(link.attrib["href"]))[0]
            if not url.startswith(("http://", "https://")):
                continue
            if urlsplit(url).path.lower().endswith(".pdf"):
                text = _clean(" ".join(link.css("::text").getall()) or link.attrib.get("title"))
                if self.cfg["documents"] and url not in self.documents and self._allowed(url) and DOCUMENT.search(f"{url} {text}") \
                        and self.robots.can_fetch(url, self.settings["USER_AGENT"]):
                    self.documents.add(url)
                    emit(self.cfg, {"type": "document", "url": url, "title": text or Path(urlsplit(url).path).name,
                                    "landing": response.url})
        yield from self._follow(response)

    def _follow(self, response: Response):
        level, deepest = response.meta.get("level"), int(self.cfg["depth"])
        if level is None or level >= deepest:
            return
        # a random sample takes a few products from each listing page, not all from the first
        share = max(2, self.limit // 10) if self.random and self.lists else self.limit
        for url in self._links(response):
            if not self._allowed(url) or IMAGE_URL.search(url) or urlsplit(url).path.lower().endswith(".pdf"):
                continue
            if self.lists is not None and self.pages is not None:
                if self.pages.search(url):
                    if share > 0 and (self.match is None or self.match.search(url)) and (r := self._page(url, deepest)) is not None:
                        share -= 1
                        yield r
                elif self.lists.search(url) and (r := self._list(url, level + 1)) is not None:
                    yield r
            elif (self.match is None or level + 1 < deepest or self.match.search(url)) \
                    and (r := self._page(url, level + 1)) is not None:
                yield r


def site_root(site: dict[str, Any]) -> str:
    return str(site.get("root") or f"https://{site['hosts'][0]}/")


def read_robots(cfg: dict[str, Any]) -> Protego:
    """The site's robots.txt, read before the crawl starts so that the delay it asks for holds from the
    first request. A site that refuses it, or cannot serve it, is not crawled (RFC 9309)."""
    request = urllib.request.Request(urljoin(site_root(cfg["site"]), "/robots.txt"), headers={"User-Agent": cfg["user_agent"]})
    try:
        with urllib.request.urlopen(request, timeout=45) as answer:
            text = answer.read(MAX_ROBOTS_BYTES).decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        if exc.code in REFUSED or exc.code >= 500:
            raise PermissionError(f"robots.txt answered HTTP {exc.code}") from exc
        text = ""  # none: no rules
    except OSError as exc:
        raise PermissionError(f"robots.txt could not be read ({exc})") from exc
    return Protego.parse(text)


def settings(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "USER_AGENT": cfg["user_agent"],
        "ROBOTSTXT_OBEY": True,
        "CONCURRENT_REQUESTS": 4,
        "CONCURRENT_REQUESTS_PER_DOMAIN": 1,
        "DOWNLOAD_DELAY": float(cfg["delay"]),
        "AUTOTHROTTLE_ENABLED": True,
        "AUTOTHROTTLE_START_DELAY": float(cfg["delay"]),
        "AUTOTHROTTLE_MAX_DELAY": 60.0,
        "AUTOTHROTTLE_TARGET_CONCURRENCY": 1.0,
        "DOWNLOAD_TIMEOUT": 60,
        "DOWNLOAD_MAXSIZE": 40 * 1024 * 1024,
        "RETRY_TIMES": 2,
        "RETRY_HTTP_CODES": [500, 502, 504, 408],
        "COOKIES_ENABLED": False,
        "TELNETCONSOLE_ENABLED": False,
        "REMOTE_CONTROL_ENABLED": False,  # would write to the user's profile folder
        "MEMUSAGE_ENABLED": False,
        "LOG_LEVEL": "WARNING",
        "ITEM_PIPELINES": {Originals: 100, PageFolders: 200},
        "FILES_STORE": cfg["cache"],
        "FILES_EXPIRES": 1,  # days: a later crawl sees replaced images
        "MEDIA_ALLOW_REDIRECTS": True,
    }


def main(argv: list[str]) -> int:
    cfg = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    try:
        robots = read_robots(cfg)
    except PermissionError as exc:
        emit(cfg, {"type": "refused", "reason": str(exc)})
        return 0
    cfg["delay"] = max(float(cfg["delay"]), float(robots.crawl_delay(cfg["user_agent"]) or 0))
    process = CrawlerProcess(settings(cfg))
    process.crawl(WebSpider, config=cfg, robots=robots)
    process.start()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
