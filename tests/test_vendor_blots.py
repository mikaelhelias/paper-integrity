# SPDX-License-Identifier: AGPL-3.0-or-later
"""Single blot images from company web sites: backgrounds, saved pages, the crawl."""
from __future__ import annotations

import dataclasses
import hashlib
import http.server
import json
import sys
import threading
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from integrity.check import check_file  # noqa: E402
from integrity.cli import main  # noqa: E402
from integrity.detectors.blotbackground import SOLID  # noqa: E402
from integrity.harvest import company, web  # noqa: E402
from integrity.harvest.run import run_jobs  # noqa: E402
from integrity.images import keypoints, membrane  # noqa: E402
from integrity.images.product_photo import is_product_photo  # noqa: E402
from integrity.parse import detect_format, load_document  # noqa: E402
from integrity.parse.webpage import MARKER, page_caption  # noqa: E402
from integrity.review.server import source_image  # noqa: E402
from integrity.ruleset import load_rules  # noqa: E402
from integrity.store import Store  # noqa: E402

BLOTS = ["blot-backgrounds", "shared-blot-backgrounds"]


def background(seed: int, shape=(240, 300), level=205.0, spread=2.2):
    """A membrane with fine grain and slow unevenness."""
    rng = np.random.default_rng(seed)
    grain = cv2.GaussianBlur(rng.normal(0, 1, shape).astype(np.float32), (0, 0), 1.2)
    broad = cv2.GaussianBlur(rng.normal(0, 1, shape).astype(np.float32), (0, 0), 5)
    return level + spread * grain / grain.std() + 0.8 * spread * broad / broad.std()


def with_bands(bg, bands):
    out = bg.copy()
    for x, y in bands:
        blob = np.zeros(bg.shape, np.float32)
        cv2.ellipse(blob, (x, y), (22, 6), 0, 0, 360, 1.0, -1)
        out -= 150 * cv2.GaussianBlur(blob, (0, 0), 2)
    return out


def on_page(img):
    page = np.full((img.shape[0] + 80, img.shape[1] + 100), 255, np.uint8)
    page[40:40 + img.shape[0], 70:70 + img.shape[1]] = np.clip(np.rint(img), 0, 249).astype(np.uint8)
    return page


def write(path: Path, img) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix, img)
    assert ok
    path.write_bytes(data.tobytes())
    return path


ONE, TWO = [(60, 60), (160, 60)], [(110, 170), (230, 150)]


def test_membrane_is_found_on_its_page():
    (m,) = membrane.membranes(on_page(with_bands(background(1), ONE)))
    x0, y0, x1, y1 = m.box
    assert 70 <= x0 < 95 and 40 <= y0 < 65 and 345 < x1 <= 370 and 255 < y1 <= 280
    assert abs(m.level - 205) <= 3
    assert membrane.membranes(np.full((200, 200), 30, np.uint8)) == []  # a dark field is not a blot


def test_same_background_under_other_bands():
    def texture(seed, bands):
        return membrane.texture(membrane.membranes(on_page(with_bands(background(seed), bands)))[0])

    same = membrane.agreement(texture(1, ONE), texture(1, TWO))
    assert same.background > 0.8 and same.bands < 0.3 and not same.one_picture
    copy = membrane.agreement(texture(1, ONE), texture(1, ONE))
    assert copy.background > 0.99 and copy.bands > 0.99 and copy.one_picture
    assert membrane.agreement(texture(1, ONE), texture(2, ONE)).background < 0.3
    # one band moved beside a ladder that stays: still two pictures
    ladder = [(34, y) for y in range(24, 225, 20)]
    moved = membrane.agreement(texture(1, [*ladder, (200, 60)]), texture(1, [*ladder, (200, 170)]))
    assert moved.background > 0.8 and moved.bands > 0.7 and not moved.one_picture


def test_frames_do_not_count_as_background():
    def strip(seed):
        img = np.full((300, 60), 205.0)
        img += np.random.default_rng(seed).normal(0, 1.2, img.shape)
        img[:, :6] -= 9
        img[:, -6:] -= 9
        img[:6] -= 9
        return membrane.texture(membrane.Membrane((0, 0, 60, 300), 205.0, np.clip(np.rint(img), 0, 249).astype(np.uint8),
                                                  np.ones(img.shape, bool)))

    assert membrane.agreement(strip(1), strip(2)).background < 0.3


def test_painted_patch(tmp_path):
    clean = with_bands(background(3), ONE)
    painted = clean.copy()
    painted[120:200, 60:240] = 205
    found = check_file(write(tmp_path / "painted.png", on_page(painted)), load_rules(), tools=BLOTS)["findings"]
    assert [f["category"] for f in found] == ["blot_background_painted"]
    box = found[0]["details"]["boxes"][0]
    assert abs(box[0] - 130) < 8 and abs(box[1] - 160) < 8
    # clipped at the lightest tone: flat, but not painted
    clipped = np.minimum(clean, 203)
    assert check_file(write(tmp_path / "clipped.png", on_page(clipped)), load_rules(), tools=BLOTS)["findings"] == []
    assert check_file(write(tmp_path / "clean.png", on_page(clean)), load_rules(), tools=BLOTS)["findings"] == []


def test_cloned_patch(tmp_path):
    img = with_bands(background(4), ONE)
    img[160:210, 20:120] = img[100:150, 180:280]
    found = check_file(write(tmp_path / "cloned.png", on_page(img)), load_rules(), tools=BLOTS)["findings"]
    assert [f["category"] for f in found] == ["blot_background_cloned"]


def save_page(folder: Path, url: str, images: dict[str, object], title="Product") -> Path:
    entries = []
    for name, img in images.items():
        write(folder / name, img)
        entries.append({"file": name, "url": f"{url}/{name}", "caption": f"Western blot {name}"})
    page = folder / "page.json"
    page.write_text(json.dumps({MARKER: 1, "url": url, "site": "Vendor", "title": title, "images": entries}), encoding="utf-8")
    return page


def test_saved_page_is_a_document(tmp_path):
    page = save_page(tmp_path / "p", "https://vendor.example/a", {
        "one.png": on_page(with_bands(background(1), ONE)), "two.webp": on_page(with_bands(background(2), TWO))})
    assert detect_format(page) == "webpage"
    doc = load_document(page)
    assert [f.source for f in doc.figures] == ["one.png", "two.webp"]
    assert doc.metadata["url"] == "https://vendor.example/a"
    assert page_caption(page, "two.webp")["runs"] == [["Western blot two.webp", False]]
    assert source_image(str(page), "two.webp")[:4] == b"\x89PNG"
    assert source_image(str(page), "../p/two.webp") is None
    outside = json.loads(page.read_text(encoding="utf-8"))
    write(tmp_path / "secret.png", on_page(background(5)))
    outside["images"] = [{"file": "../secret.png"}]
    page.write_text(json.dumps(outside), encoding="utf-8")
    assert load_document(page).figures == []


def test_ordinary_json_is_not_a_page(tmp_path):
    (tmp_path / "data.json").write_text('{"images": []}', encoding="utf-8")
    assert detect_format(tmp_path / "data.json") != "webpage"


def test_shared_background_is_reported_on_every_page(tmp_path):
    pages = [save_page(tmp_path / str(i), f"https://vendor.example/{i}", {"wb.png": on_page(with_bands(background(seed), bands))}, f"Antibody {i}")
             for i, (seed, bands) in enumerate([(1, ONE), (1, TWO), (9, ONE), (1, [(200, 90)]), (1, ONE)])]
    with Store(str(tmp_path / "r.sqlite")) as store:
        for p in pages:
            store.add_report(check_file(p, load_rules(), collection=store, group=str(p), tools=BLOTS))
        assert store.refresh_backgrounds() > 0
        found = {}
        for row in store.papers():
            report = store.paper(row["id"])["report"]
            found[report["paper"]["title"]] = report["findings"]
        assert found["Antibody 2"] == []  # its own background
        for n in (0, 1, 3, 4):
            (f,) = found[f"Antibody {n}"]
            assert f["category"] == "blot_background_reuse" and f["strength"] == "strong" and f["tool"] == "shared-blot-backgrounds"
            assert f["details"]["pictures"] == 3  # pages 0 and 4 show one picture
            assert all(p["second"]["paper"] for p in f["details"]["pairs"])
        # checked again, nothing is counted twice
        store.add_report(check_file(pages[0], load_rules(), collection=store, group=str(pages[0]), tools=BLOTS))
        store.refresh_backgrounds()
        assert store.refresh_backgrounds() == 0
        assert store._background_index().db.execute("SELECT count(*) FROM blot_backgrounds").fetchone()[0] == 5


def test_versions_of_one_page_are_not_compared(tmp_path):
    with Store(str(tmp_path / "r.sqlite")) as store:
        for i, bands in enumerate((ONE, TWO)):
            p = save_page(tmp_path / str(i), "https://vendor.example/a", {"wb.png": on_page(with_bands(background(1), bands))})
            store.add_report(check_file(p, load_rules(), collection=store, group="same page", tools=BLOTS))
        store.refresh_backgrounds()
        assert all(not store.paper(row["id"])["report"]["findings"] for row in store.papers())


def test_review_takes_hand_saved_images_when_asked(tmp_path):
    save_page(tmp_path / "in" / "page", "https://vendor.example/a", {"wb.png": on_page(with_bands(background(7), ONE))})
    # names that differ in a trailing number only are still separate images
    write(tmp_path / "in" / "blot.png", on_page(with_bands(background(1), ONE)))
    write(tmp_path / "in" / "blot_1.png", on_page(with_bands(background(1), TWO)))
    for images, expected in ((False, 1), (True, 3)):
        db = tmp_path / f"{images}.sqlite"
        args = ["review", str(tmp_path / "in"), "--db", str(db), "--no-serve", "--offline", "--tools", ",".join(BLOTS)]
        assert main(args + (["--images"] if images else [])) == 0
        with Store(str(db)) as store:
            papers = store.papers()
            assert len(papers) == expected
            if images:
                flagged = [store.paper(p["id"])["report"] for p in papers]
                assert sum(bool(r["findings"]) for r in flagged) == 2


# --- pictures that are not data, or are shown twice -------------------------------------------

def bottle(text: str, cap=90, size=(450, 450)):
    """A labelled container on a studio background that darkens downwards."""
    h, w = size
    img = np.repeat(np.linspace(252, 190, h, dtype=np.float32)[:, None], w, 1)
    cv2.rectangle(img, (150, 130), (300, 400), 120, -1)
    cv2.rectangle(img, (185, 70), (265, 130), cap, -1)
    cv2.rectangle(img, (165, 210), (285, 300), 245, -1)
    img = np.rint(img).astype(np.uint8)
    cv2.putText(img, text, (172, 250), 0, 0.6, 30, 1, cv2.LINE_AA)
    return np.clip(np.rint(cv2.GaussianBlur(img, (0, 0), 0.8)), 0, 255).astype(np.uint8)


def chart(seed: int):
    """A titration curve on ruled paper."""
    img = np.full((420, 580), 248, np.uint8)
    img[::32], img[:, ::24] = 225, 225
    x = np.arange(580)
    y = 360 - 300 / (1 + np.exp(-(x - 200 - 60 * seed) / 35))
    cv2.polylines(img, [np.stack([x, y], 1).astype(np.int32)], False, 90, 2, cv2.LINE_AA)
    return img


def test_product_photos_are_left_out(tmp_path):
    assert is_product_photo(bottle("PBS 10X")) and is_product_photo(bottle("TBS", cap=60))
    assert not is_product_photo(on_page(with_bands(background(1), ONE)))
    shaded = with_bands(background(1), ONE) - np.linspace(0, 60, 300)[None]  # an unevenly exposed blot has no label on it
    assert not is_product_photo(np.clip(shaded, 0, 255).astype(np.uint8))
    page = save_page(tmp_path / "p", "https://vendor.example/a", {"PBS.png": bottle("PBS"), "TBS.png": bottle("TBS"),
                                                                  "wb.png": on_page(with_bands(background(1), ONE))})
    doc = load_document(page)
    assert [f.source for f in doc.figures] == ["wb.png"]
    assert [w.split(":")[0] for w in doc.warnings] == ["PBS.png", "TBS.png"]


def test_charts_are_not_membranes():
    assert membrane.membranes(chart(0)) == [] and membrane.membranes(chart(1)) == []
    # a drawn table of a few lines beside lanes does not make a blot a chart
    lanes = on_page(with_bands(background(1), ONE))
    lanes[60:280:50] = np.minimum(lanes[60:280:50], 170)
    assert membrane.membranes(lanes)
    # nor do the faint seams between the blocks of a compressed image
    seams = on_page(with_bands(background(1, spread=0.4), ONE))
    seams[40:280:8, 70:370] -= 2
    seams[40:280, 70:370:8] -= 2
    assert membrane.membranes(seams)


def test_flat_gaps_of_compression_are_not_paint():
    grain = with_bands(background(3, spread=3.0), ONE)
    gaps, paint = grain.copy(), grain.copy()
    gaps[100:220, 40:260] = np.where(np.arange(120)[:, None] % 8 < 7, 205, gaps[100:220, 40:260])
    paint[100:220, 40:260] = 205
    solid = [membrane.flat_patches(membrane.membranes(on_page(g))[0]).solid for g in (gaps, paint)]
    assert solid[0] < SOLID <= solid[1]


def test_copies_of_one_picture_on_a_page(tmp_path):
    large = on_page(with_bands(background(1), ONE))
    small = cv2.resize(large, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
    other = on_page(with_bands(background(1), TWO))

    def kept(*entries):
        folder = tmp_path / str(len(list(tmp_path.iterdir())))
        images = []
        for n, (url, caption, img) in enumerate(entries):
            write(folder / f"{n}.png", img)
            images.append({"file": f"{n}.png", "url": f"https://vendor.example/{url}", "caption": caption})
        (folder / "page.json").write_text(json.dumps({MARKER: 1, "url": "https://vendor.example/a", "images": images}), encoding="utf-8")
        return [f.source for f in load_document(folder / "page.json").figures]

    same_name = [("s/CAT10001_WB.png", "", small), ("l/CAT10001_WB.png", "", large)]
    assert kept(*same_name) == ["1.png"]  # the larger one
    caption = "Western blot of HeLa lysate. CAT20002"
    assert kept(("CAT20002_WB_1.png", caption, large), ("HRP_CAT20002_2.png", caption, small)) == ["0.png"]
    # different pictures, captions or products: both are kept and compared
    assert len(kept(("CAT20002_WB_1.png", caption, large), ("CAT20002_WB_2.png", caption, other))) == 2
    assert len(kept(("CAT20002_WB_1.png", caption, large), ("CAT20002_WB_2.png", "Jurkat lysate. CAT20002", large))) == 2
    assert len(kept(("img-A1001-1.png", "Protein A antibody at 0.1ug/ml, 40/45kDa", large),
                    ("img-A2002-1.png", "Protein A antibody at 0.1ug/ml, 40/45kDa", small))) == 2
    assert len(kept(("P10001-AB.png", "Datasheet preview", large), ("P10002-AB.png", "Datasheet preview", large))) == 2


def test_stretched_copy_is_matched_every_time():
    rng = np.random.default_rng(5)
    field = cv2.GaussianBlur(rng.normal(0, 1, (300, 400)).astype(np.float32), (0, 0), 3)
    field = np.clip(128 + 45 * field / field.std(), 0, 255)
    copy = np.rot90(cv2.resize(field[20:290, 30:390], (330, 225), interpolation=cv2.INTER_AREA)).copy()
    others = [np.clip(128 + 45 * cv2.GaussianBlur(rng.normal(0, 1, (260, 330)).astype(np.float32), (0, 0), 3) * 10, 0, 255) for _ in range(2)]
    panels = [field, others[0], copy, others[1]]
    runs = []
    for seed in range(4):
        cv2.setRNGSeed(seed + 1)  # whatever ran before must not matter
        (ov,) = [o for o in keypoints.find_overlaps(panels) if (o.i, o.j) == (0, 2)][:1]
        assert ov.stretched is not None
        runs.append((ov.inliers, round(keypoints.overlap_correlation(field, copy, ov), 6),
                     round(keypoints.overlap_correlation(field, copy, dataclasses.replace(ov, matrix=ov.stretched)), 6)))
    assert len(set(runs)) == 1
    assert runs[0][2] > 0.95 and runs[0][2] > runs[0][1]


# --- which sites may be crawled ---------------------------------------------------------------

def test_vendor_registry():
    known = web.sites()
    for key, site in known.items():
        assert site["hosts"] and site["access"] in ("open", "unread", "forbidden", "blocked"), key
    with pytest.raises(web.NotAllowed):
        web.check_access(known["lsbio"])
    web.check_access(known["lsbio"], have_permission=True)
    with pytest.raises(web.NotAllowed):
        web.check_access(known["abnova"], have_permission=True)
    site, start = web.resolve("https://www.lsbio.com/some/page")
    assert site["name"] == known["lsbio"]["name"] and start
    site, start = web.resolve("small-vendor.example")
    assert site["access"] == "unknown" and not start
    with pytest.raises(ValueError):
        web.resolve("not a site")


def test_smaller_versions_are_dropped(tmp_path):
    pytest.importorskip("scrapy")
    from integrity.harvest.web_spider import largest_versions

    files = []
    for folder, name, size in (("small", "CAT10001_WB_0001.webp", 10), ("normal", "CAT10001_WB_0001.webp", 90),
                               ("a", "wb.png", 5), ("b", "wb.png", 50)):
        p = tmp_path / folder / name
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"x" * size)
        files.append(({"url": f"https://vendor.example/{folder}/{name}"}, p))
    assert [f["url"].split("/")[3] for f, _ in largest_versions(files)] == ["normal", "a", "b"]


def test_company_papers(monkeypatch):
    answers = {
        "/institutions?": {"results": [{"id": "https://openalex.org/I1", "display_name": "Vendor", "country_code": "US", "works_count": 7}]},
        "/works?": {"results": [{"id": "https://openalex.org/W5", "title": "A paper", "doi": "https://doi.org/10.1/x",
                                 "best_oa_location": {"pdf_url": "https://example.org/a.pdf"}}], "meta": {}},
    }
    asked = []

    class Fake:
        def text(self, url):
            asked.append(url)
            return json.dumps(next(v for k, v in answers.items() if k in url))

    monkeypatch.setattr("integrity.harvest.journal.validate_url", lambda url: url)
    (found,) = company.find(Fake(), "vendor")
    (work,) = company.search(Fake(), found, limit=5)
    assert work.key == "company:I1:W5" and work.files == {"pdf": "https://example.org/a.pdf"}
    assert "lineage%3AI1" in asked[-1] and "type%3Acompany" in asked[0]
    company.find(Fake(), "I1")
    assert asked[-1].endswith("filter=openalex:I1")


# --- the crawl, against a local server --------------------------------------------------------

@pytest.fixture
def vendor_site():
    ok, jpeg = cv2.imencode(".jpg", on_page(with_bands(background(1), ONE)), [cv2.IMWRITE_JPEG_QUALITY, 83])
    files = {"/img/wb1.jpg": jpeg.tobytes(), "/img/wb2.png": cv2.imencode(".png", on_page(with_bands(background(1), TWO)))[1].tobytes(),
             "/img/private.png": b"never asked for", "/img/logo.png": b"not a figure"}
    asked: list[str] = []
    state = {"status": 200}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            root = f"http://127.0.0.1:{self.server.server_address[1]}"
            pages = {
                "/robots.txt": state.get("robots") or f"User-agent: *\nDisallow: /private\nDisallow: /img/private\nSitemap: {root}/sitemap.xml\n",
                "/sitemap.xml": "<?xml version='1.0'?><urlset xmlns='http://www.sitemaps.org/schemas/sitemap/0.9'>"
                                + "".join(f"<url><loc>{root}{p}</loc></url>" for p in ("/product/a", "/private/b", "/product/c", "/about")) + "</urlset>",
                "/product/a": "<h1>Anti-A</h1><img src='/img/logo.png' alt='logo'><a href='/img/wb1.jpg'><img src='/img/thumb.jpg' alt='Western blot of HeLa lysate'></a>"
                              "<img src='/img/private.png' alt='Western blot'><a href='/files/poster-2026.pdf'>Poster</a><a href='/files/terms.pdf'>Terms</a>",
                "/product/c": "<h1>Anti-C</h1><figure><img src='/img/wb2.png'><figcaption>Immunoblot</figcaption></figure>",
                "/about": "<h1>About us</h1>",
                "/list": "<a href='/cart/add?x=1'>Cart</a><a href='/about'>About</a><a href='/product/a'>A</a><a href='/list?page=2'>2</a>",
                "/list?page=2": "<a href='/list?page=2'>2</a><a href='/product/c'>C</a><img src='/img/wb1.jpg'>",
            }
            if self.path in pages:
                body, kind = pages[self.path].encode(), "text/plain" if self.path == "/robots.txt" else \
                    "application/xml" if self.path.endswith(".xml") else "text/html"
                status = state.get("robots_status", 200) if self.path == "/robots.txt" else \
                    200 if self.path == "/sitemap.xml" else state["status"]
            else:
                body, kind = files.get(self.path, b""), "image/jpeg"
                status = 200 if body else 404
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", asked, files, state
    server.shutdown()
    server.server_close()


@pytest.mark.skipif(sys.version_info < (3, 11), reason="Scrapy needs Python 3.11")
def test_crawl(tmp_path, vendor_site):
    pytest.importorskip("scrapy")
    root, asked, files, _ = vendor_site
    found = web.crawl(root, tmp_path, delay=0.01)
    pages = [w for w in found.works if "page" in w.files]
    assert found.refused is None and {w.title for w in pages} == {"Anti-A", "Anti-C"}
    assert asked[0] == "/robots.txt"
    assert not [p for p in asked if "private" in p or "logo" in p or "thumb" in p]  # robots.txt and no page furniture
    (poster,) = [w for w in found.works if "pdf" in w.files]
    assert poster.files["pdf"].endswith("/files/poster-2026.pdf") and poster.source == "web-doc"

    saved = {}
    for w in pages:
        folder = tmp_path / "web" / w.ident
        for image in json.loads((folder / "page.json").read_text(encoding="utf-8"))["images"]:
            saved[image["url"].removeprefix(root)] = (folder / image["file"]).read_bytes()
            assert hashlib.sha256((folder / image["file"]).read_bytes()).hexdigest() == image["sha256"]
            assert image["assay"] == "blot"
    assert saved == {k: files[k] for k in ("/img/wb1.jpg", "/img/wb2.png")}  # byte for byte

    with Store(str(tmp_path / "r.sqlite")) as store:
        assert store.add_jobs([w.to_dict() for w in pages], "web") == 2
        assert run_jobs(store, None, load_rules(), tmp_path, {"pdf"}, workers=1, tools=BLOTS) == {"done": 2, "failed": 0}
        for row in store.papers():
            (f,) = store.paper(row["id"])["report"]["findings"]
            assert f["category"] == "blot_background_reuse"


@pytest.mark.skipif(sys.version_info < (3, 11), reason="Scrapy needs Python 3.11")
def test_crawl_from_listing_pages(tmp_path, vendor_site, monkeypatch):
    pytest.importorskip("scrapy")
    root, asked, _, state = vendor_site
    state["robots"] = "User-agent: *\nDisallow: /img/private\n"  # names no sitemap
    site = {**web.resolve(root)[0], "root": f"{root}/list", "lists": r"/list\?page=", "pages": "/product/"}
    monkeypatch.setattr(web, "resolve", lambda name: (site, []))
    found = web.crawl(root, tmp_path, delay=0.01, limit=2)
    assert {w.title for w in found.works if "page" in w.files} == {"Anti-A", "Anti-C"}  # listing pages are not counted
    assert not [p for p in asked if "cart" in p or "about" in p]


@pytest.mark.skipif(sys.version_info < (3, 11), reason="Scrapy needs Python 3.11")
def test_delay_and_refusal_in_robots(vendor_site):
    pytest.importorskip("scrapy")
    from integrity.harvest import web_spider

    root, _, _, state = vendor_site
    cfg = {"site": web.resolve(root)[0], "user_agent": web.USER_AGENT}
    state["robots"] = "User-agent: *\nCrawl-delay: 7\n"
    assert web_spider.read_robots(cfg).crawl_delay(web.USER_AGENT) == 7
    state["robots_status"] = 403
    with pytest.raises(PermissionError):
        web_spider.read_robots(cfg)
    state["robots_status"] = 404
    assert web_spider.read_robots(cfg).can_fetch(root + "/product/a", web.USER_AGENT)


@pytest.mark.skipif(sys.version_info < (3, 11), reason="Scrapy needs Python 3.11")
def test_crawl_stops_when_refused(tmp_path, vendor_site):
    pytest.importorskip("scrapy")
    root, asked, _, state = vendor_site
    state["status"] = 403
    found = web.crawl(root, tmp_path, delay=0.01)
    assert found.works == [] and "403" in (found.refused or "")
    assert asked.count("/product/a") == 1  # not tried again
