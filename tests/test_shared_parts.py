# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pictures of different web pages that show parts of one photograph."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from integrity.check import check_file  # noqa: E402
from integrity.parse.webpage import MARKER  # noqa: E402
from integrity.store import Store  # noqa: E402


def tissue(seed: int, shape=(620, 760), cells=1500):
    """A field of stained cells: no two fields share an arrangement."""
    rng = np.random.default_rng(seed)
    img = np.full(shape, 225, np.uint8)
    for _ in range(cells):
        x, y = int(rng.integers(0, shape[1])), int(rng.integers(0, shape[0]))
        axes = (int(rng.integers(5, 12)), int(rng.integers(4, 9)))
        cv2.ellipse(img, (x, y), axes, float(rng.uniform(0, 180)), 0, 360, int(rng.integers(60, 190)), -1)
        cv2.circle(img, (x + 1, y - 1), 2, int(rng.integers(20, 80)), -1)
    return cv2.GaussianBlur(img, (0, 0), 1.0)


def page(folder: Path, product: str, *pictures) -> Path:
    folder.mkdir(parents=True)
    names = [product, *(f"{product}-{n}" for n in range(2, len(pictures) + 1))]
    for name, img in zip(names, pictures):
        assert cv2.imwrite(str(folder / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    path = folder / "page.json"
    path.write_text(json.dumps({
        MARKER: 1, "url": f"https://vendor.example/{product}", "site": "Vendor", "title": f"Antibody {product}",
        "images": [{"file": f"{name}.jpg", "url": f"https://vendor.example/{name}.jpg",
                    "caption": f"Tissue stained with {name}", "assay": "microscopy"} for name in names]}), encoding="utf-8")
    return path


def found_by_page(tmp_path, pictures: dict[str, object]) -> dict[str, list[dict]]:
    store = Store(tmp_path / "review.sqlite")
    try:
        ids = {name: store.add_report(check_file(page(tmp_path / name, name, img), collection=store, tools=["cross-paper-images"]))
               for name, img in pictures.items()}
        store.refresh_shared_parts()
        assert store.refresh_shared_parts() == 0  # nothing new: nothing to search
        return {name: [f for f in store.paper(i)["report"]["findings"] if f["category"] == "image_reuse_across_papers"]
                for name, i in ids.items()}
    finally:
        store.close()


def test_stretched_turned_crop_is_found(tmp_path):
    photo = tissue(1)
    detail = cv2.resize(np.rot90(photo[200:560, 260:700]), None, fx=1.3, fy=1.0)
    found = found_by_page(tmp_path, {"A100": photo[:420, :560], "B200": detail, "C300": tissue(2)[:420, :560]})
    assert found["C300"] == []
    for name in ("A100", "B200"):
        (f,) = found[name]
        (pair,) = f["details"]["pairs"]
        assert f["strength"] == "moderate" and "differs" not in pair["first"]
        assert pair["first"]["source"] == f"{name}.jpg" and "rotated" in pair["transform"]


def test_mirrored_part_is_found(tmp_path):
    photo = tissue(3)
    found = found_by_page(tmp_path, {"A100": photo[:420, :560], "B200": photo[150:600, 200:740][:, ::-1]})
    (pair,) = found["A100"][0]["details"]["pairs"]
    assert "mirrored" in pair["transform"]


def test_added_cells_are_marked(tmp_path):
    photo = tissue(4)
    cv2.ellipse(photo, (330, 250), (75, 55), 0, 0, 360, 228, -1)  # a gap in the tissue ...
    filled = photo.copy()
    filled[180:320, 240:420] = photo[440:580, 520:700]  # ... covered with cells from another place
    found = found_by_page(tmp_path, {"A100": photo[:420, :560], "B200": filled[60:500, 80:640]})
    (f,) = found["A100"]
    assert f["strength"] == "moderate" and "changed" in f["title"]
    (pair,) = f["details"]["pairs"]
    assert any("differs" in c for c in pair["changes"])
    x0, y0, x1, y1 = pair["first"]["differs"][0]  # thousandths of the picture
    assert x0 < 1000 * 330 / 560 < x1 and y0 < 1000 * 250 / 420 < y1
    assert pair["second"]["differs"]


def test_one_picture_on_two_pages_is_listed_once(tmp_path):
    photo = tissue(5)[:420, :560]
    found = found_by_page(tmp_path, {"A100": photo, "B200": cv2.resize(photo, None, fx=0.7, fy=0.7, interpolation=cv2.INTER_AREA)})
    assert len(found["A100"][0]["details"]["pairs"]) == 1


def test_a_page_checked_again_keeps_its_pairs(tmp_path):
    photo = tissue(6)
    store = Store(tmp_path / "review.sqlite")
    first = page(tmp_path / "A100", "A100", photo[:420, :560])
    second = page(tmp_path / "B200", "B200", photo[150:600, 200:740])
    for path in (first, second, first):
        paper = store.add_report(check_file(path, collection=store, tools=["cross-paper-images"]))
        store.refresh_shared_parts()
    (f,) = [f for f in store.paper(paper)["report"]["findings"] if f["category"] == "image_reuse_across_papers"]
    assert f["details"]["total_pairs"] == 1
    store.close()

def edited(photo):
    cv2.ellipse(photo, (330, 250), (75, 55), 0, 0, 360, 228, -1)
    filled = photo.copy()
    filled[180:320, 240:420] = photo[440:580, 520:700]
    return filled


def duplicates(path: Path) -> list[dict]:
    return [f for f in check_file(path, tools=["image-duplication"])["findings"] if f["category"] == "image_duplication"]


def test_parts_shared_within_one_page(tmp_path):
    photo = tissue(7)
    changed = edited(photo)
    (f,) = duplicates(page(tmp_path / "a", "A100", photo[:420, :560], np.rot90(changed[60:500, 80:640])))
    assert f["strength"] == "moderate" and "changed" in f["title"] and "differs" in f["details"]["pairs"][0]["second"]
    assert f["details"]["total_pairs"] == 1
    (f,) = duplicates(page(tmp_path / "b", "B200", photo[:420, :560], cv2.resize(photo[100:500, 150:600], None, fx=1.25, fy=1)))
    assert "changed" not in f["title"] and f["details"]["total_pairs"] == 1
    assert duplicates(page(tmp_path / "c", "C300", photo[:420, :560], tissue(8)[:420, :560])) == []


def test_labelled_blots_are_left_to_their_own_checks(tmp_path):
    def blot(y):  # one printed size scale, two lanes with different bands
        img = np.full((350, 350), 255, np.uint8)
        for n, mass in enumerate((200, 116, 97, 66, 44, 31, 22, 14, 6)):
            cv2.putText(img, f"{mass} -", (60, 30 + 36 * n), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1, cv2.LINE_AA)
        img[10:340, 130:165] = 205
        cv2.ellipse(img, (147, y), (15, 5), 0, 0, 360, 60, -1)
        return cv2.GaussianBlur(img, (0, 0), 0.7)

    found = found_by_page(tmp_path, {"A100": blot(90), "B200": blot(250)})
    assert found["A100"] == found["B200"] == []

def test_document_checked_again_under_another_group_is_not_compared_with_itself(tmp_path):
    from integrity.store import Store

    path = page(tmp_path / "a", "A100", tissue(7)[:420, :560])
    store = Store(tmp_path / "again.sqlite")
    for group in ("https://vendor.example/a100", None):
        report = check_file(path, tools=["cross-paper-images"], collection=store, group=group)
        number = store.add_report(report)
        store.refresh_shared_parts()
    assert store.paper(number)["report"]["findings"] == []
