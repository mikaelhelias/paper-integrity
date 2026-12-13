# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from integrity.check import check_file
from integrity.ruleset import load_rules

TITLE = "Effects of soil moisture on maize yield in field trials"
INTRO = (
    "Maize yield depends on water availability during flowering. We measured soil moisture at "
    "three depths across forty plots and related it to grain yield at harvest."
)
METHODS = (
    "Plots were arranged in a randomised block design with four replicates. Moisture was logged "
    "every hour with capacitance probes calibrated against gravimetric samples."
)
REFERENCES = "Familya J, Familyb K. Irrigation scheduling in maize. Agric Water Manag. 2019;212:1-10."


def pytest_configure(config):
    # --basetemp (set in pyproject.toml) needs its parent folder to exist.
    Path(config.rootpath, "build").mkdir(exist_ok=True)


@pytest.fixture(scope="session")
def rules():
    return load_rules()


class PaperBuilder:
    """Builds a one-page test paper; extra content is added with callbacks on the page."""

    def __init__(self, path: Path):
        self.path = path
        self.pdf = pymupdf.open()
        self.page = self.pdf.new_page()
        self.y = 60.0

    def heading(self, text: str, size: float = 16) -> "PaperBuilder":
        self.page.insert_text((72, self.y + size), text, fontsize=size)
        self.y += size + 20
        return self

    def para(self, text: str, size: float = 10, color=(0, 0, 0)) -> "PaperBuilder":
        rect = pymupdf.Rect(72, self.y, 520, self.y + 200)
        left = self.page.insert_textbox(rect, text, fontsize=size, color=color)
        used = 200 - left if left >= 0 else 200
        self.y += used + 14
        return self

    def standard(self, title: str = TITLE) -> "PaperBuilder":
        return self.heading(title).para(INTRO).para(METHODS)

    def references(self, text: str = REFERENCES) -> "PaperBuilder":
        return self.heading("References", size=12).para(text)

    def save(self) -> Path:
        self.pdf.save(self.path)
        self.pdf.close()
        return self.path


@pytest.fixture
def paper(tmp_path):
    counter = {"n": 0}

    def make() -> PaperBuilder:
        counter["n"] += 1
        return PaperBuilder(tmp_path / f"paper{counter['n']}.pdf")

    return make


@pytest.fixture
def check(rules):
    def run(path):
        return check_file(path, rules)

    return run


def by_category(report, category):
    return [f for f in report["findings"] if f["category"] == category]
