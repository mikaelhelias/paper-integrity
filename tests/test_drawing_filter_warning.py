"""The duplicate-image check says when its filter for charts, plots and schematics is off."""
from __future__ import annotations

import pytest

from integrity import tools
from integrity.cli import main
from integrity.images import embeddings


def _model(monkeypatch, *, present: bool) -> None:
    monkeypatch.setattr(embeddings, "available", lambda folder=None: present)
    monkeypatch.setattr(embeddings, "status", lambda folder=None: {
        "folder": "models/dinov2-small", "model": present, "runtime": True, "size": 0, "source": ""})


def test_warning_names_what_is_missing(monkeypatch):
    _model(monkeypatch, present=False)
    text = tools.drawing_filter_warning(tools.select(["image-duplication"]))
    assert text and "drawing filter is off" in text and "models/dinov2-small" in text
    assert "onnxruntime and" not in text
    assert tools.drawing_filter_warning(tools.select(["cell-lines"])) is None


def test_no_warning_with_the_model(monkeypatch):
    _model(monkeypatch, present=True)
    assert tools.drawing_filter_warning(tools.select(["image-duplication", "cross-paper-images"])) is None
    assert tools.drawing_filter_warning(tools.select()) is None


@pytest.mark.parametrize("present", [False, True])
def test_check_command_warns_and_reports_record_the_filter(tmp_path, monkeypatch, capsys, present):
    import json

    _model(monkeypatch, present=present)
    monkeypatch.setattr("integrity.images.panel_types.is_drawn", lambda panel, cache=None: False)
    import pymupdf

    paper = tmp_path / "paper.pdf"
    pdf = pymupdf.open()
    pdf.new_page().insert_text((72, 72), "A study of soil moisture in maize fields.", fontsize=12)
    pdf.save(paper)
    pdf.close()
    assert main(["check", str(paper), "--tools", "image-duplication,cell-lines", "--format", "json"]) == 0
    out = capsys.readouterr()
    assert ("drawing filter is off" in out.err) is not present
    report = json.loads(out.out)
    report = report[0] if isinstance(report, list) else report
    status = report["tools"]
    assert "drawing_filter" not in status["cell-lines"]
    assert status["image-duplication"]["status"] == "ok"
    assert status["image-duplication"]["drawing_filter"] == ("on" if present else "off")
