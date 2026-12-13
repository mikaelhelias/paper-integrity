# SPDX-License-Identifier: AGPL-3.0-or-later
"""Exercise local setup without redistributing the original corpus."""
import gzip
import hashlib

import pytest

from integrity import vocabulary
from integrity.ruleset import load_rules


def test_install_preserves_notice_and_checks_inputs(tmp_path, monkeypatch):
    monkeypatch.setenv("INTEGRITY_MODELS", str(tmp_path / "models"))
    results = tmp_path / "results"
    results.mkdir()
    (tmp_path / "LICENSE").write_text("Example notice\n", encoding="utf-8")
    words = results / "excess_words.csv"
    words.write_text("word,type\nsignal,style\nother,content\nrare,style\nflat,style\n", encoding="utf-8")
    with gzip.open(results / "yearly-counts.csv.gz", "wt", encoding="utf-8") as f:
        f.write("word,2021,2024\n,10000,10000\nsignal,20,155\nother,40,270\nrare,2,50\nflat,100,100\n")
    for name in vocabulary.SOURCES:
        monkeypatch.setitem(vocabulary.SOURCES, name, hashlib.sha256((tmp_path / name).read_bytes()).hexdigest())
    path = vocabulary.install(tmp_path)
    assert path.read_text(encoding="utf-8").startswith("# Example notice\n")
    assert load_rules().ai_vocabulary == {"signal": (0.002, 0.102)}
    words.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        vocabulary.install(tmp_path)
    assert load_rules().ai_vocabulary == {"signal": (0.002, 0.102)}
