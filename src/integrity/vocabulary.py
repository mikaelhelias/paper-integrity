# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the optional style vocabulary from a local copy of the source data."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import math
import tempfile
from pathlib import Path

from .images.embeddings import default_models_dir

SOURCES = {
    "LICENSE": "d172c5874bfc07772617aceebf5b5e9165e649a179bea81a3d1c43ba46c74ff5",
    "results/excess_words.csv": "f5786f3cc83f9578043aaecf2774c6200cb68b5e774afc3afe40af4eb0cf8285",
    "results/yearly-counts.csv.gz": "e42e37c9ad5abc4e098e0ea02558399b8557d85332bf350942c6cb9bda9d9d93",
}


def vocabulary_path() -> Path:
    return default_models_dir() / "ai_vocabulary.tsv"


def weights(words: Path, counts: Path) -> list[str]:
    """Recover the estimated frequency in edited abstracts from the 2024 mixture."""
    with words.open(encoding="utf-8", newline="") as src:
        style = [row["word"] for row in csv.DictReader(src) if row["type"].startswith("style")]
    wanted = {"", *style}
    with gzip.open(counts, "rt", encoding="utf-8", newline="") as src:
        reader = csv.reader(src)
        header = next(reader)
        before, after = header.index("2021"), header.index("2024")
        data = {row[0]: (int(row[before]), int(row[after])) for row in reader if row and row[0] in wanted}
    total_before, total_after = data[""]
    share = 0.135
    rows = []
    for word in style:
        n, m = data.get(word, (0, 0))
        if n < 20:
            continue
        p = n / total_before
        q = min(0.9, (m / total_after - (1 - share) * p) / share)
        if q > p and round(math.log(q / p), 4) >= 1:
            rows.append((math.log(q / p), f"{word}\t{p:.6g}\t{q:.6g}"))
    return [line for _, line in sorted(rows, key=lambda pair: -pair[0])]


def install(source: Path) -> Path:
    for name, digest in SOURCES.items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected checksum for {name}. Check the source version and line endings.")
    rows = weights(source / "results/excess_words.csv", source / "results/yearly-counts.csv.gz")
    path = vocabulary_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    notice = (source / "LICENSE").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        pending = Path(folder) / path.name
        with pending.open("w", encoding="utf-8", newline="\n") as out:
            for line in notice.splitlines():
                print("#", line, file=out)
            print(*rows, sep="\n", file=out)
        pending.replace(path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="source directory containing LICENSE and results/")
    try:
        print(install(parser.parse_args().source))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
