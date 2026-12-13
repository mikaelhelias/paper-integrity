# SPDX-License-Identifier: AGPL-3.0-or-later
"""A work found by a harvester: what to download and where it came from."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Work:
    key: str  # unique across sources: "arxiv:2401.00001v1", "pmc:PMC12345678.1"
    source: str  # arxiv | pmc
    ident: str
    title: str = ""
    doi: str | None = None
    published: str | None = None
    licence: str | None = None
    landing: str | None = None  # the paper's page at the source
    files: dict[str, str] = field(default_factory=dict)  # role (pdf, source, xml) -> URL
    group: str | None = None  # works that are versions of one page share it and are not compared

    def to_dict(self) -> dict:
        return asdict(self)


# File name for each downloaded role.
FILE_NAMES = {"pdf": "paper.pdf", "source": "source.tar.gz", "xml": "article.xml", "page": "page.json"}
