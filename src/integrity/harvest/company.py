# SPDX-License-Identifier: AGPL-3.0-or-later
"""Open-access papers by a company's own researchers, found by affiliation through OpenAlex."""
from __future__ import annotations

import json
import os
import re
import urllib.parse
from dataclasses import dataclass
from datetime import date
from typing import Iterator

from .journal import open_access
from .model import Work
from .net import Fetcher

OPENALEX_INSTITUTIONS = "https://api.openalex.org/institutions"
_ID = re.compile(r"^(?:https?://openalex\.org/)?(I\d+)$", re.I)
_ROR = re.compile(r"^(?:https?://ror\.org/)?(0[a-z0-9]{8})$", re.I)


@dataclass
class Institution:
    ident: str  # OpenAlex ID, "I" and digits
    name: str
    country: str
    works: int

    def describe(self) -> str:
        return f"{self.name} ({self.country or 'country unknown'}, {self.ident}, {self.works} works)"


def find(fetcher: Fetcher, company: str) -> list[Institution]:
    """The companies OpenAlex lists under a name, best match first; or the one with an OpenAlex or ROR ID."""
    text = company.strip()
    if not text:
        raise ValueError("no company name given")
    if m := _ID.match(text):
        url = f"{OPENALEX_INSTITUTIONS}?filter=openalex:{m.group(1).upper()}"
    elif m := _ROR.match(text):
        url = f"{OPENALEX_INSTITUTIONS}?filter=ror:{m.group(1).lower()}"
    else:
        url = f"{OPENALEX_INSTITUTIONS}?{urllib.parse.urlencode({'search': text, 'filter': 'type:company', 'per-page': '10'})}"
    if key := os.environ.get("INTEGRITY_OPENALEX_KEY"):
        url += "&" + urllib.parse.urlencode({"api_key": key})
    try:
        results = json.loads(fetcher.text(url)).get("results") or []
    except ValueError as exc:
        raise ValueError(f"OpenAlex gave no readable answer for {company!r}") from exc
    out = []
    for item in results:
        if isinstance(item, dict) and (m := _ID.match(str(item.get("id") or ""))):
            out.append(Institution(m.group(1).upper(), str(item.get("display_name") or ""),
                                   str(item.get("country_code") or ""), int(item.get("works_count") or 0)))
    return out


def search(fetcher: Fetcher, institution: Institution, query: str | None = None, date_from: date | None = None,
           date_to: date | None = None, limit: int = 100) -> Iterator[Work]:
    """Open-access works with an author at the company or one of its subsidiaries."""
    return open_access(fetcher, f"authorships.institutions.lineage:{institution.ident}", f"company:{institution.ident}",
                       f"company_{institution.ident}", query, date_from, date_to, limit)
