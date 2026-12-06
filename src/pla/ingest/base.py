"""Adapter interface: the only code allowed to know a provider's data format."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol

import pandas as pd

# A fetcher takes a URL and returns the raw bytes. Tests inject a fake one,
# so the test suite never touches the network.
Fetcher = Callable[[str], bytes]


class IngestError(ValueError):
    """Raised for data that is impossible rather than merely incomplete (e.g. negative goals)."""


@dataclass(frozen=True)
class RawFile:
    provider: str
    season: str
    url: str
    content: bytes
    fetched_at_utc: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.content).hexdigest()


@dataclass
class ParsedSeason:
    """Rows in the internal schema. Team ids may be null here if a name is unknown;
    validation reports those instead of guessing."""

    matches: pd.DataFrame
    results: pd.DataFrame
    notes: list[str] = field(default_factory=list)


class Adapter(Protocol):
    name: str
    licence_tier: str

    def url_for(self, season: str) -> str: ...

    def parse(self, raw: RawFile, aliases: pd.DataFrame) -> ParsedSeason: ...


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def http_fetcher(timeout: float = 30.0) -> Fetcher:
    import requests

    def fetch(url: str) -> bytes:
        resp = requests.get(
            url, timeout=timeout, headers={"User-Agent": "premier-league-analytics research client"}
        )
        resp.raise_for_status()
        return resp.content

    return fetch
