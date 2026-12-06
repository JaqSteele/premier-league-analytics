"""Shared synthetic test data. No test uses real provider data or the network."""

from __future__ import annotations

import json
from datetime import date, timedelta
from itertools import permutations
from pathlib import Path

import pytest

TEAMS = ["Alpha FC", "Beta United", "Gamma Town", "Delta City"]


def round_robin(season: str = "2020-21", teams=TEAMS, start=date(2020, 8, 15)) -> dict:
    """A complete double round robin in football.json format (each pair meets home and away)."""
    matches = []
    for i, (home, away) in enumerate(permutations(teams, 2)):
        matches.append(
            {
                "round": f"Matchday {i // 2 + 1}",
                "date": (start + timedelta(days=7 * (i // 2))).isoformat(),
                "time": "15:00",
                "team1": home,
                "team2": away,
                "score": {"ft": [i % 3, (i + 1) % 2], "ht": [0, 0]},
            }
        )
    return {"name": f"Synthetic League {season}", "matches": matches}


@pytest.fixture
def configs(tmp_path: Path) -> Path:
    d = tmp_path / "configs"
    d.mkdir()
    (d / "sources.yaml").write_text(
        "sources:\n  openfootball:\n    enabled: true\n    tier: public_domain\n", encoding="utf-8"
    )
    (d / "competition.yaml").write_text(
        "competition: TEST\nexpected:\n  default: {teams: 4, matches: 12}\n", encoding="utf-8"
    )
    rows = ["provider,provider_team_name,team_id,canonical_name"]
    for name in TEAMS:
        slug = name.split()[0].lower()
        rows.append(f'openfootball,"{name}",{slug},"{name.split()[0]}"')
    (d / "team_aliases.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return d


@pytest.fixture
def fake_fetcher():
    """Returns a fetcher serving the given season documents, and counts calls."""

    def make(docs: dict[str, dict]):
        calls = []

        def fetch(url: str) -> bytes:
            calls.append(url)
            season = url.split("/")[-2]
            return json.dumps(docs[season]).encode()

        fetch.calls = calls
        return fetch

    return make
