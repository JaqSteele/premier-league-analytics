"""Shared synthetic test data. No test uses real provider data or the network."""

from __future__ import annotations

import json
from datetime import date, timedelta
from itertools import permutations
from pathlib import Path

import pytest

TEAMS = ["Alpha FC", "Beta United", "Gamma Town", "Delta City"]


def schedule(teams) -> list[list[tuple[str, str]]]:
    """Rounds of a double round robin (circle method): every team plays once per round,
    and each pair meets once at home and once away."""
    t = list(teams)
    n = len(t)
    first_half = []
    for _ in range(n - 1):
        first_half.append([(t[i], t[n - 1 - i]) for i in range(n // 2)])
        t = [t[0], t[-1], *t[1:-1]]
    second_half = [[(away, home) for home, away in rnd] for rnd in first_half]
    rounds = first_half + second_half
    pairs = [p for rnd in rounds for p in rnd]
    assert sorted(pairs) == sorted(permutations(teams, 2))
    return rounds


def round_robin(season: str = "2020-21", teams=TEAMS, start: date | None = None) -> dict:
    """A complete double round robin in football.json format (each pair meets home and away).

    One round a week from 15 August of the season's first year, so every synthetic season
    passes the structural date checks unless a test changes it on purpose.
    """
    start = start or date(int(season[:4]), 8, 15)
    matches = []
    i = 0
    for r, rnd in enumerate(schedule(teams)):
        for home, away in rnd:
            matches.append(
                {
                    "round": f"Matchday {r + 1}",
                    "date": (start + timedelta(days=7 * r)).isoformat(),
                    "time": "15:00",
                    "team1": home,
                    "team2": away,
                    "score": {"ft": [i % 3, (i + 1) % 2], "ht": [0, 0]},
                }
            )
            i += 1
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


# --- One invented holdout project for all holdout tests (tests/holdout_helpers.py) ---------------


@pytest.fixture(scope="session")
def holdout_world(tmp_path_factory):
    """(folder with an invented project and its remote, plan). Tests work on copies."""
    from holdout_helpers import build_project

    base = tmp_path_factory.mktemp("holdout") / "w"
    return base, build_project(base / "project").plan


@pytest.fixture(scope="session")
def holdout_stages(holdout_world, tmp_path_factory):
    """Published stages of the procedure by name: frozen, opened, forecast, scored."""
    from holdout_helpers import copy_project, set_threads

    folder, plan = holdout_world
    stages = {"closed": folder}

    def advance(name, *steps):
        project = copy_project(folder, plan, tmp_path_factory.mktemp(name) / "w")
        for step in steps:
            getattr(project, step)()
        stages[name] = project.root.parent
        return project.root.parent

    with pytest.MonkeyPatch.context() as patch:
        set_threads(patch)
        folder = advance("frozen", "freeze")
        folder = advance("opened", "open_unpublished", "publish")
        folder = advance("forecast", "forecast", "publish")
        advance("scored", "score", "publish")
    return stages


@pytest.fixture
def holdout_at(holdout_world, holdout_stages, tmp_path, monkeypatch):
    """A test's own copy of the project at one stage: `holdout_at("opened")`."""
    from holdout_helpers import copy_project, set_threads

    set_threads(monkeypatch)
    made = []

    def at(stage):
        made.append(stage)
        return copy_project(holdout_stages[stage], holdout_world[1], tmp_path / f"w{len(made)}")

    return at
