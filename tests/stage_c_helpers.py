"""A very small invented league and helpers for the M3 Stage C tests. Every score is invented.

Four teams, one of which changes every season (promotion, relegation, and returns after a season
or more away), six match weeks a season. Small enough for the 72 grid runs of three families.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
from league_helpers import ALL_DEV_SEASONS, FINAL_SEASONS, MATCH_COLUMNS, season_rows

from pla.evaluation import VALIDATION_SEASONS, build_scope, canonical_json, run_walk_forward
from pla.experiments import GitState
from pla.experiments.records import content_sha256
from pla.store.partitions import BY_SEASON_DIR, publish_results_by_season

COMMIT = "0123456789abcdef0123456789abcdef01234567"
CREATED = "2026-12-27T00:00:00+00:00"
CLEAN = GitState(commit=COMMIT, dirty=False, changed_paths=())
FACTS = {"git_commit": COMMIT, "git_dirty": False, "created_at_utc": CREATED}
PROBABILITIES = ["p_home", "p_draw", "p_away"]
FORECASTS = "artifacts/forecasts.parquet"


def small_league(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All-season (matches, results), protected seasons included."""
    rows = [
        row
        for i, season in enumerate((*ALL_DEV_SEASONS, *FINAL_SEASONS))
        for row in season_rows(
            season, ("t1", "t2", "t3", ("t4", "t5", "t4", "t6")[i % 4]), seed, late_rounds=9
        )
    ]
    matches = pd.DataFrame(
        [(m, s, d, "finished", h, a) for m, s, d, h, a, _, _ in rows], columns=MATCH_COLUMNS
    )
    results = pd.DataFrame(
        [(m, x, y) for m, _, _, _, _, x, y in rows],
        columns=["match_id", "home_goals", "away_goals"],
    )
    return matches, results


def write_small_processed(directory: Path, *, protected: str = "valid") -> Path:
    """The processed tables as `pla validate` publishes them. With `protected="unreadable"` the
    combined file and every holdout and final-test file hold no Parquet data."""
    matches, results = small_league()
    directory.mkdir(parents=True)
    published = matches.assign(round="Matchday", competition="EPL")
    published.to_parquet(directory / "match.parquet", index=False)
    combined = results.assign(ht_home_goals=0, ht_away_goals=0)
    combined.to_parquet(directory / "match_result.parquet", index=False)
    publish_results_by_season(combined, published, directory)
    if protected == "unreadable":
        for path in protected_files(directory):
            path.write_bytes(b"protected: must never be opened")
    return directory


def protected_files(directory: Path) -> list[Path]:
    seasons = directory / BY_SEASON_DIR
    allowed = {"2010-11", *VALIDATION_SEASONS}
    return [
        directory / "match_result.parquet",
        *(p for p in sorted(seasons.glob("*.parquet")) if p.stem not in allowed),
    ]


def run_model(data, model, run_id, *, seasons=None, **facts):
    scope = build_scope(data, list(seasons or VALIDATION_SEASONS))
    return run_walk_forward(model, data, scope, run_id=run_id, **(FACTS | facts))


def stored_forecasts(store: Path, run_id: str) -> pd.DataFrame:
    return pd.read_parquet(store / run_id / FORECASTS).set_index("match_id")[PROBABILITIES]


def file_hashes(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def save_json(path: Path, record: dict, *, rehash: bool = True) -> None:
    """Write a (possibly altered) record in canonical form, with a matching content hash."""
    if rehash and "content_sha256" in record:
        record["content_sha256"] = content_sha256(record)
    path.write_bytes((canonical_json(record) + "\n").encode("utf-8"))


def load_json(path: Path) -> dict:
    return json.loads(path.read_bytes())
