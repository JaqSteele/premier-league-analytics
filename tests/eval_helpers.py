"""Synthetic match, result and forecast tables for the evaluation tests (D-020).

Every match and score here is invented. Real season labels are used so that the final-test lock
is exercised on the actual constant: 2021-22 and 2022-23 act as development seasons, 2023-24 as
a final-test season.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

MATCH_COLUMNS = ["match_id", "season", "match_date", "status", "home_team_id", "away_team_id"]

# match_id, season, date, home, away, home goals, away goals (None: no result, scheduled)
ROWS = [
    ("d1a", "2021-22", date(2021, 8, 14), "t1", "t2", 2, 1),
    ("d1b", "2021-22", date(2021, 8, 14), "t3", "t4", 0, 0),
    ("d1c", "2021-22", date(2021, 12, 28), "t2", "t3", 1, 3),
    ("d1d", "2021-22", date(2022, 1, 3), "t4", "t1", 1, 1),
    ("d1e", "2021-22", date(2022, 5, 22), "t1", "t3", 4, 0),
    ("d2a", "2022-23", date(2022, 8, 6), "t2", "t1", 0, 2),
    ("d2b", "2022-23", date(2022, 8, 13), "t3", "t2", 2, 2),
    ("d2c", "2022-23", date(2022, 12, 31), "t1", "t4", 3, 1),
    ("d2d", "2022-23", date(2023, 1, 2), "t4", "t3", 0, 1),
    ("f1a", "2023-24", date(2023, 8, 12), "t1", "t2", 5, 0),
    ("f1b", "2023-24", date(2023, 8, 19), "t3", "t1", 0, 5),
]
DEV_IDS = [r[0] for r in ROWS if not r[0].startswith("f")]
FINAL_IDS = [r[0] for r in ROWS if r[0].startswith("f")]


def tables(rows=ROWS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(matches, results) in the processed-table layout used by the evaluation package."""
    matches = pd.DataFrame(
        [
            {
                "match_id": m,
                "season": s,
                "match_date": d,
                "status": "finished" if hg is not None else "scheduled",
                "home_team_id": h,
                "away_team_id": a,
            }
            for m, s, d, h, a, hg, ag in rows
        ],
        columns=MATCH_COLUMNS,
    )
    results = pd.DataFrame(
        [
            {"match_id": m, "home_goals": hg, "away_goals": ag}
            for m, _s, _d, _h, _a, hg, ag in rows
            if hg is not None
        ],
        columns=["match_id", "home_goals", "away_goals"],
    )
    return matches, results


def dev_tables(rows=ROWS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All match metadata, but only development results (what development code may hold)."""
    matches, results = tables(rows)
    return matches, results[~results["match_id"].isin(FINAL_IDS)].reset_index(drop=True)


def write_processed(directory: Path, rows=ROWS) -> Path:
    """Write synthetic processed tables (with extra columns, as the real ones have)."""
    matches, results = tables(rows)
    matches = matches.assign(round="Matchday 1", competition="EPL")
    results = results.assign(ht_home_goals=0, ht_away_goals=0, source="synthetic")
    directory.mkdir(parents=True, exist_ok=True)
    matches.to_parquet(directory / "match.parquet", index=False)
    results.to_parquet(directory / "match_result.parquet", index=False)
    return directory


def forecasts(
    match_ids,
    matches: pd.DataFrame,
    run_id: str = "run-a",
    probs=(0.5, 0.3, 0.2),
    cutoff_days: int = 1,
) -> pd.DataFrame:
    """A valid forecast table: the same probabilities for every match, cutoff the day before."""
    dates = matches.set_index("match_id")["match_date"]
    return pd.DataFrame(
        {
            "run_id": run_id,
            "match_id": list(match_ids),
            "p_home": probs[0],
            "p_draw": probs[1],
            "p_away": probs[2],
            "information_cutoff_date": [dates[m] - timedelta(days=cutoff_days) for m in match_ids],
        }
    )
