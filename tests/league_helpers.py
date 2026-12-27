"""A small synthetic league for the M2.3 tests (D-020). Every match and score is invented.

Real season labels are used so that the season roles (D-032) and the final-test lock are
exercised on the actual constants: 2010-11 (burn-in), 2011-12 and 2012-13 (validation), 2021-22
(selection holdout) and 2023-24 (final test, metadata only in development data).
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

TEAMS = ("t1", "t2", "t3", "t4", "t5", "t6")
DEV_SEASONS = ("2010-11", "2011-12", "2012-13", "2021-22")
FINAL_SEASONS = ("2023-24",)
VALIDATION = ("2011-12", "2012-13")
MATCH_COLUMNS = ["match_id", "season", "match_date", "status", "home_team_id", "away_team_id"]


def _rounds(teams):
    """Double round robin by the circle method: each round, every team plays once."""
    t = list(teams)
    n = len(t)
    first = []
    for _ in range(n - 1):
        first.append([(t[i], t[n - 1 - i]) for i in range(n // 2)])
        t = [t[0], t[-1], *t[1:-1]]
    return first + [[(a, h) for h, a in rnd] for rnd in first]


def season_rows(season: str, teams=TEAMS, seed: int = 0, late_rounds: int = 1) -> list[tuple]:
    """One season: a round a week from 14 August; in odd rounds one match is a day later.

    With `late_rounds=0` that happens in even rounds, so also in the season's first round.
    """
    rng = np.random.default_rng(int(season[:4]) * 7 + seed)
    start = date(int(season[:4]), 8, 14)
    rows = []
    for r, rnd in enumerate(_rounds(teams)):
        for i, (home, away) in enumerate(rnd):
            day = start + timedelta(days=7 * r + (r % 2 == late_rounds and i == len(rnd) - 1))
            hg, ag = int(rng.poisson(1.5)), int(rng.poisson(1.1))
            rows.append((f"{season}-r{r + 1:02d}-{i}", season, day, home, away, hg, ag))
    return rows


# Two teams change every season; the other four always play. Over the cycle teams are promoted
# (first appearance), relegated, and return after one or more seasons away.
ROTATION = (("t5", "t6"), ("t5", "t7"), ("t6", "t8"), ("t7", "t8"), ("t5", "t8"))


def roster(season: str) -> tuple[str, ...]:
    """The changing league's teams. t3 and t4 meet in the first round's late match."""
    return (*TEAMS[:4], *ROTATION[(int(season[:4]) - 2010) % len(ROTATION)])


def changing_league(dev_seasons=DEV_SEASONS, final_seasons=FINAL_SEASONS, seed: int = 0):
    """Like `league`, but with promotion, relegation and returning teams, and a first round
    spread over two days, so that some teams are first seen after the season has started."""
    return league(dev_seasons, final_seasons, seed, changing=True)


def league(
    dev_seasons=DEV_SEASONS, final_seasons=FINAL_SEASONS, seed: int = 0, *, changing: bool = False
):
    """(matches, development results): all-season metadata, results for development seasons."""
    rows = [
        r
        for s in (*dev_seasons, *final_seasons)
        for r in (
            season_rows(s, roster(s), seed, late_rounds=0)
            if changing
            else season_rows(s, seed=seed)
        )
    ]
    matches = pd.DataFrame(
        [
            {
                "match_id": m,
                "season": s,
                "match_date": d,
                "status": "finished",
                "home_team_id": h,
                "away_team_id": a,
            }
            for m, s, d, h, a, _hg, _ag in rows
        ],
        columns=MATCH_COLUMNS,
    )
    results = pd.DataFrame(
        [
            {"match_id": m, "home_goals": hg, "away_goals": ag}
            for m, s, _d, _h, _a, hg, ag in rows
            if s not in final_seasons
        ],
        columns=["match_id", "home_goals", "away_goals"],
    )
    final_results = pd.DataFrame(
        [
            {"match_id": m, "home_goals": hg, "away_goals": ag}
            for m, s, _d, _h, _a, hg, ag in rows
            if s in final_seasons
        ],
        columns=["match_id", "home_goals", "away_goals"],
    )
    return matches, results, final_results


# Every development season (burn-in, validation and holdout) plus one final-test season, so the
# restricted M2.3 loader (which needs all 11 burn-in and validation seasons) can be exercised.
ALL_DEV_SEASONS = tuple(f"{y}-{(y + 1) % 100:02d}" for y in range(2010, 2023))
PROTECTED_SEASONS = ("2021-22", "2022-23", "2023-24")


def write_processed_league(
    directory: Path, seed: int = 0, dev_seasons=ALL_DEV_SEASONS, final_seasons=FINAL_SEASONS
) -> Path:
    """Synthetic processed tables as `pla validate` publishes them: match.parquet, the combined
    match_result.parquet (all seasons, final-test results included) and the per-season files."""
    from pla.store.partitions import publish_results_by_season

    matches, results, final_results = league(dev_seasons, final_seasons, seed=seed)
    directory.mkdir(parents=True, exist_ok=True)
    published = matches.assign(round="Matchday", competition="EPL")
    published.to_parquet(directory / "match.parquet", index=False)
    combined = pd.concat([results, final_results], ignore_index=True).assign(
        ht_home_goals=0, ht_away_goals=0
    )
    combined.to_parquet(directory / "match_result.parquet", index=False)
    publish_results_by_season(combined, published, directory)
    return directory
