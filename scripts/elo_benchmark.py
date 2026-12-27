"""Runtime of the stateless Elo replay in the walk-forward driver. Invented data only.

    uv run python scripts/elo_benchmark.py

Builds a league the size of the validation period (20 teams, 11 seasons of 380 matches, three
promotions a year), runs the base-rate baseline and one Elo configuration through the real
driver, and estimates the time for the 24-configuration grid. It writes nothing.
"""

from __future__ import annotations

import time
from datetime import date, timedelta

import numpy as np
import pandas as pd

from pla.evaluation import (
    VALIDATION_SEASONS,
    build_scope,
    development_data_from_frames,
    run_walk_forward,
)
from pla.evaluation.data import MATCH_COLUMNS
from pla.models import BaseRateForecaster, EloForecaster
from pla.models.elo import approved_grid


def rounds(teams: list[str]) -> list[list[tuple[str, str]]]:
    """A double round robin by the circle method."""
    t, first = list(teams), []
    for _ in range(len(t) - 1):
        first.append([(t[i], t[-1 - i]) for i in range(len(t) // 2)])
        t = [t[0], t[-1], *t[1:-1]]
    return first + [[(a, h) for h, a in pairs] for pairs in first]


def invented_league(seed: int = 1):
    rng = np.random.default_rng(seed)
    current, waiting = [f"t{i:02d}" for i in range(20)], [f"t{i:02d}" for i in range(20, 40)]
    rows = []
    for year in range(2010, 2021):
        season = f"{year}-{(year + 1) % 100:02d}"
        for r, pairs in enumerate(rounds(current)):
            for i, (home, away) in enumerate(pairs):
                day = date(year, 8, 14) + timedelta(days=7 * r + i % 3)
                goals = int(rng.poisson(1.5)), int(rng.poisson(1.1))
                rows.append((f"{season}-{r:02d}-{i}", season, day, "finished", home, away, *goals))
        leaving = sorted(rng.choice(current, 3, replace=False))
        current = [t for t in current if t not in leaving] + waiting[:3]
        waiting = waiting[3:] + leaving
    frame = pd.DataFrame(rows, columns=[*MATCH_COLUMNS, "home_goals", "away_goals"])
    return development_data_from_frames(
        frame[list(MATCH_COLUMNS)], frame[["match_id", "home_goals", "away_goals"]]
    )


def main() -> None:
    data = invented_league()
    scope = build_scope(data, list(VALIDATION_SEASONS))
    seconds = {}
    for model in (BaseRateForecaster(), EloForecaster()):
        start = time.perf_counter()
        run = run_walk_forward(model, data, scope, run_id=f"benchmark-{model.model_id}")
        seconds[model.model_id] = time.perf_counter() - start
        print(
            f"{model.model_id}: {seconds[model.model_id]:.1f} s "
            f"({len(run.forecasts)} forecasts, {run.n_dates} dates)",
            flush=True,
        )
    n = len(approved_grid())
    print(f"replay alone: {seconds['elo'] - seconds['base-rate']:.1f} s per run")
    print(f"estimated grid of {n} runs, one after another: {n * seconds['elo'] / 60:.0f} minutes")


if __name__ == "__main__":
    main()
