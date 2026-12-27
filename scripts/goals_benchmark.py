"""Runtime and solver diagnostics of the goals models in the walk-forward driver. Invented data.

    uv run python scripts/goals_benchmark.py

Uses the same full-size league as `elo_benchmark.py`: 20 teams, 11 seasons, 3,800 forecasts. The
models run one after another, so close other programs for a fair timing. It writes nothing.
"""

from __future__ import annotations

import time
from collections import Counter

from elo_benchmark import invented_league

from pla.evaluation import (
    VALIDATION_SEASONS,
    build_scope,
    history_before,
    make_targets,
    run_walk_forward,
)
from pla.models import BaseRateForecaster, PoissonForecaster, TwoStageDixonColesForecaster
from pla.models.goals import DEFAULT, approved_grid, fit_goals

SAMPLE_EVERY = 20


def main() -> None:
    data = invented_league()
    scope = build_scope(data, list(VALIDATION_SEASONS))
    seconds = {}
    for model in (BaseRateForecaster(), PoissonForecaster(), TwoStageDixonColesForecaster()):
        start = time.perf_counter()
        run = run_walk_forward(model, data, scope, run_id=f"benchmark-{model.model_id}")
        seconds[model.model_id] = time.perf_counter() - start
        print(
            f"{model.model_id}: {seconds[model.model_id]:.1f} s "
            f"({len(run.forecasts)} forecasts, {run.n_dates} dates)",
            flush=True,
        )
    both = seconds["poisson"] + seconds["dixon-coles-2s"]
    n = len(approved_grid())
    print(f"estimated {2 * n} fixed runs, one after another: {n * both / 60:.0f} minutes")

    matches = data.matches()
    fits = []
    for day in run.dates[::SAMPLE_EVERY]:
        ids = list(matches.loc[matches["match_date"] == day, "match_id"])
        history, targets = history_before(data, day), make_targets(data, ids, day)
        fits.append(fit_goals(history, targets, DEFAULT, estimate_rho=True))
    solver = [f.solver for f in fits]
    print(f"diagnostics of every {SAMPLE_EVERY}th date ({len(fits)} fits):")
    print(f"  Newton iterations: {dict(sorted(Counter(s.iterations for s in solver).items()))}")
    print(f"  halvings: {sum(s.halvings for s in solver)}")
    print(f"  largest last step: {max(s.last_step for s in solver):.1e}")
    print(f"  largest relative gradient: {max(s.relative_gradient for s in solver):.1e}")
    print(f"  rho status: {dict(Counter(f.rho.status for f in fits))}")
    print(f"  rho: {min(f.rho.rho for f in fits):.3f} to {max(f.rho.rho for f in fits):.3f}")


if __name__ == "__main__":
    main()
