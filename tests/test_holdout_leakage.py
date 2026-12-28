"""Every leakage check, applied to the holdout route instead of the validation route (D-060).

The checks are those of tests/leakage_checks.py. Here they run on invented leagues with both
holdout seasons as targets, through `forecast_by_date`, the step the holdout procedure uses.
"""

from functools import partial
from types import SimpleNamespace

import leakage_checks as checks
import pytest
import test_model_leakage as controls
from league_helpers import changing_league, league

from pla.evaluation import WalkForwardError
from pla.evaluation.walk_forward import forecast_by_date
from pla.experiments.holdout import HOLDOUT_SEASONS, PLAN
from pla.models import create_model

SEASONS = ("2019-20", "2020-21", *HOLDOUT_SEASONS)
FINALISTS = {f.model_id: partial(create_model, f.model_id, f.parameters) for f in PLAN.finalists}


@pytest.fixture(autouse=True)
def holdout_route(monkeypatch):
    calls = []

    def forecast(model, data, scope, *, run_id, created_at_utc):
        calls.append(scope.seasons)
        table, _ = forecast_by_date(model, data, scope, run_id)
        return SimpleNamespace(forecasts=table)

    monkeypatch.setattr(checks, "VALIDATION", HOLDOUT_SEASONS)
    monkeypatch.setattr(checks, "league", partial(league, SEASONS))
    monkeypatch.setattr(checks, "changing_league", partial(changing_league, SEASONS))
    monkeypatch.setattr(checks, "run_walk_forward", forecast)
    yield
    assert calls and all(set(s) <= set(HOLDOUT_SEASONS) for s in calls)


@pytest.mark.parametrize("model_id", FINALISTS)
@pytest.mark.parametrize("check", checks.ALL_CHECKS, ids=lambda c: c.__name__)
def test_no_finalist_leaks_on_the_holdout_route(check, model_id):
    check(FINALISTS[model_id])


@pytest.mark.parametrize(
    ("check", "model", "message"),
    [
        (checks.check_no_same_day_results, controls.SameDayLeaker, "same day"),
        (checks.check_no_same_day_results, controls.UpdateBeforeForecastElo, "same day"),
        (checks.check_no_same_day_results, controls.SameDayGoals, "same day"),
        (checks.check_no_future_results, controls.FutureLeaker, "results after"),
        (checks.check_no_future_results, controls.FutureResultsElo, "results after"),
        (checks.check_no_future_results, controls.FutureResultsGoals, "results after"),
        (checks.check_no_target_outcome_access, controls.TargetOutcomeGoals, "only the result of"),
        (checks.check_no_locked_results, controls.LockedPresenceLeaker, "presence of final-test"),
        (checks.check_no_locked_results, controls.LockedContentLeaker, "content of final-test"),
        (checks.check_no_future_membership, controls.FutureMembershipElo, "appearing later"),
        (checks.check_no_future_membership, controls.FutureMembershipGoals, "appearing later"),
        (checks.check_no_future_calendar, controls.LaterReferenceDateGoals, "from the calendar"),
        (checks.check_no_future_calendar, controls.CalendarRhoGoals, "from the calendar"),
        (checks.check_stateless_across_dates, controls.StatefulModel, "state between dates"),
        (checks.check_deterministic, controls.RandomModel, "not deterministic"),
        (checks.check_no_file_access, controls.OpenReader, "builtins.open"),
    ],
    ids=lambda value: value.__name__ if hasattr(value, "__name__") else value,
)
def test_deliberate_leaks_are_detected_on_the_holdout_route(check, model, message):
    with pytest.raises(AssertionError, match=message):
        check(model)


def test_a_leaked_home_win_is_detected_on_the_holdout_route(monkeypatch):
    """`TargetLeaker` sees only whether the home side won, so its target must have lost at home.
    In the league with seed 2 it did."""
    monkeypatch.setattr(checks, "league", partial(league, SEASONS, seed=2))
    with pytest.raises(AssertionError, match="only the result of target"):
        checks.check_no_target_outcome_access(controls.TargetLeaker)


class HoldoutReader(controls.SameDayLeaker):
    """Tries to load the holdout data itself while it forecasts."""

    model_id = "holdout-reader"

    def predict(self, history, targets):
        import pla.experiments.holdout as module

        try:
            module.load_holdout_data(None)
        except (AssertionError, TypeError):
            pass
        return super().predict(history, targets)


def test_a_model_that_calls_the_holdout_loader_is_detected():
    with pytest.raises((AssertionError, WalkForwardError), match="load_holdout_data"):
        checks.check_no_file_access(HoldoutReader)
