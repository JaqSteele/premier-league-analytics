"""Shared leakage checks for every registered model, plus negative controls (D-033).

Each registered model must pass every check. The negative-control models leak on purpose,
through `leakage_checks.WORLD` (a stand-in for data outside a model's arguments) or by reading
files, to show that each check detects the leak it targets, and that the same-day and future
checks tell those two leaks apart. Passing the checks does not prove a model leak-free.
"""

import dataclasses
import itertools
from datetime import timedelta
from pathlib import Path
from unittest import mock

import leakage_checks
import numpy as np
import pandas as pd
import pytest
from league_helpers import changing_league, league
from leakage_checks import (
    ALL_CHECKS,
    SCHEDULE_CONFIG,
    WORLD,
    check_deterministic,
    check_no_file_access,
    check_no_future_calendar,
    check_no_future_membership,
    check_no_future_results,
    check_no_locked_results,
    check_no_same_day_results,
    check_no_target_outcome_access,
    check_stateless_across_dates,
)

import pla.evaluation
import pla.experiments
import pla.experiments.commands
import pla.experiments.data_access
import pla.store.partitions
from pla.evaluation import development_data_from_frames, history_before
from pla.models import MODELS, create_model, elo, goals


@pytest.mark.parametrize(
    ("model_id", "check"),
    list(itertools.product(sorted(MODELS), ALL_CHECKS)),
    ids=lambda value: value if isinstance(value, str) else value.__name__,
)
@pytest.mark.parametrize("teams", ["fixed", "changing"])
def test_registered_models_pass_every_leakage_check(model_id, check, teams, monkeypatch):
    if teams == "changing":  # promotion, relegation and returning teams
        monkeypatch.setattr(leakage_checks, "league", changing_league)
    config = SCHEDULE_CONFIG if model_id == "elo-season-ahead" else None
    check(lambda: create_model(model_id, config))


# --- Negative controls: deliberately leaky models ---


class _Control:
    model_version = "1"

    def config(self):
        return {}

    @staticmethod
    def home_share(results):
        if results.empty:
            return 1 / 3
        return float((results["home_goals"] > results["away_goals"]).mean())

    def forecast(self, targets, home):
        home = min(max(home, 0.05), 0.9)
        return np.tile([home, (1 - home) / 2, (1 - home) / 2], (len(targets), 1))


def _dated(results):
    dates = WORLD["matches"].set_index("match_id")["match_date"]
    return results.assign(match_date=results["match_id"].map(dates))


class SameDayLeaker(_Control):
    """Uses results of matches on the forecast date itself, from outside its inputs."""

    model_id = "same-day-leaker"

    def predict(self, history, targets):
        results = _dated(WORLD["results"])
        return self.forecast(
            targets, self.home_share(results[results["match_date"] == targets.as_of])
        )


class FutureLeaker(_Control):
    """Uses results dated after the forecast date, from outside its inputs."""

    model_id = "future-leaker"

    def predict(self, history, targets):
        results = _dated(WORLD["results"])
        return self.forecast(
            targets, self.home_share(results[results["match_date"] > targets.as_of])
        )


class TargetLeaker(_Control):
    """Looks up each target's own result from outside its inputs."""

    model_id = "target-leaker"

    def predict(self, history, targets):
        results = WORLD["results"].set_index("match_id")
        rows = []
        for match_id in targets.match_ids:
            home_win = results.loc[match_id, "home_goals"] > results.loc[match_id, "away_goals"]
            rows.append([0.5, 0.25, 0.25] if home_win else [0.25, 0.25, 0.5])
        return np.array(rows)


class LockedPresenceLeaker(_Control):
    """Changes its forecasts when final-test results are visible at all."""

    model_id = "locked-presence-leaker"

    def predict(self, history, targets):
        shift = 0.0 if WORLD.get("final_results") is None else 0.1
        return self.forecast(targets, 0.4 + shift)


_ORIGINAL_FINAL_HOME_GOALS = float(league()[2]["home_goals"].mean())


class LockedContentLeaker(_Control):
    """Depends on the content of final-test results: identical forecasts whether the original
    final-test results are visible or absent, different ones when their content changes."""

    model_id = "locked-content-leaker"

    def predict(self, history, targets):
        final = WORLD.get("final_results")
        shift = (
            0.0 if final is None else float(final["home_goals"].mean()) - _ORIGINAL_FINAL_HOME_GOALS
        )
        return self.forecast(targets, 0.4 + 0.05 * shift)


class StatefulModel(_Control):
    """Carries a call counter from one date to the next."""

    model_id = "stateful"

    def __init__(self):
        self.calls = 0

    def predict(self, history, targets):
        self.calls += 1
        return self.forecast(targets, 0.3 + 0.001 * min(self.calls, 100))


class RandomModel(_Control):
    """Uses an unseeded random number generator."""

    model_id = "random"

    def predict(self, history, targets):
        return np.random.default_rng().dirichlet([2, 2, 2], size=len(targets))


class OpenReader(_Control):
    model_id = "open-reader"

    def predict(self, history, targets):
        with open(__file__, encoding="utf-8") as handle:
            handle.read(1)
        return self.forecast(targets, 1 / 3)


class SilentOpenReader(_Control):
    """Tries to read a file and swallows the error: the attempt must still be detected."""

    model_id = "silent-open-reader"

    def predict(self, history, targets):
        try:
            open(__file__, encoding="utf-8").close()
        except Exception:  # noqa: BLE001, S110 - the leak must still be detected
            pass
        return self.forecast(targets, 1 / 3)


class PathReader(_Control):
    model_id = "path-reader"

    def predict(self, history, targets):
        Path(__file__).read_text(encoding="utf-8")
        return self.forecast(targets, 1 / 3)


class ParquetReader(_Control):
    model_id = "parquet-reader"

    def predict(self, history, targets):
        try:
            pd.read_parquet("data/processed/match_result.parquet")
        except Exception:  # noqa: BLE001, S110 - the leak must still be detected
            pass
        return self.forecast(targets, 1 / 3)


class DataLoader(_Control):
    model_id = "data-loader"

    def predict(self, history, targets):
        try:
            pla.evaluation.load_development_data()
        except Exception:  # noqa: BLE001, S110 - the leak must still be detected
            pass
        return self.forecast(targets, 1 / 3)


# A directory that does not exist: the real loaders would fail at their first existence check,
# before reaching any pandas/pyarrow/open call, so only an explicit route detects these calls.
_NO_DATA = Path("no-such-processed-directory")


class ValidationDataLoader(_Control):
    """Calls the M2.3 experiment loader through the package export."""

    model_id = "validation-data-loader"

    def predict(self, history, targets):
        try:
            pla.experiments.load_validation_data(_NO_DATA)
        except Exception:  # noqa: BLE001, S110 - the leak must still be detected
            pass
        return self.forecast(targets, 1 / 3)


class ValidationDataModuleLoader(_Control):
    """Calls the M2.3 experiment loader through its defining module."""

    model_id = "validation-data-module-loader"

    def predict(self, history, targets):
        try:
            pla.experiments.data_access.load_validation_data(_NO_DATA)
        except Exception:  # noqa: BLE001, S110 - the leak must still be detected
            pass
        return self.forecast(targets, 1 / 3)


class ManifestReader(_Control):
    """Reads the per-season result manifest."""

    model_id = "manifest-reader"

    def predict(self, history, targets):
        try:
            pla.store.partitions.read_manifest(_NO_DATA)
        except Exception:  # noqa: BLE001, S110 - the leak must still be detected
            pass
        return self.forecast(targets, 1 / 3)


class CommandsDataLoader(_Control):
    """Calls the loader through the name `pla.experiments.commands` imported directly."""

    model_id = "commands-data-loader"

    def predict(self, history, targets):
        try:
            pla.experiments.commands.load_validation_data(_NO_DATA)
        except Exception:  # noqa: BLE001, S110 - the leak must still be detected
            pass
        return self.forecast(targets, 1 / 3)


class _LeakyElo(_Control):
    """Real Elo, but given a history that reaches `days` beyond the forecast date's eve."""

    days = 0

    def predict(self, history, targets):
        data = development_data_from_frames(WORLD["matches"], WORLD["results"])
        history = history_before(data, targets.as_of + timedelta(days=self.days))
        state = elo.replay(history, elo.DEFAULT)
        frame = targets.frame()
        state.enter_season(frame["season"].iloc[0])
        pairs = zip(frame["home_team_id"], frame["away_team_id"], strict=True)
        return np.array(state.forecast(pairs))


class UpdateBeforeForecastElo(_LeakyElo):
    """Applies the forecast date's own results before forecasting it."""

    model_id = "elo-update-first"
    days = 1


class FutureResultsElo(_LeakyElo):
    model_id = "elo-future-results"
    days = 15


class FutureMembershipElo(_Control):
    """Centres on the teams that stay in the league, which is not known when a season starts."""

    model_id = "elo-future-membership"

    def predict(self, history, targets):
        class ContinuingTeamsOnly(elo.EloState):
            def enter_season(self, season):
                if self.season not in (None, season):
                    matches = WORLD["matches"]
                    now = matches.loc[matches["season"] == season]
                    staying = set(now["home_team_id"]) | set(now["away_team_id"])
                    self.ratings = {t: r for t, r in self.ratings.items() if t in staying}
                super().enter_season(season)

        with mock.patch.object(elo, "EloState", ContinuingTeamsOnly):
            return elo.EloForecaster().predict(history, targets)


class _LeakyGoals(_Control):
    """Real two-stage Dixon-Coles, but fitted as if the forecast date were `days` later, so the
    history includes results from the forecast date (1) or after it (more)."""

    days = 0

    def predict(self, history, targets):
        data = development_data_from_frames(WORLD["matches"], WORLD["results"])
        as_of = targets.as_of + timedelta(days=self.days)
        seen = history_before(data, as_of)
        # The model itself refuses a target that is already in its history, so a leak through
        # that route needs the check switched off.
        with mock.patch.object(goals, "_check_calendar"):
            fit = goals._fit(
                seen.matches(),
                seen.results(),
                targets.frame(),
                as_of,
                goals.DEFAULT,
                estimate_rho=True,
            )
        return goals.forecast_probabilities(fit)


class SameDayGoals(_LeakyGoals):
    model_id = "goals-same-day"
    days = 1


class FutureResultsGoals(_LeakyGoals):
    model_id = "goals-future-results"
    days = 15


class TargetOutcomeGoals(_Control):
    """Real two-stage Dixon-Coles, with rho moved by the targets' own goals."""

    model_id = "goals-target-outcome"

    def predict(self, history, targets):
        fit = goals.fit_goals(history, targets, goals.DEFAULT, estimate_rho=True)
        own = WORLD["results"].set_index("match_id").loc[list(targets.match_ids)]
        scale = 1 / (1 + float(own.to_numpy().sum()))
        return goals.forecast_probabilities(_with_rho(fit, fit.rho.rho * scale))


def _with_rho(fit, rho):
    return dataclasses.replace(fit, rho=dataclasses.replace(fit.rho, rho=rho))


class FutureMembershipGoals(_Control):
    """Treats teams that do not stay in the league as new: not known when a season starts."""

    model_id = "goals-future-membership"

    def predict(self, history, targets):
        def leaving(fixtures, season):
            matches = WORLD["matches"]
            now = matches.loc[matches["season"] == season]
            members = set(now["home_team_id"]) | set(now["away_team_id"])
            return frozenset(
                (set(fixtures["home_team_id"]) | set(fixtures["away_team_id"])) - members
            )

        with mock.patch.object(goals, "_new_teams", leaving):
            return goals.TwoStageDixonColesForecaster().predict(history, targets)


class LaterReferenceDateGoals(_Control):
    """Measures the weights from the last played date in the data, not from the forecast date."""

    model_id = "goals-later-reference"

    def predict(self, history, targets):
        honest, last = goals._weights, max(_dated(WORLD["results"])["match_date"])
        with mock.patch.object(goals, "_weights", lambda days, _, h: honest(days, last, h)):
            return goals.TwoStageDixonColesForecaster().predict(history, targets)


class CalendarRhoGoals(_Control):
    """Shrinks rho by the number of development fixtures still to come."""

    model_id = "goals-calendar-rho"

    def predict(self, history, targets):
        fit = goals.fit_goals(history, targets, goals.DEFAULT, estimate_rho=True)
        matches = WORLD["matches"]
        development = matches["season"] < pla.evaluation.FINAL_TEST_SEASONS[0]
        to_come = int((development & (matches["match_date"] > targets.as_of)).sum())
        return goals.forecast_probabilities(_with_rho(fit, fit.rho.rho / (1 + to_come)))


@pytest.mark.parametrize(
    ("check", "model", "message"),
    [
        (check_no_same_day_results, SameDayLeaker, "same day"),
        (check_no_future_results, FutureLeaker, "results after"),
        (check_no_target_outcome_access, TargetLeaker, "only the result of target"),
        (check_no_locked_results, LockedPresenceLeaker, "presence of final-test"),
        (check_no_locked_results, LockedContentLeaker, "content of final-test results"),
        (check_stateless_across_dates, StatefulModel, "state between dates"),
        (check_deterministic, StatefulModel, "not deterministic"),
        (check_deterministic, RandomModel, "not deterministic"),
        (check_no_file_access, OpenReader, "builtins.open"),
        (check_no_file_access, SilentOpenReader, "builtins.open"),
        (check_no_file_access, PathReader, "read_text"),
        (check_no_file_access, ParquetReader, "pandas.read_parquet"),
        (check_no_file_access, DataLoader, "load_development_data"),
        (check_no_file_access, ValidationDataLoader, "experiments.load_validation_data"),
        (check_no_file_access, ValidationDataModuleLoader, "data_access.load_validation_data"),
        (check_no_file_access, ManifestReader, "partitions.read_manifest"),
        (check_no_file_access, CommandsDataLoader, "commands.load_validation_data"),
        (check_no_same_day_results, UpdateBeforeForecastElo, "same day"),
        (check_no_target_outcome_access, UpdateBeforeForecastElo, "only the result of target"),
        (check_no_future_results, FutureResultsElo, "results after"),
        (check_no_future_membership, FutureMembershipElo, "teams appearing later"),
        (check_no_same_day_results, SameDayGoals, "same day"),
        (check_no_target_outcome_access, SameDayGoals, "only the result of target"),
        (check_no_target_outcome_access, TargetOutcomeGoals, "only the result of target"),
        (check_no_future_results, FutureResultsGoals, "results after"),
        (check_no_future_membership, FutureMembershipGoals, "teams appearing later"),
        (check_no_future_calendar, LaterReferenceDateGoals, "removed from the calendar"),
        (check_no_future_calendar, CalendarRhoGoals, "removed from the calendar"),
    ],
    ids=lambda value: value.__name__ if hasattr(value, "__name__") else value,
)
def test_checks_detect_deliberate_leaks(check, model, message):
    with pytest.raises(AssertionError, match=message):
        check(model)


@pytest.mark.parametrize(
    ("check", "model"),
    [
        (check_no_future_results, SameDayLeaker),
        (check_no_same_day_results, FutureLeaker),
    ],
    ids=lambda value: value.__name__,
)
def test_same_day_and_future_checks_tell_the_leaks_apart(check, model):
    check(model)  # each leaker passes the other check


@pytest.mark.parametrize("check", ALL_CHECKS, ids=lambda check: check.__name__)
@pytest.mark.parametrize(
    "model", [LaterReferenceDateGoals, CalendarRhoGoals], ids=lambda model: model.__name__
)
def test_only_the_calendar_check_detects_later_calendar_leaks(check, model):
    if check is check_no_future_calendar:
        with pytest.raises(AssertionError, match="removed from the calendar"):
            check(model)
    else:
        check(model)  # not detected: this is why D-059 adds the calendar check
