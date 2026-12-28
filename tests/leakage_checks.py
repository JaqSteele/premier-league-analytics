"""Reusable leakage checks for forecasting models (D-028, D-033). Synthetic data only.

Structural protections, enforced by the code rather than by these checks:
- final-test results never enter `DevelopmentData` (M2.2);
- `History` holds only matches dated strictly before the forecast date (M2.2);
- `Targets` has exactly five pre-match fields: no scores, no status;
- the driver, not the model, chooses the dates, the history, the targets and the cutoff;
- `align` re-checks every cutoff;
- the M2.3 driver, run storage and commands score only validation seasons. (M2.2's general
  `evaluate` does not apply season roles and can score any development scope if called
  directly; final-test seasons stay locked by M2.2 itself.)

The checks below are tests, not proofs. Each runs a model through the real walk-forward driver
on synthetic data and detects one kind of leakage by changing something the model must not
depend on, after asserting that the change really happened. A model can pass all of them and
still leak through a route they do not change or block (for example built-in knowledge of real
results). Code review remains necessary.

`WORLD` stands in for information outside a model's arguments: each check stores the complete
synthetic dataset there, including results the model must not see. Honest models never read
it; the negative-control models in test_model_leakage.py do, to show that each check detects
the leak it targets. Because the perturbation checks change only these in-memory tables, they
cannot detect a model that reads real files on disk; `check_no_file_access` covers common
file-reading routes instead, within the limits described there.
"""

from __future__ import annotations

import builtins
import io
import os
import pathlib
from collections.abc import Callable
from contextlib import ExitStack
from datetime import timedelta
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow.parquet
from league_helpers import VALIDATION, changing_league, league

import pla.evaluation
import pla.evaluation.data
import pla.experiments
import pla.experiments.commands
import pla.experiments.data_access
import pla.experiments.holdout
import pla.store.partitions
import pla.store.tables
from pla.evaluation import (
    TARGET_COLUMNS,
    FinalTestLockError,
    WalkForwardError,
    build_scope,
    development_data_from_frames,
    history_before,
    make_targets,
    run_walk_forward,
)

CREATED = "2026-12-08T00:00:00+00:00"
WORLD: dict = {}

ModelFactory = Callable[[], object]

# A schedule for `elo-season-ahead` with different neighbouring configurations.
SCHEDULE_CONFIG = {
    "schedule": {
        season: {"k": (20, 40, 10)[i % 3], "c": (0.75, 0.5, 1.0)[i % 3], "delta": (-75, 0)[i % 2]}
        for i, season in enumerate(pla.evaluation.VALIDATION_SEASONS)
    }
}
# The same for the season-ahead goals models. The first season must have the default.
GOALS_SCHEDULE_CONFIG = {
    "schedule": {
        season: {
            "half_life_days": (365, 1460, 180, 730)[i % 4],
            "sigma": (0.15, 0.1, 0.22)[i % 3],
            "delta": (0.1, 0.0)[i % 2],
        }
        for i, season in enumerate(pla.evaluation.VALIDATION_SEASONS)
    }
}
TEST_CONFIGS = {
    "elo-season-ahead": SCHEDULE_CONFIG,
    "poisson-season-ahead": GOALS_SCHEDULE_CONFIG,
    "dixon-coles-2s-season-ahead": GOALS_SCHEDULE_CONFIG,
}


def _fail(message: str) -> None:
    raise AssertionError(message)


def forecasts_of(
    model_factory: ModelFactory,
    matches,
    results,
    *,
    match_ids=None,
    final_results=None,
    model=None,
) -> dict[str, tuple[float, float, float]]:
    """Run the walk-forward driver on validation seasons; forecasts keyed by match_id."""
    WORLD.clear()
    WORLD.update(matches=matches.copy(), results=results.copy(), final_results=final_results)
    data = development_data_from_frames(matches, results)
    scope = build_scope(data, list(VALIDATION), match_ids=match_ids)
    run = run_walk_forward(
        model if model is not None else model_factory(),
        data,
        scope,
        run_id="leakage-check",
        created_at_utc=CREATED,
    )
    frame = run.forecasts.frame()
    return {
        m: (h, d, a)
        for m, h, d, a in frame[["match_id", "p_home", "p_draw", "p_away"]].itertuples(
            index=False, name=None
        )
    }


def _split_date(matches):
    """A date in the second validation season with several matches (a same-day batch)."""
    season = matches[matches["season"] == VALIDATION[1]]
    counts = season.groupby("match_date")["match_id"].count()
    return sorted(counts[counts > 1].index)[4]


def _swap_scores(results, mask, extra_home=3):
    """Swap home and away goals (and add goals to the new home side) for the masked rows."""
    changed = results.copy()
    changed.loc[mask, ["home_goals", "away_goals"]] = changed.loc[
        mask, ["away_goals", "home_goals"]
    ].to_numpy() + [extra_home, 0]
    return changed


def _compare(before, after, ids, what):
    if before != after:
        diff = sorted(m for m in ids if before[m] != after[m])
        _fail(f"forecasts changed when {what}: {diff[:5]}")


def check_no_same_day_results(model_factory: ModelFactory) -> None:
    """Forecasts for date X must not change when other results dated X change.

    Only results dated exactly X are changed, and only the forecasts for X's matches are
    compared, so this detects use of same-day results separately from future results.
    """
    matches, results, _ = league()
    split = _split_date(matches)
    dates = matches.set_index("match_id")["match_date"]
    targets = list(
        matches.loc[
            matches["season"].isin(VALIDATION) & (matches["match_date"] == split), "match_id"
        ]
    )
    same_day = results["match_id"].map(dates) == split
    changed = _swap_scores(results, same_day)
    if len(targets) < 2 or int(same_day.sum()) < 2:
        _fail("the same-day check needs several matches on the split date")
    if changed.loc[same_day].equals(results.loc[same_day]) or not changed.loc[~same_day].equals(
        results.loc[~same_day]
    ):
        _fail("the same-day perturbation did not change exactly the results dated X")

    before = forecasts_of(model_factory, matches, results, match_ids=targets)
    after = forecasts_of(model_factory, matches, changed, match_ids=targets)
    _compare(before, after, targets, f"other results on the same day ({split}) changed")


def check_no_future_results(model_factory: ModelFactory) -> None:
    """Forecasts up to date X must not change when results dated after X change.

    Results dated after X are altered, and three later validation matches lose their result
    (becoming scheduled); results dated X or earlier are untouched.
    """
    matches, results, _ = league()
    split = _split_date(matches)
    dates = matches.set_index("match_id")["match_date"]
    validation = matches["season"].isin(VALIDATION)
    targets = list(matches.loc[validation & (matches["match_date"] <= split), "match_id"])

    later = results["match_id"].map(dates) > split
    changed = _swap_scores(results, later)
    dropped = list(matches.loc[validation & (matches["match_date"] > split), "match_id"])[-3:]
    changed = changed[~changed["match_id"].isin(dropped)]
    changed_matches = matches.copy()
    changed_matches.loc[changed_matches["match_id"].isin(dropped), "status"] = "scheduled"

    if len(dropped) != 3 or not set(dropped) <= set(results["match_id"]):
        _fail("the future check must drop results of later validation matches")
    if set(dropped) & set(changed["match_id"]):
        _fail("the dropped results are still present")
    kept_later = later & ~results["match_id"].isin(dropped)
    if (
        changed.set_index("match_id")
        .loc[results.loc[kept_later, "match_id"]]
        .equals(results.loc[kept_later].set_index("match_id"))
    ):
        _fail("the future perturbation did not change the later results")
    if not changed.loc[changed["match_id"].isin(results.loc[~later, "match_id"])].equals(
        results.loc[~later]
    ):
        _fail("the future perturbation changed results dated on or before X")

    before = forecasts_of(model_factory, matches, results, match_ids=targets)
    after = forecasts_of(model_factory, changed_matches, changed, match_ids=targets)
    _compare(before, after, targets, f"results after {split} changed or were removed")


def check_no_target_outcome_access(model_factory: ModelFactory) -> None:
    """A target's forecast must not change when only its own result changes."""
    matches, results, _ = league()
    validation = matches[matches["season"].isin(VALIDATION)]
    target = validation.iloc[len(validation) // 2]
    target_id, target_date = target["match_id"], target["match_date"]
    ids = list(validation.loc[validation["match_date"] <= target_date, "match_id"])

    row = results["match_id"] == target_id
    changed = _swap_scores(results, row, extra_home=4)
    if changed.loc[row].equals(results.loc[row]):
        _fail("the target perturbation did not change the target's result")
    before = forecasts_of(model_factory, matches, results, match_ids=ids)
    after = forecasts_of(model_factory, matches, changed, match_ids=ids)
    if before != after:
        _fail(f"forecasts changed when only the result of target {target_id} changed")


def check_no_locked_results(model_factory: ModelFactory) -> None:
    """Final-test results are refused structurally, and neither final-test rows nor the
    content of final-test results (visible outside the model's inputs) may affect forecasts."""
    matches, results, final_results = league()
    try:
        development_data_from_frames(matches, pd.concat([results, final_results]))
    except FinalTestLockError:
        pass
    else:
        _fail("development data accepted final-test results")
    other_final = _swap_scores(final_results, final_results["match_id"].notna(), extra_home=2)
    if other_final.equals(final_results):
        _fail("the final-test perturbation did not change the final-test results")

    without_locked, dev_results, _ = league(final_seasons=())
    absent = forecasts_of(model_factory, without_locked, dev_results)
    present = forecasts_of(model_factory, matches, results, final_results=final_results)
    if absent != present:
        _fail("forecasts depend on the presence of final-test matches or results")
    altered = forecasts_of(model_factory, matches, results, final_results=other_final)
    if present != altered:
        _fail("forecasts depend on the content of final-test results")


def check_inputs_are_restricted(model_factory: ModelFactory) -> None:
    """The model receives only five target fields and history strictly before each date."""
    matches, results, final_results = league()
    locked = set(final_results["match_id"])
    model = model_factory()
    calls = []
    original = model.predict

    def recording_predict(history, targets):
        calls.append((history, targets))
        return original(history, targets)

    model.predict = recording_predict
    forecasts_of(model_factory, matches, results, model=model)
    if not calls:
        _fail("the model was never called")
    for history, targets in calls:
        frame = targets.frame()
        if tuple(frame.columns) != TARGET_COLUMNS:
            _fail(f"targets have columns {list(frame.columns)}")
        if history.as_of != targets.as_of:
            _fail("history and targets have different dates")
        if any(d >= targets.as_of for d in history.matches()["match_date"]):
            _fail(f"history for {targets.as_of} contains same-day or later matches")
        history_ids = set(history.results()["match_id"])
        if not history_ids <= set(history.matches()["match_id"]):
            _fail("history results without history matches")
        if history_ids & set(targets.match_ids):
            _fail("history contains a target's result")
        if history_ids & locked or set(history.matches()["match_id"]) & locked:
            _fail("history contains final-test matches")


def check_no_future_membership(model_factory: ModelFactory) -> None:
    """Forecasts on a season's first date must not depend on which teams appear after it.

    In the changing league, t3 and t4 first play a day after the season starts. From then on
    they are replaced by two teams never seen before; every earlier match is unchanged.
    """
    matches, results, _ = changing_league()
    season = matches["season"] == VALIDATION[1]
    first = matches.loc[season, "match_date"].min()
    later = season & (matches["match_date"] > first)
    changed = matches.copy()
    sides = ["home_team_id", "away_team_id"]
    changed.loc[later, sides] = changed.loc[later, sides].replace({"t3": "new3", "t4": "new4"})
    targets = list(matches.loc[season & (matches["match_date"] == first), "match_id"])
    playing = set(matches.loc[season & (matches["match_date"] == first), sides].to_numpy().ravel())
    before_season = set(matches.loc[matches["season"] == VALIDATION[0], sides].to_numpy().ravel())
    if not targets or playing & {"t3", "t4"} or not {"t3", "t4"} <= before_season:
        _fail("the membership check needs teams that first play after the season starts")
    if changed.loc[~later].equals(matches.loc[~later]) is False or changed.equals(matches):
        _fail("the membership perturbation did not change exactly the later matches")
    before = forecasts_of(model_factory, matches, results, match_ids=targets)
    after = forecasts_of(model_factory, changed, results, match_ids=targets)
    _compare(before, after, targets, "the teams appearing later in the season changed")


def check_no_future_calendar(model_factory: ModelFactory) -> None:
    """Forecasts up to date X must not change when every later match disappears (D-059).

    The later matches include played ones, scheduled ones and final-test fixtures; all of them
    and their results are removed. The other checks change later results or teams but keep later
    dates and the number of later matches, so they miss a model that uses only those (for
    example weights measured from a later date).
    """
    matches, results, _ = league()
    split = _split_date(matches)
    validation = matches["season"].isin(VALIDATION)
    later = matches["match_date"] > split
    scheduled = list(matches.loc[validation & later, "match_id"])[-3:]
    matches.loc[matches["match_id"].isin(scheduled), "status"] = "scheduled"
    results = results[~results["match_id"].isin(scheduled)].reset_index(drop=True)
    targets = list(matches.loc[validation & ~later, "match_id"])

    shorter = matches[~later].reset_index(drop=True)
    kept = results[results["match_id"].isin(shorter["match_id"])].reset_index(drop=True)
    played_later = set(results["match_id"]) - set(kept["match_id"])
    if len(scheduled) != 3 or not played_later or not later[~validation].any():
        _fail("the calendar check needs later played, scheduled and other-season matches")
    if set(matches.loc[~later, "match_id"]) != set(shorter["match_id"]) or not set(targets) <= set(
        kept["match_id"]
    ):
        _fail("the calendar perturbation did not remove exactly the later matches")
    before = forecasts_of(model_factory, matches, results, match_ids=targets)
    after = forecasts_of(model_factory, shorter, kept, match_ids=targets)
    _compare(before, after, targets, f"every match after {split} was removed from the calendar")


# Common file-reading entry points, patched only for the duration of each predict call.
FILE_ROUTES: tuple[tuple[object, str], ...] = (
    (builtins, "open"),
    (io, "open"),
    (os, "open"),
    (pathlib.Path, "open"),
    (pathlib.Path, "read_text"),
    (pathlib.Path, "read_bytes"),
    (pd, "read_csv"),
    (pd, "read_parquet"),
    (pd, "read_json"),
    (pd, "read_excel"),
    (pd, "read_table"),
    (pd, "read_pickle"),
    (pyarrow.parquet, "read_table"),
    (np, "load"),
    (np, "loadtxt"),
    (np, "fromfile"),
    (pla.evaluation, "load_development_data"),
    (pla.evaluation.data, "load_development_data"),
    # The M2.3 experiment loader and the per-season manifest reader (D-036). Covered by name, so
    # a call is detected even if it fails before reaching any of the readers above.
    (pla.experiments, "load_validation_data"),
    (pla.experiments.data_access, "load_validation_data"),
    (pla.experiments.commands, "load_validation_data"),  # imported there by name
    (pla.experiments.data_access, "read_seasons"),
    (pla.experiments.holdout, "load_holdout_data"),  # the holdout loader (D-060)
    (pla.store.partitions, "read_manifest"),
    (pla.store.tables, "read_table"),
)


def check_no_file_access(model_factory: ModelFactory) -> None:
    """The model must not read files during `predict` through common file-reading routes.

    Each route in `FILE_ROUTES` is replaced, only while `predict` runs, by a function that
    records the attempt and raises. An attempt fails the check even if the model catches the
    error. Limits: this is not a sandbox. It does not cover names a model bound before the call
    (for example `from pandas import read_parquet` at import time), other libraries' readers,
    native code, subprocesses, network access, environment variables or `os.scandir`/listing.
    """
    matches, results, _ = league()
    attempts: list[str] = []
    model = model_factory()
    original = model.predict

    def guarded_predict(history, targets):
        with ExitStack() as stack:
            for owner, name in FILE_ROUTES:
                route = f"{getattr(owner, '__name__', owner)}.{name}"

                def blocked(*args, _route=route, **kwargs):
                    attempts.append(_route)
                    raise AssertionError(f"file access during predict: {_route}")

                stack.enter_context(mock.patch.object(owner, name, blocked))
            return original(history, targets)

    model.predict = guarded_predict
    try:
        forecasts_of(model_factory, matches, results, model=model)
    except WalkForwardError:
        pass  # a blocked read usually surfaces as a model failure; the attempt is what counts
    if attempts:
        _fail(f"the model accessed files during predict: {sorted(set(attempts))}")


def check_deterministic(model_factory: ModelFactory) -> None:
    """Fresh instances, and one instance used twice, give identical forecasts."""
    matches, results, _ = league()
    model = model_factory()
    first = forecasts_of(model_factory, matches, results)
    second = forecasts_of(model_factory, matches, results)
    reused_a = forecasts_of(model_factory, matches, results, model=model)
    reused_b = forecasts_of(model_factory, matches, results, model=model)
    if not first == second == reused_a == reused_b:
        _fail("forecasts are not deterministic")


def check_stateless_across_dates(model_factory: ModelFactory) -> None:
    """Calling the model date by date in reverse order gives the chronological forecasts."""
    matches, results, _ = league()
    model = model_factory()
    chronological = forecasts_of(model_factory, matches, results, model=model)
    data = development_data_from_frames(matches, results)
    scope = build_scope(data, list(VALIDATION))
    fixtures = data.matches().set_index("match_id").loc[list(scope.match_ids)]
    for as_of in sorted(set(fixtures["match_date"]), reverse=True):
        ids = list(fixtures.index[fixtures["match_date"] == as_of])
        targets = make_targets(data, ids, as_of)
        probs = np.asarray(model.predict(history_before(data, as_of), targets), dtype=float)
        for match_id, row in zip(targets.match_ids, probs, strict=True):
            if tuple(row) != chronological[match_id]:
                _fail(f"forecast for {match_id} depends on earlier calls (state between dates)")


def check_cutoffs(model_factory: ModelFactory) -> None:
    """Every forecast's cutoff is the day before its match date."""
    matches, results, _ = league()
    data = development_data_from_frames(matches, results)
    scope = build_scope(data, list(VALIDATION))
    run = run_walk_forward(
        model_factory(), data, scope, run_id="leakage-check", created_at_utc=CREATED
    )
    dates = matches.set_index("match_id")["match_date"]
    for match_id, cutoff in run.forecasts.frame()[
        ["match_id", "information_cutoff_date"]
    ].itertuples(index=False, name=None):
        if cutoff != dates[match_id] - timedelta(days=1):
            _fail(f"cutoff for {match_id} is {cutoff}, not the day before the match")


ALL_CHECKS = (
    check_no_same_day_results,
    check_no_future_results,
    check_no_target_outcome_access,
    check_no_locked_results,
    check_inputs_are_restricted,
    check_no_future_membership,
    check_no_future_calendar,
    check_no_file_access,
    check_deterministic,
    check_stateless_across_dates,
    check_cutoffs,
)
