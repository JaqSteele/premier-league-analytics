"""Season roles within the development period (decision D-032).

- 2010-11 is burn-in: history only, never scored.
- 2011-12 to 2020-21 are validation seasons: all M2.3/M2.4 development, tuning and comparison.
- 2021-22 and 2022-23 are the selection holdout: used as history like any earlier season, but
  never scored until M3 opens them once, with a recorded opening, to choose among finalists.
- 2023-24 onwards is locked (final test, D-014/D-024; `pla.evaluation.data`).

The M2.3 driver, run storage and commands use `check_scorable`, so they score only validation
seasons; M2.2's general `evaluate` does not apply season roles. There is deliberately no option
to score the holdout here; M3 adds the formal opening procedure.
"""

from __future__ import annotations

from pla.evaluation.data import DevelopmentData, EvaluationScope, is_locked_season
from pla.evaluation.errors import FinalTestLockError, HoldoutLockError, ScopeError, with_ids

BURN_IN_SEASONS: tuple[str, ...] = ("2010-11",)
VALIDATION_SEASONS: tuple[str, ...] = (
    "2011-12",
    "2012-13",
    "2013-14",
    "2014-15",
    "2015-16",
    "2016-17",
    "2017-18",
    "2018-19",
    "2019-20",
    "2020-21",
)
HOLDOUT_SEASONS: tuple[str, ...] = ("2021-22", "2022-23")

BURN_IN = "burn_in"
VALIDATION = "validation"
HOLDOUT = "holdout"
FINAL_TEST = "final_test"
UNASSIGNED = "unassigned"


def season_role(season: str) -> str:
    """The role of a season label: burn_in, validation, holdout, final_test or unassigned."""
    if is_locked_season(season):
        return FINAL_TEST
    if season in HOLDOUT_SEASONS:
        return HOLDOUT
    if season in VALIDATION_SEASONS:
        return VALIDATION
    if season in BURN_IN_SEASONS:
        return BURN_IN
    return UNASSIGNED


def _refuse(seasons: list[str]) -> None:
    roles = {s: season_role(s) for s in seasons}
    locked = [s for s, r in roles.items() if r == FINAL_TEST]
    if locked:
        raise FinalTestLockError(with_ids("final-test seasons cannot be scored", locked))
    holdout = [s for s, r in roles.items() if r == HOLDOUT]
    if holdout:
        raise HoldoutLockError(
            with_ids("selection-holdout seasons cannot be scored before M3 opens them", holdout)
        )
    burn_in = [s for s, r in roles.items() if r == BURN_IN]
    if burn_in:
        raise ScopeError(with_ids("burn-in seasons are history only and are never scored", burn_in))
    other = [s for s, r in roles.items() if r != VALIDATION]
    if other:
        raise ScopeError(with_ids("seasons without a scoring role", other))


def check_scorable_seasons(seasons: list[str]) -> None:
    """Raise unless every requested season is a validation season (before any data is read)."""
    _refuse(list(seasons))


RESULTS_BURN_IN_AND_VALIDATION_ONLY = "burn_in_and_validation_only"
RESULTS_INCLUDE_OTHER_SEASONS = "includes_other_seasons"


def result_access(seasons: tuple[str, ...]) -> str:
    """Label for the seasons whose results were available to a run (recorded in its manifest)."""
    allowed = set(BURN_IN_SEASONS) | set(VALIDATION_SEASONS)
    if set(seasons) <= allowed:
        return RESULTS_BURN_IN_AND_VALIDATION_ONLY
    return RESULTS_INCLUDE_OTHER_SEASONS


def check_scorable(scope: EvaluationScope, data: DevelopmentData) -> None:
    """Raise unless every season and every match of the scope is a validation season/match."""
    if not isinstance(scope, EvaluationScope):
        raise TypeError("scope must be an EvaluationScope (use build_scope)")
    if not isinstance(data, DevelopmentData):
        raise TypeError("data must be DevelopmentData")
    _refuse(list(scope.seasons))
    seasons = data.matches().set_index("match_id")["season"]
    _refuse(sorted({seasons[m] for m in scope.match_ids if m in seasons.index}))
