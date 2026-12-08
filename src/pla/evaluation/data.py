"""Development data and evaluation scope, with the final-test boundary (D-014, D-024, D-027).

Final-test match metadata (identifiers only) is kept so that forecasts for those matches can be
recognised and refused. Final-test results are never returned by this module:

- `load_development_data` reads `match.parquet` first (no scores), then the `match_id` column of
  `match_result.parquet` alone (to reject result rows that belong to no match), then
  `match_result.parquet` with a pyarrow filter on development match_ids. The processed results file is a single row
  group, so pyarrow decodes it in full, final-test rows included, in its own buffers before the
  filter removes them. Final-test results never become pandas or Python objects and never leave
  this function; they are, briefly, decoded in Arrow memory. Physical separation of the files is
  deferred to the final-test opening procedure (M3).
- `development_data_from_frames` refuses results for locked matches instead of dropping them.

Seasons from the first final-test season onwards (the final-test seasons and any later season)
are locked: their results are excluded and forecasts for their matches are refused.

`DevelopmentData` keeps its tables private and returns copies. Results are deliberately not part
of its public interface: forecasting code receives only the `History` from `history_before`,
and only the evaluation layer reads results. This is a practical architectural safeguard, not
a security guarantee: Python cannot stop code that deliberately reaches into private state.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import InitVar, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from pla import paths
from pla.evaluation.errors import DataContractError, FinalTestLockError, ScopeError, with_ids
from pla.evaluation.provenance import (
    check_date,
    check_identifier,
    data_snapshot_sha256,
    is_missing,
    scope_sha256,
)
from pla.ingest.openfootball import check_season
from pla.schema.tables import MATCH_STATUSES

FINAL_TEST_SEASONS: tuple[str, ...] = ("2023-24", "2024-25", "2025-26")  # decision D-014
MATCH_COLUMNS: tuple[str, ...] = (
    "match_id",
    "season",
    "match_date",
    "status",
    "home_team_id",
    "away_team_id",
)
RESULT_COLUMNS: tuple[str, ...] = ("match_id", "home_goals", "away_goals")
_MAX_GOALS = int(np.iinfo(np.int64).max)  # goals are stored as int64

# Only this module's factory functions pass _TOKEN. It is an InitVar, so it is not stored on the
# object and dataclasses.replace cannot copy it: direct construction and replace() both fail.
_TOKEN = object()


def is_locked_season(season: str) -> bool:
    """True for the final-test seasons and any later season (labels sort chronologically)."""
    return season >= FINAL_TEST_SEASONS[0]


@dataclass(frozen=True, eq=False)
class DevelopmentData:
    """Validated development-season matches and results, plus locked match identifiers.

    Create with `load_development_data` or `development_data_from_frames`, never directly.
    """

    _matches: pd.DataFrame = field(repr=False)
    _results: pd.DataFrame = field(repr=False)
    locked_match_ids: frozenset[str]
    seasons: tuple[str, ...]
    snapshot_sha256: str
    _token: InitVar[object] = None

    def __post_init__(self, _token: object) -> None:
        if _token is not _TOKEN:
            raise TypeError(
                "create DevelopmentData with load_development_data or development_data_from_frames"
            )
        result_ids = set(self._results["match_id"])
        if result_ids & self.locked_match_ids:
            raise FinalTestLockError("development data must not contain locked results")
        if not result_ids <= set(self._matches["match_id"]):
            raise DataContractError("development results must belong to development matches")
        if self.seasons != tuple(sorted(set(self._matches["season"]))):
            raise DataContractError("seasons do not match the development matches")

    def matches(self) -> pd.DataFrame:
        """A copy of the development match metadata (no scores), sorted by date and match_id."""
        return self._matches.copy()


def _development_results(data: DevelopmentData) -> pd.DataFrame:
    """A copy of the development results. For the evaluation layer and `history_before` only."""
    return data._results.copy()


def check_exact_coverage(
    ids: Iterable[object], expected: Iterable[str], what: str, error: type[ValueError]
) -> None:
    """Raise `error` unless `ids` are non-empty strings covering `expected` exactly, once each."""
    items = [check_identifier(i, f"{what} match_id", error) for i in ids]
    duplicates = {m for m, n in Counter(items).items() if n > 1}
    if duplicates:
        raise error(with_ids(f"duplicate match_ids in {what}", duplicates))
    wanted = set(expected)
    missing = wanted - set(items)
    if missing:
        raise error(with_ids(f"scope matches missing from {what}", missing))
    extra = set(items) - wanted
    if extra:
        raise error(with_ids(f"{what} contains matches outside the scope", extra))


@dataclass(frozen=True)
class EvaluationScope:
    """The explicitly declared set of development matches to evaluate (decision D-027)."""

    match_ids: tuple[str, ...]
    seasons: tuple[str, ...]
    data_snapshot_sha256: str
    scope_sha256: str
    _token: InitVar[object] = None

    def __post_init__(self, _token: object) -> None:
        if _token is not _TOKEN:
            raise TypeError("create an EvaluationScope with build_scope")
        ids = self.match_ids
        if not isinstance(ids, tuple) or not ids or list(ids) != sorted(set(ids)):
            raise ScopeError("scope match_ids must be a non-empty, sorted tuple without duplicates")
        if not isinstance(self.seasons, tuple) or not self.seasons:
            raise ScopeError("scope seasons must be a non-empty tuple")
        if any(is_locked_season(s) for s in self.seasons):
            raise FinalTestLockError("a scope cannot contain final-test seasons")
        if self.scope_sha256 != scope_sha256(ids):
            raise ScopeError("scope_sha256 does not match the scope's match_ids")


# --- Contract checks -------------------------------------------------------------------------


def _check_columns(frame: object, expected: tuple[str, ...], name: str) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise DataContractError(f"{name} must be a pandas DataFrame, got {type(frame).__name__}")
    missing = [c for c in expected if c not in frame.columns]
    extra = [c for c in frame.columns if c not in expected]
    if missing or extra:
        raise DataContractError(f"{name} columns: missing {missing}, unexpected {extra}")


def _row_ids(frame: pd.DataFrame, mask: Iterable[bool]) -> list[str]:
    return [str(i) for i, bad in zip(frame["match_id"], mask, strict=True) if bad]


def _check_matches(matches: pd.DataFrame) -> None:
    """Contract for the processed `match` columns used here (docs/schema.md, D-016, D-022)."""
    if matches.empty:
        raise DataContractError("match table is empty")
    for column in MATCH_COLUMNS:
        nulls = [is_missing(v) for v in matches[column]]
        if any(nulls):
            raise DataContractError(
                with_ids(f"match column {column} has nulls", _row_ids(matches, nulls))
            )
    for column in ("match_id", "season", "status", "home_team_id", "away_team_id"):
        for value in matches[column]:
            check_identifier(value, f"match {column}", DataContractError)
    duplicates = {m for m, n in Counter(matches["match_id"]).items() if n > 1}
    if duplicates:
        raise DataContractError(with_ids("duplicate match_id in match table", duplicates))
    for match_id, season in zip(matches["match_id"], matches["season"], strict=True):
        try:
            check_season(season)
        except ValueError as exc:
            raise DataContractError(f"season of {match_id}: {exc}") from None
    for match_id, value in zip(matches["match_id"], matches["match_date"], strict=True):
        check_date(value, f"match_date of {match_id}", DataContractError)
    bad_status = ~matches["status"].isin(MATCH_STATUSES)
    if bad_status.any():
        raise DataContractError(
            with_ids(f"status must be one of {MATCH_STATUSES}", _row_ids(matches, bad_status))
        )
    same_team = matches["home_team_id"] == matches["away_team_id"]
    if same_team.any():
        raise DataContractError(with_ids("a team cannot play itself", _row_ids(matches, same_team)))


def _valid_goal(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, (int, np.integer)):
        return int(value) >= 0
    if isinstance(value, (float, np.floating)):
        return bool(np.isfinite(value)) and value == int(value) and value >= 0
    return False


def _check_results(results: pd.DataFrame, dev_matches: pd.DataFrame) -> pd.DataFrame:
    """Contract for development results; returns them with int64 goals."""
    for value in results["match_id"]:
        check_identifier(value, "result match_id", DataContractError)
    duplicates = {m for m, n in Counter(results["match_id"]).items() if n > 1}
    if duplicates:
        raise DataContractError(with_ids("duplicate result rows", duplicates))
    status = dev_matches.set_index("match_id")["status"]
    orphans = set(results["match_id"]) - set(status.index)
    if orphans:
        raise DataContractError(with_ids("result rows without a development match", orphans))
    home_missing = [is_missing(v) for v in results["home_goals"]]
    away_missing = [is_missing(v) for v in results["away_goals"]]
    one_missing = [h != a for h, a in zip(home_missing, away_missing, strict=True)]
    if any(one_missing):
        raise DataContractError(
            with_ids(
                "home and away goals must both be present or both absent",
                _row_ids(results, one_missing),
            )
        )
    both_missing = [h and a for h, a in zip(home_missing, away_missing, strict=True)]
    if any(both_missing):
        raise DataContractError(
            with_ids(
                "result rows must contain goals (a match without a result has no result row)",
                _row_ids(results, both_missing),
            )
        )
    for column in ("home_goals", "away_goals"):
        bad = [not _valid_goal(v) for v in results[column]]
        if any(bad):
            raise DataContractError(
                with_ids(f"{column} must be whole numbers >= 0", _row_ids(results, bad))
            )
        too_large = [int(v) > _MAX_GOALS for v in results[column]]
        if any(too_large):
            raise DataContractError(
                with_ids(
                    f"{column} exceeds the supported int64 range", _row_ids(results, too_large)
                )
            )
    not_finished = [status[m] != "finished" for m in results["match_id"]]
    if any(not_finished):
        raise DataContractError(
            with_ids(
                "result rows are allowed only for finished matches", _row_ids(results, not_finished)
            )
        )
    finished = set(status.index[status == "finished"])
    without_result = finished - set(results["match_id"])
    if without_result:
        raise DataContractError(with_ids("finished matches without a result row", without_result))
    return results.astype({"home_goals": "int64", "away_goals": "int64"})


def _build(matches: pd.DataFrame, dev_results: pd.DataFrame) -> DevelopmentData:
    locked = matches["season"].map(is_locked_season).astype(bool)
    locked_ids = frozenset(matches.loc[locked, "match_id"])
    dev_matches = matches.loc[~locked, list(MATCH_COLUMNS)].copy()
    if dev_matches.empty:
        raise DataContractError("no development-season matches")
    leaked = set(dev_results["match_id"]) & locked_ids
    if leaked:
        raise FinalTestLockError(
            with_ids("results supplied for locked (final-test) matches", leaked)
        )
    dev_results = _check_results(dev_results.loc[:, list(RESULT_COLUMNS)].copy(), dev_matches)
    dev_matches["match_date"] = dev_matches["match_date"].astype(object)
    dev_matches = dev_matches.sort_values(["match_date", "match_id"]).reset_index(drop=True)
    dev_results = dev_results.sort_values("match_id").reset_index(drop=True)
    return DevelopmentData(
        _matches=dev_matches,
        _results=dev_results,
        locked_match_ids=locked_ids,
        seasons=tuple(sorted(set(dev_matches["season"]))),
        snapshot_sha256=data_snapshot_sha256(dev_matches, dev_results),
        _token=_TOKEN,
    )


# --- Constructors ----------------------------------------------------------------------------


def load_development_data(processed_dir: Path = paths.PROCESSED) -> DevelopmentData:
    """Read processed tables, keeping locked-season match identifiers but not their results."""
    match_path = processed_dir / "match.parquet"
    result_path = processed_dir / "match_result.parquet"
    for path in (match_path, result_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run `pla validate` first")
    try:
        matches = pd.read_parquet(match_path, columns=list(MATCH_COLUMNS))
    except (KeyError, ValueError) as exc:
        raise DataContractError(f"cannot read the required match columns ({exc})") from None
    _check_matches(matches)
    dev_ids = sorted(matches.loc[~matches["season"].map(is_locked_season).astype(bool), "match_id"])
    if not dev_ids:
        raise DataContractError("no development-season matches")
    # Result identifiers only (no goals), to detect result rows that belong to no known match;
    # the filtered read below would otherwise drop them without notice. Results of locked
    # matches are legitimate here and are excluded by the filter.
    try:
        result_ids = pd.read_parquet(result_path, columns=["match_id"])["match_id"]
    except (KeyError, ValueError) as exc:
        raise DataContractError(f"cannot read the result match_id column ({exc})") from None
    for value in result_ids:
        check_identifier(value, "result match_id", DataContractError)
    orphans = set(result_ids) - set(matches["match_id"])
    if orphans:
        raise DataContractError(with_ids("result rows without a match", orphans))
    try:
        results = pd.read_parquet(
            result_path, columns=list(RESULT_COLUMNS), filters=[("match_id", "in", dev_ids)]
        )
    except (KeyError, ValueError) as exc:
        raise DataContractError(f"cannot read the required result columns ({exc})") from None
    return _build(matches, results)


def development_data_from_frames(matches: pd.DataFrame, results: pd.DataFrame) -> DevelopmentData:
    """Build development data from in-memory tables (all-season match metadata, dev results).

    `results` must not contain any locked match: it raises `FinalTestLockError` rather than
    dropping them, so callers cannot hold final-test results and pass them in.
    """
    _check_columns(matches, MATCH_COLUMNS, "matches")
    _check_columns(results, RESULT_COLUMNS, "results")
    _check_matches(matches)
    return _build(matches.copy(), results.copy())


# --- Evaluation scope ------------------------------------------------------------------------


def _as_string_list(values: object, name: str) -> list[str]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise ScopeError(f"{name} must be a list of strings, got {type(values).__name__}")
    items = [check_identifier(v, name, ScopeError) for v in values]
    if not items:
        raise ScopeError(f"{name} must not be empty")
    duplicates = {v for v, n in Counter(items).items() if n > 1}
    if duplicates:
        raise ScopeError(with_ids(f"duplicate {name}", duplicates))
    return items


def build_scope(
    data: DevelopmentData, seasons: Iterable[str], *, match_ids: Iterable[str] | None = None
) -> EvaluationScope:
    """Declare the matches to evaluate: whole development seasons, or listed matches in them."""
    if not isinstance(data, DevelopmentData):
        raise TypeError("data must be DevelopmentData")
    requested = _as_string_list(seasons, "seasons")
    locked = [s for s in requested if is_locked_season(s)]
    if locked:
        raise FinalTestLockError(with_ids("final-test seasons cannot be evaluated", locked))
    unknown = [s for s in requested if s not in data.seasons]
    if unknown:
        raise ScopeError(with_ids("seasons not in the development data", unknown))
    matches = data._matches
    in_seasons = matches[matches["season"].isin(requested)]
    if match_ids is None:
        unfinished = in_seasons.loc[in_seasons["status"] != "finished", "match_id"]
        if not unfinished.empty:
            raise ScopeError(
                with_ids(
                    "requested seasons contain matches without results; list match_ids explicitly",
                    unfinished,
                )
            )
        chosen = list(in_seasons["match_id"])
    else:
        chosen = _as_string_list(match_ids, "match_ids")
        locked_ids = [m for m in chosen if m in data.locked_match_ids]
        if locked_ids:
            raise FinalTestLockError(with_ids("final-test matches cannot be evaluated", locked_ids))
        status = in_seasons.set_index("match_id")["status"]
        outside = [m for m in chosen if m not in status.index]
        if outside:
            raise ScopeError(
                with_ids("match_ids not in the requested development seasons", outside)
            )
        unfinished = [m for m in chosen if status[m] != "finished"]
        if unfinished:
            raise ScopeError(with_ids("match_ids without results", unfinished))
    ids = tuple(sorted(chosen))
    return EvaluationScope(
        match_ids=ids,
        seasons=tuple(sorted(requested)),
        data_snapshot_sha256=data.snapshot_sha256,
        scope_sha256=scope_sha256(ids),
        _token=_TOKEN,
    )
