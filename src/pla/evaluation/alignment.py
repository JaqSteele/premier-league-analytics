"""Alignment of forecasts with an evaluation scope (decisions D-024, D-027, D-028).

`align` refuses, in this order: forecasts for locked (final-test) matches, a scope built from
different data, unknown matches, development matches outside the scope, missing forecasts, and
information cutoffs on or after the match date. Nothing is dropped silently.
"""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field

import pandas as pd

from pla.evaluation.data import DevelopmentData, EvaluationScope, check_exact_coverage
from pla.evaluation.errors import (
    AlignmentError,
    FinalTestLockError,
    TemporalIntegrityError,
    with_ids,
)
from pla.evaluation.forecasts import PROBABILITY_COLUMNS, ForecastTable
from pla.evaluation.provenance import RUN_ID_PATTERN

ALIGNED_COLUMNS: tuple[str, ...] = (
    "match_id",
    "season",
    "match_date",
    *PROBABILITY_COLUMNS,
    "information_cutoff_date",
)

_TOKEN = object()


@dataclass(frozen=True, eq=False)
class AlignedForecasts:
    """Forecasts matched one-to-one with an evaluation scope. Create with `align`."""

    run_id: str
    scope: EvaluationScope
    _frame: pd.DataFrame = field(repr=False)
    _token: InitVar[object] = None

    def __post_init__(self, _token: object) -> None:
        if _token is not _TOKEN:
            raise TypeError("create AlignedForecasts with align")
        if not isinstance(self.run_id, str) or not RUN_ID_PATTERN.fullmatch(self.run_id):
            raise AlignmentError(f"run_id must match {RUN_ID_PATTERN.pattern}: {self.run_id!r}")
        if not isinstance(self.scope, EvaluationScope):
            raise AlignmentError("scope must be an EvaluationScope")
        check_exact_coverage(
            self._frame["match_id"], self.scope.match_ids, "aligned forecasts", AlignmentError
        )

    def frame(self) -> pd.DataFrame:
        """A copy, sorted by match_date then match_id."""
        return self._frame.copy()


def align(
    forecasts: ForecastTable, scope: EvaluationScope, data: DevelopmentData
) -> AlignedForecasts:
    """Match forecasts to the scope exactly, checking the final-test lock and the cutoff rule."""
    if not isinstance(forecasts, ForecastTable):
        raise TypeError("forecasts must be a ForecastTable (use validate_forecast_table)")
    if not isinstance(scope, EvaluationScope):
        raise TypeError("scope must be an EvaluationScope (use build_scope)")
    if not isinstance(data, DevelopmentData):
        raise TypeError("data must be DevelopmentData")

    table = forecasts.frame()
    ids = set(table["match_id"])
    locked = ids & data.locked_match_ids
    if locked:
        raise FinalTestLockError(
            with_ids("forecasts for final-test matches are not allowed", locked)
        )
    if scope.data_snapshot_sha256 != data.snapshot_sha256:
        raise AlignmentError("the scope was built from different data (snapshot hashes differ)")
    matches = data.matches().set_index("match_id")
    unknown = ids - set(matches.index)
    if unknown:
        raise AlignmentError(with_ids("forecasts for unknown matches", unknown))
    in_scope = set(scope.match_ids)
    outside = ids - in_scope
    if outside:
        raise AlignmentError(with_ids("forecasts for matches outside the scope", outside))
    missing = in_scope - ids
    if missing:
        raise AlignmentError(with_ids("matches in the scope without a forecast", missing))

    joined = table.merge(
        matches[["season", "match_date"]], left_on="match_id", right_index=True, validate="1:1"
    )
    late = [
        m
        for m, cutoff, match_date in zip(
            joined["match_id"], joined["information_cutoff_date"], joined["match_date"], strict=True
        )
        if not cutoff < match_date
    ]
    if late:
        raise TemporalIntegrityError(
            with_ids("information_cutoff_date must be before the match date", late)
        )
    frame = (
        joined.loc[:, list(ALIGNED_COLUMNS)]
        .sort_values(["match_date", "match_id"])
        .reset_index(drop=True)
    )
    return AlignedForecasts(run_id=forecasts.run_id, scope=scope, _frame=frame, _token=_TOKEN)
