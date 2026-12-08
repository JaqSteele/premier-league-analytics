"""Point-in-time training data (decisions D-015, D-028).

`history_before` is the sanctioned way for forecasting code to obtain historical data. It
returns development matches dated strictly before `as_of`, and their results; matches on the
same date are excluded because kickoff times are unknown. Final-test results cannot appear,
because `DevelopmentData` never holds them.

Forecasting functions (from M2.3) receive only the `History`, never the `DevelopmentData`. This
limits what data a model is given; it does not prove leakage impossible, because code can still
obtain data by other means, for example by reading files itself.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import InitVar, dataclass, field

import pandas as pd

from pla.evaluation.data import DevelopmentData, _development_results
from pla.evaluation.errors import FinalTestLockError, TemporalIntegrityError
from pla.evaluation.provenance import check_date

_TOKEN = object()


@dataclass(frozen=True, eq=False)
class History:
    """Matches before `as_of` and their results. Create with `history_before`."""

    as_of: dt.date
    _matches: pd.DataFrame = field(repr=False)
    _results: pd.DataFrame = field(repr=False)
    _token: InitVar[object] = None

    def __post_init__(self, _token: object) -> None:
        if _token is not _TOKEN:
            raise TypeError("create a History with history_before")
        check_date(self.as_of, "as_of", TemporalIntegrityError)
        if not all(d < self.as_of for d in self._matches["match_date"]):
            raise TemporalIntegrityError("history contains matches on or after as_of")
        if not set(self._results["match_id"]) <= set(self._matches["match_id"]):
            raise TemporalIntegrityError("history results must belong to history matches")

    def matches(self) -> pd.DataFrame:
        """A copy of the match metadata, sorted by match_date then match_id."""
        return self._matches.copy()

    def results(self) -> pd.DataFrame:
        """A copy of the results of those matches, in the same order."""
        return self._results.copy()


def history_before(data: DevelopmentData, as_of: dt.date) -> History:
    """Development matches with match_date < as_of, and their results (copies)."""
    if not isinstance(data, DevelopmentData):
        raise TypeError("data must be DevelopmentData")
    check_date(as_of, "as_of", TemporalIntegrityError)
    matches = data.matches()
    before = [d < as_of for d in matches["match_date"]]
    matches = matches.loc[before].reset_index(drop=True)
    results = _development_results(data)
    results = (
        matches[["match_id"]]
        .merge(results, on="match_id", how="inner", validate="1:1")
        .reset_index(drop=True)
    )
    if set(results["match_id"]) & data.locked_match_ids:  # cannot happen; checked defensively
        raise FinalTestLockError("history would contain final-test results")
    return History(as_of=as_of, _matches=matches, _results=results, _token=_TOKEN)
