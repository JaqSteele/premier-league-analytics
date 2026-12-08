"""The fixture information a forecasting model may see (decision D-033).

A model receives only `History` (results before the forecast date) and `Targets`: for each match
to forecast, `match_id`, `season`, `match_date`, `home_team_id` and `away_team_id`. It never
receives scores, `status` (which shows whether a match was played) or any other post-match
field. All targets in one `Targets` share the same date, `as_of`, which is also the `as_of` of
the accompanying `History`.

Known limitation: `match_date` is the date the match was actually played (after any
rescheduling), as everywhere in the dataset (D-021); a model therefore knows the date the
fixture took place, but nothing about how it ended.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter
from collections.abc import Iterable
from dataclasses import InitVar, dataclass, field

import pandas as pd

from pla.evaluation.data import DevelopmentData
from pla.evaluation.errors import (
    AlignmentError,
    FinalTestLockError,
    TemporalIntegrityError,
    with_ids,
)
from pla.evaluation.provenance import check_date, check_identifier

TARGET_COLUMNS: tuple[str, ...] = (
    "match_id",
    "season",
    "match_date",
    "home_team_id",
    "away_team_id",
)

_TOKEN = object()


@dataclass(frozen=True, eq=False)
class Targets:
    """Matches to forecast on one date, with pre-match fields only. Create with `make_targets`."""

    as_of: dt.date
    _frame: pd.DataFrame = field(repr=False)
    _token: InitVar[object] = None

    def __post_init__(self, _token: object) -> None:
        if _token is not _TOKEN:
            raise TypeError("create Targets with make_targets")
        check_date(self.as_of, "as_of", TemporalIntegrityError)
        if list(self._frame.columns) != list(TARGET_COLUMNS):
            raise AlignmentError(f"targets must have exactly the columns {list(TARGET_COLUMNS)}")
        if self._frame.empty:
            raise AlignmentError("targets must not be empty")
        if self._frame["match_id"].duplicated().any():
            raise AlignmentError("duplicate match_id in targets")
        if any(d != self.as_of for d in self._frame["match_date"]):
            raise TemporalIntegrityError("every target must be dated as_of")

    def frame(self) -> pd.DataFrame:
        """A copy of the targets (exactly `TARGET_COLUMNS`), sorted by match_id."""
        return self._frame.copy()

    @property
    def match_ids(self) -> tuple[str, ...]:
        return tuple(self._frame["match_id"])

    def __len__(self) -> int:
        return len(self._frame)


def make_targets(data: DevelopmentData, match_ids: Iterable[str], as_of: dt.date) -> Targets:
    """Targets for the given development matches, all of which must be dated `as_of`."""
    if not isinstance(data, DevelopmentData):
        raise TypeError("data must be DevelopmentData")
    check_date(as_of, "as_of", TemporalIntegrityError)
    if isinstance(match_ids, (str, bytes)):
        raise AlignmentError("match_ids must be a collection of strings")
    ids = [check_identifier(m, "target match_id", AlignmentError) for m in match_ids]
    if not ids:
        raise AlignmentError("targets must not be empty")
    duplicates = {m for m, n in Counter(ids).items() if n > 1}
    if duplicates:
        raise AlignmentError(with_ids("duplicate target match_ids", duplicates))
    locked = set(ids) & data.locked_match_ids
    if locked:
        raise FinalTestLockError(with_ids("final-test matches cannot be forecast", locked))
    fixtures = data.matches().set_index("match_id")
    unknown = set(ids) - set(fixtures.index)
    if unknown:
        raise AlignmentError(with_ids("targets for unknown matches", unknown))
    frame = fixtures.loc[sorted(ids), list(TARGET_COLUMNS[1:])].reset_index()
    wrong_date = frame.loc[[d != as_of for d in frame["match_date"]], "match_id"]
    if not wrong_date.empty:
        raise TemporalIntegrityError(with_ids(f"targets not dated {as_of.isoformat()}", wrong_date))
    return Targets(as_of=as_of, _frame=frame.loc[:, list(TARGET_COLUMNS)], _token=_TOKEN)
