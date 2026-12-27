"""The forecast table format (decision D-026).

A forecast table has exactly the columns in `FORECAST_COLUMNS`: one run, one row per match, the
three 1X2 probabilities in the order home win, draw, away win, and the last match date whose
results the model was allowed to use. Match dates, seasons and teams are never taken from the
forecast; they come from the processed `match` table.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import InitVar, dataclass, field

import numpy as np
import pandas as pd

from pla.evaluation.errors import ForecastSchemaError, with_ids
from pla.evaluation.metrics import validate_forecasts
from pla.evaluation.provenance import RUN_ID_PATTERN, check_date, check_identifier, is_missing

PROBABILITY_COLUMNS: tuple[str, ...] = ("p_home", "p_draw", "p_away")
FORECAST_COLUMNS: tuple[str, ...] = (
    "run_id",
    "match_id",
    *PROBABILITY_COLUMNS,
    "information_cutoff_date",
)

CONTENT_HEADER = "pla.forecast.content/1"

_TOKEN = object()


@dataclass(frozen=True, eq=False)
class ForecastTable:
    """A validated forecast table. Create with `validate_forecast_table`."""

    run_id: str
    _frame: pd.DataFrame = field(repr=False)
    _token: InitVar[object] = None

    def __post_init__(self, _token: object) -> None:
        if _token is not _TOKEN:
            raise TypeError("create a ForecastTable with validate_forecast_table")
        check_identifier(self.run_id, "run_id", ForecastSchemaError)
        if not RUN_ID_PATTERN.fullmatch(self.run_id):
            raise ForecastSchemaError(
                f"run_id must match {RUN_ID_PATTERN.pattern}: {self.run_id!r}"
            )
        if list(self._frame.columns) != list(FORECAST_COLUMNS):
            raise ForecastSchemaError("forecast frame columns are not the forecast format")
        if set(self._frame["run_id"]) != {self.run_id}:
            raise ForecastSchemaError("forecast rows do not all carry the table's run_id")
        if self._frame["match_id"].duplicated().any():
            raise ForecastSchemaError("duplicate match_id in forecast table")

    def frame(self) -> pd.DataFrame:
        """A copy of the validated table (probabilities as float64)."""
        return self._frame.copy()

    def __len__(self) -> int:
        return len(self._frame)


def validate_forecast_table(df: pd.DataFrame) -> ForecastTable:
    """Validate a forecast table and return an immutable, normalised copy.

    Probabilities are checked with M2.1's `validate_forecasts` (with a placeholder outcome array,
    since outcomes are not known here), so the M2.1 probability rules apply unchanged.
    """
    if not isinstance(df, pd.DataFrame):
        raise ForecastSchemaError(f"forecasts must be a pandas DataFrame, got {type(df).__name__}")
    columns = list(df.columns)
    missing = [c for c in FORECAST_COLUMNS if c not in columns]
    extra = [c for c in columns if c not in FORECAST_COLUMNS]
    if missing or extra or len(columns) != len(set(columns)):
        raise ForecastSchemaError(
            f"forecast columns must be exactly {list(FORECAST_COLUMNS)}: "
            f"missing {missing}, unexpected {extra}"
        )
    if df.empty:
        raise ForecastSchemaError("forecast table is empty")
    labels = [str(m) for m in df["match_id"]]
    for column in FORECAST_COLUMNS:
        nulls = [is_missing(v) for v in df[column]]
        if any(nulls):
            rows = [
                f"row {i} ({label})" for i, (label, bad) in enumerate(zip(labels, nulls)) if bad
            ]
            raise ForecastSchemaError(with_ids(f"forecast column {column} has nulls", rows))
    run_ids = {check_identifier(v, "run_id", ForecastSchemaError) for v in df["run_id"]}
    if len(run_ids) != 1:
        raise ForecastSchemaError(
            with_ids("a forecast table must contain exactly one run_id", run_ids)
        )
    (run_id,) = run_ids
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise ForecastSchemaError(f"run_id must match {RUN_ID_PATTERN.pattern}: {run_id!r}")
    match_ids = [check_identifier(v, "match_id", ForecastSchemaError) for v in df["match_id"]]
    duplicates = {m for m, n in Counter(match_ids).items() if n > 1}
    if duplicates:
        raise ForecastSchemaError(with_ids("duplicate match_id in forecast table", duplicates))
    probs, _ = validate_forecasts(
        df[list(PROBABILITY_COLUMNS)].to_numpy(), np.zeros(len(df), dtype=np.int64)
    )
    cutoffs = [
        check_date(v, f"information_cutoff_date of {m}", ForecastSchemaError)
        for m, v in zip(match_ids, df["information_cutoff_date"], strict=True)
    ]
    frame = pd.DataFrame(
        {
            "run_id": pd.Series([run_id] * len(df), dtype=object),
            "match_id": pd.Series(match_ids, dtype=object),
            "p_home": probs[:, 0],
            "p_draw": probs[:, 1],
            "p_away": probs[:, 2],
            "information_cutoff_date": pd.Series(cutoffs, dtype=object),
        }
    )
    return ForecastTable(run_id=run_id, _frame=frame, _token=_TOKEN)


def forecast_content_sha256(table: ForecastTable) -> str:
    """SHA-256 of the forecasts themselves, leaving out the run id (decision D-045).

    Two runs with identical forecasts have the same hash. Text: the line `pla.forecast.content/1`,
    the column names, then one line per match sorted by match_id: match_id, the three
    probabilities in Python's shortest exact form and the cutoff date. Fields are separated by
    TAB and every line ends with LF.
    """
    if not isinstance(table, ForecastTable):
        raise TypeError("table must be a ForecastTable (use validate_forecast_table)")
    columns = [c for c in FORECAST_COLUMNS if c != "run_id"]
    lines = [CONTENT_HEADER, "\t".join(columns)]
    frame = table.frame().sort_values("match_id")
    for match_id, home, draw, away, cutoff in frame[columns].itertuples(index=False, name=None):
        # Adding 0.0 turns -0.0 into 0.0, which is the same probability.
        probabilities = [repr(float(p) + 0.0) for p in (home, draw, away)]
        lines.append("\t".join([match_id, *probabilities, cutoff.isoformat()]))
    return hashlib.sha256(("\n".join(lines) + "\n").encode("utf-8")).hexdigest()
