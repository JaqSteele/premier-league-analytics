"""Over/under 2.5 goals: forecast table, scores and walk-forward driver (D-058, D-064).

A product of its own, kept apart from 1X2: other columns, another metrics version, another record
format. Neither side's validation accepts the other's tables. Over/under scores are never used to
choose a 1X2 model or configuration.

**Forecasts.** One row per match with both P(under 2.5) and P(over 2.5). Each must be finite,
greater than 0 and at most 1, and they must sum to 1 within 1e-12. Neither is reconstructed from
the other. No loss can therefore be infinite.

**Scores.** With o = 1 if at least 3 goals were scored and 0 otherwise:

- log loss: -ln(P(over)) if o = 1, -ln(P(under)) if o = 0 (natural log; lower is better);
- Brier score: (P(over) - o)^2, from 0 to 1 (lower is better). This is the one-sided binary form;
  the 1X2 Brier score sums over all outcomes, so the two are on different scales;
- description only: accuracy (1 if the likelier side happened, 1/2 for an exact tie), the average
  P(over) and the observed share of overs.

**Chronology.** As in the 1X2 driver: date by date, results strictly before the date, five target
fields, cutoff the day before. Outcomes are joined only after every forecast has been made, and
only validation seasons can be scored.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import math
from collections import Counter
from dataclasses import InitVar, dataclass, field

import numpy as np
import pandas as pd

from pla.evaluation.data import (
    DevelopmentData,
    EvaluationScope,
    _development_results,
    check_exact_coverage,
)
from pla.evaluation.errors import (
    AlignmentError,
    ForecastSchemaError,
    TemporalIntegrityError,
    WalkForwardError,
    with_ids,
)
from pla.evaluation.history import history_before
from pla.evaluation.metrics import mean_score
from pla.evaluation.outcomes import _fail, _real_array, _whole_number_array
from pla.evaluation.periods import check_scorable, result_access
from pla.evaluation.provenance import (
    RUN_ID_PATTERN,
    RunManifest,
    check_date,
    check_identifier,
    is_missing,
)
from pla.evaluation.targets import make_targets

PRODUCT = "over_under_2_5"
OVER_UNDER_METRICS_VERSION = "ou25-1"
DRIVER_VERSION = "ou25-1"
SUM_TOLERANCE = 1e-12
PROBABILITY_COLUMNS = ("p_under_2_5", "p_over_2_5")
FORECAST_COLUMNS = ("run_id", "match_id", *PROBABILITY_COLUMNS, "information_cutoff_date")
CONTENT_HEADER = "pla.over_under_2_5.content/1"

_TOKEN = object()


# --- Outcomes, probabilities and scores ------------------------------------------------------


def over_index(home_goals: object, away_goals: object) -> np.ndarray:
    """1 where at least 3 goals were scored, otherwise 0, as int64."""
    home = _whole_number_array(home_goals, "home_goals")
    away = _whole_number_array(away_goals, "away_goals")
    if home.shape != away.shape:
        raise _fail("home_goals/away_goals", "must have the same length")
    if (home < 0).any() or (away < 0).any():
        raise _fail("goals", "must be >= 0")
    return (home + away >= 3).astype(np.int64)


def validate_over_under(values: object) -> np.ndarray:
    """A new (n, 2) float64 array of P(under), P(over) that meets the forecast contract."""
    array = _real_array(values, "over/under probabilities", ndim=2)
    if array.shape[1] != 2:
        raise _fail("over/under probabilities", f"must have shape (n, 2), got {array.shape}")
    p = np.array(array, dtype=np.float64, copy=True)
    valid = (np.isfinite(p) & (p > 0) & (p <= 1)).all(axis=1)
    if not valid.all():
        raise _fail("over/under probabilities", "must be finite, > 0 and <= 1", ~valid)
    sums = np.abs(p.sum(axis=1) - 1) <= SUM_TOLERANCE
    if not sums.all():
        raise _fail("over/under probabilities", f"must sum to 1 within {SUM_TOLERANCE:g}", ~sums)
    return p


def over_under_scores(probs: object, over: object) -> dict[str, np.ndarray]:
    """Per-match log loss, Brier score and accuracy."""
    p, o = validate_over_under(probs), np.asarray(over)
    if o.shape != (len(p),) or o.dtype != np.int64 or not np.isin(o, (0, 1)).all():
        raise _fail("over", "must be one 0 or 1 per forecast (use over_index)")
    observed = p[np.arange(len(p)), o]
    accuracy = np.where(p[:, 0] == p[:, 1], 0.5, (observed == p.max(axis=1)).astype(np.float64))
    return {
        "log_loss": -np.log(observed) + 0.0,
        "brier": (p[:, 1] - o) ** 2,
        "accuracy": accuracy,
    }


def _summary(p: np.ndarray, o: np.ndarray, scores: dict[str, np.ndarray]) -> dict:
    return {
        "n": len(o),
        "n_over": int(o.sum()),
        **{name: mean_score(values) for name, values in scores.items()},
        "mean_p_over": mean_score(p[:, 1]),
        "observed_over_frequency": int(o.sum()) / len(o),
        "metrics_version": OVER_UNDER_METRICS_VERSION,
    }


# --- Forecast table --------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class OverUnderTable:
    """A validated over/under table. Create with `validate_over_under_table`."""

    run_id: str
    _frame: pd.DataFrame = field(repr=False)
    _token: InitVar[object] = None

    def __post_init__(self, _token: object) -> None:
        if _token is not _TOKEN:
            raise TypeError("create an OverUnderTable with validate_over_under_table")

    def frame(self) -> pd.DataFrame:
        """A copy, sorted by match_id."""
        return self._frame.copy()

    def __len__(self) -> int:
        return len(self._frame)


def validate_over_under_table(df: pd.DataFrame) -> OverUnderTable:
    if not isinstance(df, pd.DataFrame):
        raise ForecastSchemaError("over/under forecasts must be a pandas DataFrame")
    if list(df.columns) != list(FORECAST_COLUMNS):
        raise ForecastSchemaError(
            f"over/under columns must be exactly {list(FORECAST_COLUMNS)}, got {list(df.columns)}"
        )
    if df.empty:
        raise ForecastSchemaError("over/under table is empty")
    for column in FORECAST_COLUMNS:
        if any(is_missing(v) for v in df[column]):
            raise ForecastSchemaError(f"over/under column {column} has nulls")
    run_ids = {check_identifier(v, "run_id", ForecastSchemaError) for v in df["run_id"]}
    if len(run_ids) != 1 or not RUN_ID_PATTERN.fullmatch(min(run_ids)):
        raise ForecastSchemaError("an over/under table needs exactly one valid run_id")
    ids = [check_identifier(v, "match_id", ForecastSchemaError) for v in df["match_id"]]
    duplicates = {m for m, n in Counter(ids).items() if n > 1}
    if duplicates:
        raise ForecastSchemaError(with_ids("duplicate match_id in over/under table", duplicates))
    probs = validate_over_under(df[list(PROBABILITY_COLUMNS)].to_numpy())
    for value in df["information_cutoff_date"]:
        check_date(value, "information_cutoff_date", ForecastSchemaError)
    (run_id,) = run_ids
    frame = df.reset_index(drop=True).copy()
    frame[list(PROBABILITY_COLUMNS)] = probs
    frame = frame.sort_values("match_id").reset_index(drop=True)
    return OverUnderTable(run_id=run_id, _frame=frame, _token=_TOKEN)


def over_under_content_sha256(table: OverUnderTable) -> str:
    """SHA-256 of the forecasts without the run id, with both probabilities in exact form."""
    lines = [CONTENT_HEADER, "\t".join(FORECAST_COLUMNS[1:])]
    for match_id, under, over, cutoff in table.frame()[list(FORECAST_COLUMNS[1:])].itertuples(
        index=False, name=None
    ):
        lines.append(
            "\t".join([match_id, repr(float(under)), repr(float(over)), cutoff.isoformat()])
        )
    return hashlib.sha256(("\n".join(lines) + "\n").encode("utf-8")).hexdigest()


# --- Evaluation and driver -------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class OverUnderResult:
    """Scores of one over/under run. Create with `evaluate_over_under`."""

    table: OverUnderTable
    scope: EvaluationScope
    manifest: RunManifest
    dates: tuple[dt.date, ...]
    overall: dict
    by_season: dict[str, dict]
    _per_match: pd.DataFrame = field(repr=False)

    def per_match(self) -> pd.DataFrame:
        """A copy of the per-match scores, sorted by match_date then match_id."""
        return self._per_match.copy()

    def walk_forward(self) -> dict:
        return {
            **_driver_settings(),
            "n_dates": len(self.dates),
            "first_date": self.dates[0].isoformat(),
            "last_date": self.dates[-1].isoformat(),
        }


def _driver_settings() -> dict:
    return {
        "driver_version": DRIVER_VERSION,
        "cutoff_rule": "match_date_minus_1_day",
        "batching": "match_date",
    }


def evaluate_over_under(
    table: OverUnderTable, scope: EvaluationScope, data: DevelopmentData, manifest: RunManifest
) -> OverUnderResult:
    """Check coverage and cutoffs, then join the outcomes and score. Validation seasons only."""
    if not isinstance(table, OverUnderTable):
        raise TypeError("table must be an OverUnderTable (use validate_over_under_table)")
    check_scorable(scope, data)
    if not scope.data_snapshot_sha256 == manifest.data_snapshot_sha256 == data.snapshot_sha256:
        raise AlignmentError("scope, manifest and data have different snapshots")
    if manifest.run_id != table.run_id:
        raise AlignmentError("the manifest belongs to another run")
    if manifest.metrics_version != OVER_UNDER_METRICS_VERSION:
        raise AlignmentError("the manifest is not an over/under manifest")
    frame = table.frame()
    check_exact_coverage(frame["match_id"], scope.match_ids, "over/under forecasts", AlignmentError)
    frame = frame.merge(
        data.matches()[["match_id", "season", "match_date"]], on="match_id", validate="1:1"
    )
    wrong = [
        m
        for m, cutoff, day in zip(
            frame["match_id"], frame["information_cutoff_date"], frame["match_date"], strict=True
        )
        if cutoff != day - dt.timedelta(days=1)
    ]
    if wrong:
        raise TemporalIntegrityError(with_ids("the cutoff must be the day before the match", wrong))
    frame = frame.merge(_development_results(data), on="match_id", validate="1:1")
    frame = frame.sort_values(["match_date", "match_id"]).reset_index(drop=True)
    over = over_index(frame["home_goals"].to_numpy(), frame["away_goals"].to_numpy())
    probs = frame[list(PROBABILITY_COLUMNS)].to_numpy()
    scores = over_under_scores(probs, over)
    seasons = frame["season"].to_numpy()
    by_season = {}
    for season in sorted(set(seasons)):
        mask = seasons == season
        by_season[season] = _summary(
            probs[mask], over[mask], {k: v[mask] for k, v in scores.items()}
        )
    return OverUnderResult(
        table=table,
        scope=scope,
        manifest=manifest,
        dates=tuple(sorted(set(frame["match_date"]))),
        overall=_summary(probs, over, scores),
        by_season=by_season,
        _per_match=frame[["match_id", "season", "match_date"]].assign(over=over, **scores),
    )


def run_over_under(
    model: object,
    data: DevelopmentData,
    scope: EvaluationScope,
    *,
    run_id: str,
    git_commit: str | None = None,
    git_dirty: bool | None = None,
    created_at_utc: str | None = None,
) -> OverUnderResult:
    """Forecast every scope match date by date, then score. No retries and no partial results."""
    if getattr(model, "product", None) != PRODUCT:
        raise TypeError("model must be an over/under model (pla.models.over_under)")
    check_scorable(scope, data)
    if scope.data_snapshot_sha256 != data.snapshot_sha256:
        raise WalkForwardError("the scope was built from different data (snapshot hashes differ)")
    manifest = RunManifest.create(
        run_id=run_id,
        model_id=model.model_id,
        model_version=model.model_version,
        config={
            "product": PRODUCT,
            "data": {
                "result_seasons": list(data.seasons),
                "result_access": result_access(data.seasons),
            },
            "model": model.config(),
            "walk_forward": _driver_settings(),
        },
        data_snapshot_sha256=data.snapshot_sha256,
        git_commit=git_commit,
        git_dirty=git_dirty,
        created_at_utc=created_at_utc,
    )
    manifest = dataclasses.replace(manifest, metrics_version=OVER_UNDER_METRICS_VERSION)
    fixtures = data.matches().set_index("match_id").loc[list(scope.match_ids)]
    rows = []
    for as_of in sorted(set(fixtures["match_date"])):
        ids = list(fixtures.index[fixtures["match_date"] == as_of])
        history, targets = history_before(data, as_of), make_targets(data, ids, as_of)
        try:
            probs = validate_over_under(model.predict(history, targets))
        except Exception as exc:
            raise WalkForwardError(
                f"model {model.model_id!r} failed on {as_of}: {type(exc).__name__}: {exc}"
            ) from exc
        if len(probs) != len(targets):
            raise WalkForwardError(f"model {model.model_id!r}: wrong number of rows on {as_of}")
        cutoff = as_of - dt.timedelta(days=1)
        rows += [
            (run_id, match_id, float(under), float(over), cutoff)
            for match_id, (under, over) in zip(targets.match_ids, probs, strict=True)
        ]
    frame = pd.DataFrame(rows, columns=list(FORECAST_COLUMNS)).astype(
        {"information_cutoff_date": object}
    )
    return evaluate_over_under(validate_over_under_table(frame), scope, data, manifest)


def paired_differences(a: OverUnderResult, b: OverUnderResult) -> dict:
    """Mean A - B differences, overall and by season. Description only: no interval, no verdict."""
    if (a.scope.scope_sha256, a.scope.data_snapshot_sha256) != (
        b.scope.scope_sha256,
        b.scope.data_snapshot_sha256,
    ):
        raise AlignmentError("the runs cover different matches or data")
    joined = a.per_match().merge(b.per_match(), on="match_id", suffixes=("_a", "_b"))
    out = {}
    for name in ("log_loss", "brier"):
        difference = (joined[f"{name}_a"] - joined[f"{name}_b"]).to_numpy()
        out[name] = {
            "overall": math.fsum(difference.tolist()) / len(difference),
            "by_season": {
                s: mean_score(difference[(joined["season_a"] == s).to_numpy()])
                for s in a.scope.seasons
            },
        }
    return out
