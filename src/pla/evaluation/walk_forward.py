"""Chronological walk-forward driver (decisions D-023, D-032, D-033).

For every match date D in the scope, in ascending order:

1. `history_before(data, D)`: development matches dated strictly before D and their results;
2. `make_targets(data, matches on D, D)`: the five pre-match fields of D's matches;
3. `forecaster.predict(history, targets)`: probabilities for all of D's matches together;
4. each forecast gets `information_cutoff_date = D - 1 day`, set here, never by the model. This
   is the latest date whose results were permitted, not the latest date actually present in the
   history, so it is defined for an empty history and never implies same-day results.

The collected forecasts then go through the M2.2 framework unchanged: `validate_forecast_table`,
`align` (coverage, final-test lock, cutoff check), a `RunManifest`, and `evaluate`.

This driver scores only validation seasons, as enforced by `check_scorable`: the burn-in season
is history only, and the driver has no option to score the selection holdout. M2.2's general
`evaluate` function does not apply season-role restrictions. A model that fails or returns invalid probabilities stops the whole run with a
`WalkForwardError`; there are no retries, fallbacks or partial results.

`forecast_by_date` is steps 1 to 4 alone. The holdout procedure (D-060, `pla.experiments.holdout`)
uses it, because it must not score anything before every finalist's forecasts exist.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import InitVar, dataclass

import numpy as np
import pandas as pd

from pla.evaluation.alignment import align
from pla.evaluation.data import DevelopmentData, EvaluationScope
from pla.evaluation.errors import EvaluationInputError, ProvenanceError, WalkForwardError
from pla.evaluation.evaluate import EvaluationResult, evaluate
from pla.evaluation.forecasts import PROBABILITY_COLUMNS, ForecastTable, validate_forecast_table
from pla.evaluation.history import history_before
from pla.evaluation.metrics import validate_forecasts
from pla.evaluation.periods import check_scorable, result_access
from pla.evaluation.provenance import RUN_ID_PATTERN, RunManifest, canonical_json, check_identifier
from pla.evaluation.targets import make_targets

DRIVER_VERSION = "1"
CUTOFF_RULE = "match_date_minus_1_day"
BATCHING = "match_date"

_TOKEN = object()


@dataclass(frozen=True, eq=False)
class WalkForwardRun:
    """A completed walk-forward run. Create with `run_walk_forward`."""

    manifest: RunManifest
    forecasts: ForecastTable
    result: EvaluationResult
    dates: tuple[dt.date, ...]
    _token: InitVar[object] = None

    def __post_init__(self, _token: object) -> None:
        if _token is not _TOKEN:
            raise TypeError("create a WalkForwardRun with run_walk_forward")
        if not (self.manifest.run_id == self.forecasts.run_id == self.result.run_id):
            raise WalkForwardError("manifest, forecasts and result disagree on run_id")
        if self.result.manifest is not self.manifest:
            raise WalkForwardError("the result was not evaluated with this manifest")
        if not self.dates or list(self.dates) != sorted(set(self.dates)):
            raise WalkForwardError("dates must be non-empty, ascending and unique")

    @property
    def n_dates(self) -> int:
        return len(self.dates)

    def summary(self) -> dict:
        """Driver settings for run records."""
        return {
            "driver_version": DRIVER_VERSION,
            "cutoff_rule": CUTOFF_RULE,
            "batching": BATCHING,
            "n_dates": self.n_dates,
            "first_date": self.dates[0].isoformat(),
            "last_date": self.dates[-1].isoformat(),
        }


def run_configuration(forecaster: object, data: DevelopmentData) -> dict:
    """The configuration recorded (and hashed) in the run manifest.

    `data` records which seasons' results were loaded and whether they were limited to burn-in
    and validation (D-036), so runs on differently scoped data cannot be confused.
    """
    return {
        "data": {
            "result_seasons": list(data.seasons),
            "result_access": result_access(data.seasons),
        },
        "model": forecaster.config(),
        "walk_forward": {
            "driver_version": DRIVER_VERSION,
            "cutoff_rule": CUTOFF_RULE,
            "batching": BATCHING,
        },
    }


def _model_identity(forecaster: object, data: DevelopmentData) -> tuple[str, str, dict]:
    for name in ("model_id", "model_version", "config", "predict"):
        if not hasattr(forecaster, name):
            raise TypeError(f"forecaster has no {name!r}; see pla.models.base.Forecaster")
    model_id = check_identifier(forecaster.model_id, "model_id", WalkForwardError)
    model_version = check_identifier(forecaster.model_version, "model_version", WalkForwardError)
    config = run_configuration(forecaster, data)
    try:
        canonical_json(config)
    except ProvenanceError as exc:
        raise WalkForwardError(f"model {model_id!r} has an invalid configuration: {exc}") from None
    return model_id, model_version, config


def forecast_by_date(
    forecaster: object, data: DevelopmentData, scope: EvaluationScope, run_id: str
) -> tuple[ForecastTable, tuple[dt.date, ...]]:
    """(forecasts, forecast dates) for every scope match, date by date. Nothing is scored.

    This applies no season roles: the callers decide which seasons may be forecast.
    """
    model_id = forecaster.model_id
    fixtures = data.matches().set_index("match_id").loc[list(scope.match_ids)]
    by_date: dict[dt.date, list[str]] = {}
    for match_id, match_date in zip(fixtures.index, fixtures["match_date"], strict=True):
        by_date.setdefault(match_date, []).append(match_id)

    rows = []
    for as_of in sorted(by_date):
        history = history_before(data, as_of)
        targets = make_targets(data, by_date[as_of], as_of)
        if history.as_of != as_of or any(d >= as_of for d in history.matches()["match_date"]):
            raise WalkForwardError(f"history for {as_of} is not strictly before it")
        try:
            output = forecaster.predict(history, targets)
        except Exception as exc:
            raise WalkForwardError(
                f"model {model_id!r} failed on {as_of.isoformat()}: {type(exc).__name__}: {exc}"
            ) from exc
        # The raw output goes straight to M2.1's validation, which rejects booleans, strings,
        # object arrays and wrong shapes; nothing is converted to float beforehand.
        try:
            probs, _ = validate_forecasts(output, np.zeros(len(targets), dtype=np.int64))
        except EvaluationInputError as exc:
            raise WalkForwardError(
                f"model {model_id!r} returned invalid output on {as_of.isoformat()} "
                f"(expected ({len(targets)}, 3) probabilities): {exc}"
            ) from None
        cutoff = as_of - dt.timedelta(days=1)
        for match_id, (p_home, p_draw, p_away) in zip(targets.match_ids, probs, strict=True):
            rows.append((run_id, match_id, p_home, p_draw, p_away, cutoff))

    table = validate_forecast_table(
        pd.DataFrame(
            rows,
            columns=["run_id", "match_id", *PROBABILITY_COLUMNS, "information_cutoff_date"],
        ).astype({"information_cutoff_date": object})
    )
    return table, tuple(sorted(by_date))


def run_walk_forward(
    forecaster: object,
    data: DevelopmentData,
    scope: EvaluationScope,
    *,
    run_id: str,
    git_commit: str | None = None,
    git_dirty: bool | None = None,
    created_at_utc: str | None = None,
) -> WalkForwardRun:
    """Forecast every scope match chronologically, date by date, and evaluate the forecasts."""
    if not isinstance(data, DevelopmentData):
        raise TypeError("data must be DevelopmentData")
    if not isinstance(scope, EvaluationScope):
        raise TypeError("scope must be an EvaluationScope (use build_scope)")
    if not isinstance(run_id, str) or not RUN_ID_PATTERN.fullmatch(run_id):
        raise WalkForwardError(f"run_id must match {RUN_ID_PATTERN.pattern}: {run_id!r}")
    if scope.data_snapshot_sha256 != data.snapshot_sha256:
        raise WalkForwardError("the scope was built from different data (snapshot hashes differ)")
    check_scorable(scope, data)
    model_id, model_version, config = _model_identity(forecaster, data)

    table, dates = forecast_by_date(forecaster, data, scope, run_id)
    aligned = align(table, scope, data)
    manifest = RunManifest.create(
        run_id=run_id,
        model_id=model_id,
        model_version=model_version,
        config=config,
        data_snapshot_sha256=data.snapshot_sha256,
        git_commit=git_commit,
        git_dirty=git_dirty,
        created_at_utc=created_at_utc,
    )
    result = evaluate(aligned, data, manifest=manifest)
    return WalkForwardRun(
        manifest=manifest,
        forecasts=table,
        result=result,
        dates=dates,
        _token=_TOKEN,
    )
