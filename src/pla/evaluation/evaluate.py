"""Scoring aligned forecasts with the M2.1 metrics (decisions D-001, D-031).

Outcomes are joined from development results only here, after alignment, so forecasting code
never needs results for the matches it forecasts. Every score comes from the M2.1 per-match
functions; summaries come from `score_summary`, for the whole scope and for each season.
"""

from __future__ import annotations

import math
from dataclasses import InitVar, dataclass, field

import pandas as pd

from pla.evaluation.alignment import AlignedForecasts
from pla.evaluation.data import (
    DevelopmentData,
    EvaluationScope,
    _development_results,
    check_exact_coverage,
)
from pla.evaluation.errors import AlignmentError, ProvenanceError, with_ids
from pla.evaluation.forecasts import PROBABILITY_COLUMNS
from pla.evaluation.metrics import (
    METRICS_VERSION,
    accuracy_per_match,
    brier_per_match,
    log_loss_per_match,
    rps_per_match,
    score_summary,
)
from pla.evaluation.outcomes import outcome_index
from pla.evaluation.provenance import (
    RUN_ID_PATTERN,
    RunManifest,
    canonical_json,
    encode_record_value,
)

RECORD_FORMAT = "pla.evaluation.record/1"
PER_MATCH_COLUMNS: tuple[str, ...] = (
    "match_id",
    "season",
    "match_date",
    "outcome",
    "log_loss",
    "rps",
    "brier",
    "accuracy",
)

_TOKEN = object()


@dataclass(frozen=True, eq=False)
class EvaluationResult:
    """Per-match scores and summaries for one run on one scope. Create with `evaluate`."""

    run_id: str
    scope: EvaluationScope
    metrics_version: str
    manifest: RunManifest | None
    _per_match: pd.DataFrame = field(repr=False)
    _overall: dict = field(repr=False)
    _by_season: dict = field(repr=False)
    _infinite_ids: tuple[str, ...] = field(repr=False)
    _token: InitVar[object] = None

    def __post_init__(self, _token: object) -> None:
        if _token is not _TOKEN:
            raise TypeError("create an EvaluationResult with evaluate")
        if not isinstance(self.run_id, str) or not RUN_ID_PATTERN.fullmatch(self.run_id):
            raise AlignmentError(f"run_id must match {RUN_ID_PATTERN.pattern}: {self.run_id!r}")
        if not isinstance(self.scope, EvaluationScope):
            raise AlignmentError("scope must be an EvaluationScope")
        check_exact_coverage(
            self._per_match["match_id"], self.scope.match_ids, "per-match results", AlignmentError
        )
        if self._overall.get("n") != len(self.scope.match_ids):
            raise AlignmentError("the overall summary does not cover the scope")

    @property
    def data_snapshot_sha256(self) -> str:
        return self.scope.data_snapshot_sha256

    def per_match(self) -> pd.DataFrame:
        """A copy of the per-match scores, sorted by match_date then match_id."""
        return self._per_match.copy()

    @property
    def overall(self) -> dict:
        return dict(self._overall)

    @property
    def by_season(self) -> dict[str, dict]:
        return {season: dict(summary) for season, summary in self._by_season.items()}

    @property
    def infinite_log_loss_match_ids(self) -> tuple[str, ...]:
        return self._infinite_ids

    def to_record(self) -> dict:
        """A JSON-ready summary record (no per-match rows). +inf is written as "+inf"."""
        record = {
            "record_format": RECORD_FORMAT,
            "run_id": self.run_id,
            "manifest": None if self.manifest is None else self.manifest.to_dict(),
            "scope": {
                "seasons": list(self.scope.seasons),
                "n_matches": len(self.scope.match_ids),
                "scope_sha256": self.scope.scope_sha256,
            },
            "data_snapshot_sha256": self.data_snapshot_sha256,
            "metrics_version": self.metrics_version,
            "overall": encode_record_value(self.overall),
            "by_season": encode_record_value(self.by_season),
            "infinite_log_loss_match_ids": list(self._infinite_ids),
        }
        canonical_json(record)  # raises ProvenanceError if anything is not strictly JSON
        return record


def evaluate(
    aligned: AlignedForecasts, data: DevelopmentData, *, manifest: RunManifest | None = None
) -> EvaluationResult:
    """Score aligned forecasts against development results."""
    if not isinstance(aligned, AlignedForecasts):
        raise TypeError("aligned must be AlignedForecasts (use align)")
    if not isinstance(data, DevelopmentData):
        raise TypeError("data must be DevelopmentData")
    if aligned.scope.data_snapshot_sha256 != data.snapshot_sha256:
        raise AlignmentError(
            "forecasts were aligned against different data (snapshot hashes differ)"
        )
    if manifest is not None:
        if not isinstance(manifest, RunManifest):
            raise TypeError("manifest must be a RunManifest")
        if manifest.run_id != aligned.run_id:
            raise ProvenanceError(
                f"manifest run_id {manifest.run_id!r} does not match the forecasts' {aligned.run_id!r}"
            )
        if manifest.data_snapshot_sha256 != data.snapshot_sha256:
            raise ProvenanceError("manifest data_snapshot_sha256 does not match the data")
        if manifest.metrics_version != METRICS_VERSION:
            raise ProvenanceError(
                f"manifest metrics_version {manifest.metrics_version!r} is not {METRICS_VERSION!r}"
            )

    aligned_frame = aligned.frame()
    # Checked here as well as in align/AlignedForecasts, so a corrupted or forged object cannot
    # produce per-match rows or records that contradict the scope.
    check_exact_coverage(
        aligned_frame["match_id"], aligned.scope.match_ids, "aligned forecasts", AlignmentError
    )
    frame = aligned_frame.merge(
        _development_results(data), on="match_id", how="left", validate="1:1"
    )
    no_result = frame.loc[frame["home_goals"].isna(), "match_id"]
    if not no_result.empty:  # cannot happen for a scope built by build_scope; checked anyway
        raise AlignmentError(with_ids("scope matches without results", no_result))
    outcomes = outcome_index(frame["home_goals"].to_numpy(), frame["away_goals"].to_numpy())
    probs = frame[list(PROBABILITY_COLUMNS)].to_numpy()
    per_match = pd.DataFrame(
        {
            "match_id": frame["match_id"],
            "season": frame["season"],
            "match_date": frame["match_date"],
            "outcome": outcomes,
            "log_loss": log_loss_per_match(probs, outcomes),
            "rps": rps_per_match(probs, outcomes),
            "brier": brier_per_match(probs, outcomes),
            "accuracy": accuracy_per_match(probs, outcomes),
        }
    )
    by_season = {}
    for season in sorted(set(per_match["season"])):
        mask = (per_match["season"] == season).to_numpy()
        by_season[season] = score_summary(probs[mask], outcomes[mask])
    infinite = tuple(sorted(per_match.loc[per_match["log_loss"] == math.inf, "match_id"]))
    return EvaluationResult(
        run_id=aligned.run_id,
        scope=aligned.scope,
        metrics_version=METRICS_VERSION,
        manifest=manifest,
        _per_match=per_match,
        _overall=score_summary(probs, outcomes),
        _by_season=by_season,
        _infinite_ids=infinite,
        _token=_TOKEN,
    )
