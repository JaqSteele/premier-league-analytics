"""Forecast evaluation: 1X2 metrics (M2.1) and the evaluation framework (M2.2).

The metric functions (`metrics.py`, `outcomes.py`) convert their inputs to NumPy arrays; they
never load files or use pandas. The framework (`data.py`, `forecasts.py`, `alignment.py`,
`history.py`, `evaluate.py`, `compare.py`, `provenance.py`) validates forecasts against
development data and scores them with those metrics. See docs/evaluation.md.
"""

from pla.evaluation.alignment import AlignedForecasts, align
from pla.evaluation.compare import Comparison, MetricComparison, compare
from pla.evaluation.data import (
    FINAL_TEST_SEASONS,
    DevelopmentData,
    EvaluationScope,
    build_scope,
    development_data_from_frames,
    load_development_data,
)
from pla.evaluation.errors import (
    AlignmentError,
    ComparisonError,
    DataContractError,
    EvaluationInputError,
    FinalTestLockError,
    ForecastSchemaError,
    ProvenanceError,
    ScopeError,
    TemporalIntegrityError,
)
from pla.evaluation.evaluate import EvaluationResult, evaluate
from pla.evaluation.forecasts import FORECAST_COLUMNS, ForecastTable, validate_forecast_table
from pla.evaluation.history import History, history_before
from pla.evaluation.metrics import (
    METRICS_VERSION,
    SUM_TOL,
    accuracy_per_match,
    brier_per_match,
    log_loss_per_match,
    mean_score,
    rps_per_match,
    score_summary,
    validate_forecasts,
)
from pla.evaluation.outcomes import AWAY, DRAW, HOME, OUTCOMES, as_outcome_index, outcome_index
from pla.evaluation.provenance import (
    HASH_SCHEME,
    RunManifest,
    canonical_json,
    config_sha256,
    data_snapshot_sha256,
    scope_sha256,
)

__all__ = [
    "AWAY",
    "DRAW",
    "FINAL_TEST_SEASONS",
    "FORECAST_COLUMNS",
    "HASH_SCHEME",
    "HOME",
    "METRICS_VERSION",
    "OUTCOMES",
    "SUM_TOL",
    "AlignedForecasts",
    "AlignmentError",
    "Comparison",
    "ComparisonError",
    "DataContractError",
    "DevelopmentData",
    "EvaluationInputError",
    "EvaluationResult",
    "EvaluationScope",
    "FinalTestLockError",
    "ForecastSchemaError",
    "ForecastTable",
    "History",
    "MetricComparison",
    "ProvenanceError",
    "RunManifest",
    "ScopeError",
    "TemporalIntegrityError",
    "accuracy_per_match",
    "align",
    "as_outcome_index",
    "brier_per_match",
    "build_scope",
    "canonical_json",
    "compare",
    "config_sha256",
    "data_snapshot_sha256",
    "development_data_from_frames",
    "evaluate",
    "history_before",
    "load_development_data",
    "log_loss_per_match",
    "mean_score",
    "outcome_index",
    "rps_per_match",
    "scope_sha256",
    "score_summary",
    "validate_forecast_table",
    "validate_forecasts",
]
