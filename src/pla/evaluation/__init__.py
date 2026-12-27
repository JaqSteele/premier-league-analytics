"""Forecast evaluation: 1X2 metrics (M2.1) and the evaluation framework (M2.2).

The metric functions (`metrics.py`, `outcomes.py`) convert their inputs to NumPy arrays; they
never load files or use pandas. The framework (`data.py`, `forecasts.py`, `alignment.py`,
`history.py`, `evaluate.py`, `compare.py`, `uncertainty.py`, `provenance.py`) validates forecasts against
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
    HoldoutLockError,
    ProvenanceError,
    ScopeError,
    TemporalIntegrityError,
    WalkForwardError,
)
from pla.evaluation.evaluate import EvaluationResult, evaluate
from pla.evaluation.forecasts import (
    FORECAST_COLUMNS,
    ForecastTable,
    forecast_content_sha256,
    validate_forecast_table,
)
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
from pla.evaluation.periods import (
    BURN_IN_SEASONS,
    HOLDOUT_SEASONS,
    VALIDATION_SEASONS,
    check_scorable,
    season_role,
)
from pla.evaluation.provenance import (
    HASH_SCHEME,
    RunManifest,
    canonical_json,
    config_sha256,
    data_snapshot_sha256,
    scope_sha256,
)
from pla.evaluation.targets import TARGET_COLUMNS, Targets, make_targets
from pla.evaluation.uncertainty import (
    BlockBootstrapInterval,
    ComparisonIntervals,
    LagAutocorrelation,
    SeasonTInterval,
    block_bootstrap_interval,
    classify,
    comparison_autocorrelation,
    comparison_intervals,
    season_t_interval,
    week_autocorrelation,
)
from pla.evaluation.walk_forward import WalkForwardRun, run_walk_forward

__all__ = [
    "AWAY",
    "BURN_IN_SEASONS",
    "DRAW",
    "FINAL_TEST_SEASONS",
    "FORECAST_COLUMNS",
    "HASH_SCHEME",
    "HOLDOUT_SEASONS",
    "HOME",
    "METRICS_VERSION",
    "OUTCOMES",
    "SUM_TOL",
    "TARGET_COLUMNS",
    "VALIDATION_SEASONS",
    "AlignedForecasts",
    "AlignmentError",
    "BlockBootstrapInterval",
    "Comparison",
    "ComparisonError",
    "ComparisonIntervals",
    "DataContractError",
    "DevelopmentData",
    "EvaluationInputError",
    "EvaluationResult",
    "EvaluationScope",
    "FinalTestLockError",
    "ForecastSchemaError",
    "ForecastTable",
    "History",
    "HoldoutLockError",
    "LagAutocorrelation",
    "MetricComparison",
    "ProvenanceError",
    "RunManifest",
    "ScopeError",
    "SeasonTInterval",
    "Targets",
    "TemporalIntegrityError",
    "WalkForwardError",
    "WalkForwardRun",
    "accuracy_per_match",
    "align",
    "as_outcome_index",
    "block_bootstrap_interval",
    "brier_per_match",
    "build_scope",
    "canonical_json",
    "check_scorable",
    "classify",
    "compare",
    "comparison_autocorrelation",
    "comparison_intervals",
    "config_sha256",
    "data_snapshot_sha256",
    "development_data_from_frames",
    "evaluate",
    "forecast_content_sha256",
    "history_before",
    "load_development_data",
    "log_loss_per_match",
    "make_targets",
    "mean_score",
    "outcome_index",
    "rps_per_match",
    "run_walk_forward",
    "scope_sha256",
    "score_summary",
    "season_role",
    "season_t_interval",
    "validate_forecast_table",
    "validate_forecasts",
    "week_autocorrelation",
]
