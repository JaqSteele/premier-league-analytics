"""Forecast evaluation (M2.1): 1X2 outcome encoding and scoring metrics.

The metric functions convert their inputs to NumPy arrays; they never load files or use pandas.
"""

from pla.evaluation.errors import EvaluationInputError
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

__all__ = [
    "AWAY",
    "DRAW",
    "HOME",
    "METRICS_VERSION",
    "OUTCOMES",
    "SUM_TOL",
    "EvaluationInputError",
    "accuracy_per_match",
    "as_outcome_index",
    "brier_per_match",
    "log_loss_per_match",
    "mean_score",
    "outcome_index",
    "rps_per_match",
    "score_summary",
    "validate_forecasts",
]
