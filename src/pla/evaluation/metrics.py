"""1X2 forecast metrics (D-001). Definitions and conventions: docs/metrics.md.

Log loss is the single primary metric and the only one used to select models and
hyperparameters. RPS, Brier score and accuracy are secondary and never used for selection.

Probabilities are an (n, 3) array in the order home win, draw, away win; outcomes are indices
0 (H), 1 (D), 2 (A). Every per-match function validates its inputs, computes in float64 on a
copy, never modifies its inputs and returns a new (n,) float64 array. Aggregates are arithmetic
means of per-match scores (`mean_score`). Probabilities are never clipped or renormalised.
"""

from __future__ import annotations

import math

import numpy as np

from pla.evaluation.outcomes import _fail, _real_array, as_outcome_index

METRICS_VERSION = "1"
"""Increase whenever a metric definition, tolerance or validation rule changes."""

SUM_TOL = 1e-9
"""Maximum absolute difference between a probability row's sum and 1."""


def _probabilities(probs: object) -> np.ndarray:
    array = _real_array(probs, "probs", ndim=2)
    if array.shape[1] != 3:
        raise _fail("probs", f"must have shape (n, 3) (H, D, A), got {array.shape}")
    p = np.array(array, dtype=np.float64, copy=True)
    finite = np.isfinite(p).all(axis=1)
    if not finite.all():
        raise _fail("probs", "probabilities must be finite (no NaN or infinity)", ~finite)
    in_range = ((p >= 0.0) & (p <= 1.0)).all(axis=1)
    if not in_range.all():
        raise _fail("probs", "probabilities must lie within [0, 1]", ~in_range)
    sums_ok = np.abs(p.sum(axis=1) - 1.0) <= SUM_TOL
    if not sums_ok.all():
        raise _fail("probs", f"each row must sum to 1 within {SUM_TOL:g}", ~sums_ok)
    return p


def validate_forecasts(probs: object, outcomes: object) -> tuple[np.ndarray, np.ndarray]:
    """Validate a batch of forecasts and outcomes.

    Returns a new float64 (n, 3) probability array and a new int64 (n,) outcome array.
    Raises `EvaluationInputError` naming the input, the rule and the failing rows.
    """
    p = _probabilities(probs)
    o = as_outcome_index(outcomes)
    if p.shape[0] != o.shape[0]:
        raise _fail(
            "probs/outcomes",
            f"must have the same number of rows, got {p.shape[0]} and {o.shape[0]}",
        )
    return p, o


def _log_loss(p: np.ndarray, o: np.ndarray) -> np.ndarray:
    observed = p[np.arange(o.shape[0]), o]
    with np.errstate(divide="ignore"):
        loss = -np.log(observed)
    return loss + 0.0  # -ln(1) is -0.0; adding +0.0 gives +0.0


def _rps(p: np.ndarray, o: np.ndarray) -> np.ndarray:
    cum_home = p[:, 0]
    cum_home_draw = p[:, 0] + p[:, 1]  # not 1 - p_A: rows may differ from 1 by up to SUM_TOL
    obs_home = (o == 0).astype(np.float64)
    obs_home_draw = (o <= 1).astype(np.float64)
    return ((cum_home - obs_home) ** 2 + (cum_home_draw - obs_home_draw) ** 2) / 2.0


def _brier(p: np.ndarray, o: np.ndarray) -> np.ndarray:
    observed = np.zeros_like(p)
    observed[np.arange(o.shape[0]), o] = 1.0
    return ((p - observed) ** 2).sum(axis=1)


def _accuracy(p: np.ndarray, o: np.ndarray) -> np.ndarray:
    is_max = p == p.max(axis=1, keepdims=True)  # exact equality: no tie tolerance
    tied = is_max.sum(axis=1)
    hit = is_max[np.arange(o.shape[0]), o]
    return np.where(hit, 1.0 / tied, 0.0)


def log_loss_per_match(probs: object, outcomes: object) -> np.ndarray:
    """Primary metric: -ln(probability of the observed outcome), natural log. Lower is better.

    A probability of 0 on the observed outcome gives +inf (no warning, no clipping); a
    probability of 1 gives +0.0.
    """
    return _log_loss(*validate_forecasts(probs, outcomes))


def rps_per_match(probs: object, outcomes: object) -> np.ndarray:
    """Secondary metric: ranked probability score, outcome order H, D, A. Range 0-1, lower is better.

    RPS = ((p_H - [H])^2 + (p_H + p_D - [H or D])^2) / 2.
    """
    return _rps(*validate_forecasts(probs, outcomes))


def brier_per_match(probs: object, outcomes: object) -> np.ndarray:
    """Secondary metric: sum of squared errors over the three outcomes. Range 0-2, lower is better."""
    return _brier(*validate_forecasts(probs, outcomes))


def accuracy_per_match(probs: object, outcomes: object) -> np.ndarray:
    """Secondary diagnostic: 1/m if the observed outcome is among m exactly tied maxima, else 0."""
    return _accuracy(*validate_forecasts(probs, outcomes))


def mean_score(per_match: object) -> float:
    """Arithmetic mean of per-match scores: math.fsum(values) / n, in float64.

    The input must be 1-D and non-empty. NaN and -inf are rejected; +inf propagates (the mean is
    then +inf). If math.fsum encounters an overflow while aggregating finite scores (possibly at
    an intermediate step, even when cancellation would make the mathematical sum finite),
    `EvaluationInputError` is raised; no value is clipped or discarded. fsum rounds the sum of the
    values it receives correctly, but the per-match values themselves can differ in the last bits
    between platforms, so results are not guaranteed to be bitwise identical across machines.
    """
    array = np.asarray(_real_array(per_match, "per_match", ndim=1), dtype=np.float64)
    nan = np.isnan(array)
    if nan.any():
        raise _fail("per_match", "scores must not be NaN", nan)
    negative_inf = np.isneginf(array)
    if negative_inf.any():
        raise _fail("per_match", "scores must not be -inf", negative_inf)
    try:
        total = math.fsum(array.tolist())
    except OverflowError:
        raise _fail(
            "per_match",
            "finite scores could not be aggregated safely: math.fsum encountered an overflow "
            "during aggregation, so the mean could not be completed",
        ) from None
    return total / array.shape[0]


def score_summary(probs: object, outcomes: object) -> dict[str, float | int | str]:
    """Mean of every per-match metric for one batch of forecasts.

    `n_log_loss_infinite` counts matches whose observed outcome had probability 0. It must be
    reported with every aggregate log-loss result, because a single such match makes the mean
    log loss +inf.
    """
    p, o = validate_forecasts(probs, outcomes)
    log_loss = _log_loss(p, o)
    return {
        "n": int(o.shape[0]),
        "log_loss": mean_score(log_loss),
        "n_log_loss_infinite": int(np.isinf(log_loss).sum()),
        "rps": mean_score(_rps(p, o)),
        "brier": mean_score(_brier(p, o)),
        "accuracy": mean_score(_accuracy(p, o)),
        "metrics_version": METRICS_VERSION,
    }
