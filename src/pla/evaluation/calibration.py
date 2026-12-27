"""Descriptive reliability tables for 1X2 forecasts (decisions D-058, D-065).

Each outcome (home win, draw, away win) has its own table: the forecasts are put into fixed bins
of the probability given to that outcome, and each bin reports how many matches it holds, their
average forecast and how often the outcome happened. Nothing here changes a forecast.

**Bins.** Twenty bins of width 0.05, fixed before any goals model is run on real data: a match is
in bin [lower, upper) if lower <= p < upper, and the last bin also holds p = 1. The boundaries
are the decimal numbers 0.0, 0.05, ..., 1.0 as written, never calculated.

**Consistency range.** For a bin with n matches and average forecast q, the range holds the
central 95% of a Binomial(n, q) count: from the smallest count whose cumulative probability is at
least 0.025 to the smallest whose cumulative probability is at least 0.975. `within` says whether
the observed count lies in it. This is a description, not a test: it treats matches as
independent and all forecasts in the bin as equal to q, and among many bins some fall outside by
chance even for perfect forecasts.

**All outcomes together.** The pooled table counts every match three times, once per outcome.
Those three are dependent, so it has no consistency range, and it is only ever reported beside
the three separate tables: errors for home, draw and away can cancel in it.
"""

from __future__ import annotations

import math

import numpy as np

from pla.evaluation.metrics import validate_forecasts
from pla.evaluation.outcomes import OUTCOMES

BIN_EDGES: tuple[float, ...] = (
    *(0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5),
    *(0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0),
)
CONSISTENCY = 0.95
OUTCOME_NAMES = dict(zip(OUTCOMES, ("home", "draw", "away"), strict=True))


def calibration_settings() -> dict:
    """The fixed definitions, as they are written in a record."""
    return {
        "bin_edges": list(BIN_EDGES),
        "bin_rule": "lower <= p < upper; the last bin also holds p = 1",
        "consistency_range": "central 95% of Binomial(count, mean_forecast)",
        "consistency_meaning": "description, not a test: independent matches and equal forecasts "
        "within a bin are assumed, and some bins fall outside by chance",
        "all_outcomes": "every match counted once per outcome; dependent, so no range; never to "
        "be shown without the three separate tables",
        "use": "descriptive only: nothing is recalibrated, selected or fitted with it",
    }


def binomial_range(n: int, q: float) -> tuple[int, int]:
    """The smallest counts whose cumulative Binomial(n, q) probability reaches 2.5% and 97.5%."""
    if type(n) is not int or n < 1 or not 0 <= q <= 1:
        raise ValueError("needs a positive number of matches and a probability")
    if q in (0, 1):
        return (0, 0) if q == 0 else (n, n)
    tail = (1 - CONSISTENCY) / 2
    log_q, log_other = math.log(q), math.log1p(-q)
    cumulative, lower = 0.0, None
    for k in range(n + 1):
        cumulative += math.exp(
            math.lgamma(n + 1)
            - math.lgamma(k + 1)
            - math.lgamma(n - k + 1)
            + k * log_q
            + (n - k) * log_other
        )
        if lower is None and cumulative >= tail:
            lower = k
        if cumulative >= 1 - tail:
            return lower, k
    return (n if lower is None else lower), n  # only if rounding keeps the sum below 97.5%


def _table(p: np.ndarray, happened: np.ndarray, *, with_range: bool) -> list[dict]:
    """One row per bin, empty bins included, so that every table has the same rows."""
    position = np.minimum(np.searchsorted(BIN_EDGES, p, side="right") - 1, len(BIN_EDGES) - 2)
    rows = []
    for i in range(len(BIN_EDGES) - 1):
        mask = position == i
        n, observed = int(mask.sum()), int(happened[mask].sum())
        mean = math.fsum(p[mask].tolist()) / n if n else None
        row = {
            "lower": BIN_EDGES[i],
            "upper": BIN_EDGES[i + 1],
            "count": n,
            "observed_count": observed,
            "mean_forecast": mean,
            "observed_frequency": observed / n if n else None,
        }
        if with_range:
            low, high = binomial_range(n, min(mean, 1.0)) if n else (None, None)
            row |= {
                "consistent_from": low,
                "consistent_to": high,
                "within": low <= observed <= high if n else None,
            }
        rows.append(row)
    return rows


def _summary(p: np.ndarray, happened: np.ndarray) -> dict:
    n = len(p)
    return {
        "count": n,
        "observed_count": int(happened.sum()),
        "mean_forecast": math.fsum(p.tolist()) / n,
        "observed_frequency": int(happened.sum()) / n,
    }


def reliability(probs: object, outcomes: object) -> dict:
    """The three reliability tables and the pooled one, for (n, 3) forecasts in H, D, A order."""
    p, o = validate_forecasts(probs, outcomes)
    by_outcome = {}
    for k, name in enumerate(OUTCOME_NAMES.values()):
        happened = o == k
        by_outcome[name] = {
            **_summary(p[:, k], happened),
            "bins": _table(p[:, k], happened, with_range=True),
        }
    pooled, happened = p.ravel(), (np.arange(3) == o[:, None]).ravel()
    return {
        "by_outcome": by_outcome,
        "all_outcomes": {
            **_summary(pooled, happened),
            "bins": _table(pooled, happened, with_range=False),
        },
    }
