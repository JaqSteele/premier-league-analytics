"""Uncertainty of paired log-loss differences (decisions D-042 and D-046).

Two intervals are calculated for a comparison A - B over the ten validation seasons:

- **Primary:** a 95% Student t interval on the ten season mean differences (9 degrees of
  freedom). It reflects all variation between seasons, including match noise, but assumes that
  season differences are approximately independent and not strongly skewed.
- **Sensitivity check:** a circular block bootstrap of match weeks within each season. It treats
  the ten seasons as fixed, so it leaves out variation between seasons.

Both estimate the unweighted mean of the ten season means. Neither allows for dependence between
seasons, which ten seasons are too few to check; positive dependence makes both too narrow.
"95%" is nominal. The settings are fixed by D-042 and D-046 and are deliberately not parameters.

`week_autocorrelation` only describes the differences (D-042, D-048). No interval, conclusion or
model selection reads it.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np

from pla.evaluation.compare import Comparison
from pla.evaluation.errors import ComparisonError, with_ids
from pla.evaluation.periods import VALIDATION_SEASONS
from pla.evaluation.provenance import check_date

CONFIDENCE = 0.95
DEGREES_OF_FREEDOM = len(VALIDATION_SEASONS) - 1
T_CRITICAL = 2.262157162798205
"""97.5% point of Student's t with 9 degrees of freedom (checked in the tests against the exact formula)."""

BLOCK_WEEKS = 4
RESAMPLES = 10_000
SEED = 20261226

LAGS = tuple(range(1, 2 * BLOCK_WEEKS + 1))
"""Lags described by `week_autocorrelation`, in match weeks: up to twice the block length."""

_ROUNDING = 1e-12  # relative size below which variation is only floating-point rounding

BETTER = "better"
WORSE = "worse"
NOT_RESOLVED = "not resolved"
CONDITION = (
    "on the ten validation seasons, and assuming approximately independent season differences"
)


@dataclass(frozen=True)
class SeasonTInterval:
    """The primary interval: Student t on the ten season mean differences."""

    estimate: float
    standard_deviation: float
    standard_error: float
    lower: float
    upper: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class BlockBootstrapInterval:
    """The sensitivity interval: circular block bootstrap of match weeks within seasons."""

    estimate: float
    lower: float
    upper: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ComparisonIntervals:
    """Both intervals for one comparison's log-loss difference."""

    season_t: SeasonTInterval
    block_bootstrap: BlockBootstrapInterval


def _finite(value: object, what: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ComparisonError(f"{what} must be a number, got {type(value).__name__} {value!r}")
    if not math.isfinite(value):
        raise ComparisonError(f"{what} must be finite, got {value!r}")
    return float(value)


def _check_seasons(seasons: object) -> None:
    present = set(seasons)
    missing = set(VALIDATION_SEASONS) - present
    if missing:
        raise ComparisonError(with_ids("intervals need all ten validation seasons", missing))
    extra = present - set(VALIDATION_SEASONS)
    if extra:
        raise ComparisonError(with_ids("intervals cover validation seasons only", extra))


def _mean(values: Sequence[float]) -> float:
    # Equal values are returned as they are, so rounding cannot create spurious variation.
    if all(v == values[0] for v in values):
        return values[0]
    return math.fsum(values) / len(values)


def season_t_interval(season_means: Mapping[str, float]) -> SeasonTInterval:
    """95% Student t interval for the mean of the ten season mean differences.

    With m the unweighted mean and s the sample standard deviation (divisor 9) of the ten values,
    the limits are m -/+ t s / sqrt(10), with t = `T_CRITICAL`. If all ten values are equal, s is
    0 and the interval is the single point m.
    """
    if not isinstance(season_means, Mapping):
        raise ComparisonError("season_means must map each validation season to its mean difference")
    _check_seasons(season_means)
    values = [_finite(season_means[s], f"mean difference of {s}") for s in VALIDATION_SEASONS]
    try:
        mean = _mean(values)
        variance = math.fsum((v - mean) ** 2 for v in values) / DEGREES_OF_FREEDOM
    except OverflowError:
        raise ComparisonError("season mean differences are too large to aggregate") from None
    deviation = math.sqrt(variance)
    error = deviation / math.sqrt(len(values))
    half_width = T_CRITICAL * error
    return SeasonTInterval(mean, deviation, error, mean - half_width, mean + half_width)


def week_start(day: dt.date) -> dt.date:
    """The Monday of the Monday-to-Sunday week containing `day`."""
    return day - dt.timedelta(days=day.weekday())


def weekly_totals(
    seasons: Sequence[str], match_dates: Sequence[dt.date], differences: Sequence[float]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per season: the sum of differences and the number of matches in each match week.

    Weeks are in date order. Weeks without matches do not appear, so neighbouring entries can be
    more than a week apart. A week is never shared between seasons.
    """
    if not len(seasons) == len(match_dates) == len(differences):
        raise ComparisonError("seasons, match dates and differences must have equal lengths")
    _check_seasons(seasons)
    grouped: dict[str, dict[dt.date, list[float]]] = {s: {} for s in VALIDATION_SEASONS}
    for season, day, value in zip(seasons, match_dates, differences, strict=True):
        monday = week_start(check_date(day, "match_date", ComparisonError))
        grouped[season].setdefault(monday, []).append(_finite(value, "difference"))
    totals = {}
    for season, weeks in grouped.items():
        if len(weeks) < BLOCK_WEEKS:
            raise ComparisonError(
                f"{season} has {len(weeks)} match weeks; the bootstrap needs at least {BLOCK_WEEKS}"
            )
        ordered = [weeks[monday] for monday in sorted(weeks)]
        totals[season] = (
            np.array([math.fsum(v) for v in ordered], dtype=np.float64),
            np.array([len(v) for v in ordered], dtype=np.int64),
        )
    return totals


def resampled_week_indices(starts: np.ndarray, n_weeks: int) -> np.ndarray:
    """Week positions for each resample: blocks from `starts`, wrapped, joined and cut.

    `starts` has shape (resamples, ceil(n_weeks / BLOCK_WEEKS)); the result has shape
    (resamples, n_weeks). Positions wrap from the season's last match week to its first.
    """
    blocks = (starts[:, :, None] + np.arange(BLOCK_WEEKS)) % n_weeks
    return blocks.reshape(len(starts), -1)[:, :n_weeks]


def resampled_means(
    totals: Mapping[str, tuple[np.ndarray, np.ndarray]], resamples: int, rng: np.random.Generator
) -> np.ndarray:
    """The unweighted mean of the season means, for each resample.

    Seasons are drawn in the order of `totals`. Within a resample, a season's mean is the sum of
    the drawn weeks' differences divided by the number of matches in those weeks.
    """
    combined = np.zeros(resamples)
    for sums, counts in totals.values():
        n_weeks = len(sums)
        starts = rng.integers(0, n_weeks, size=(resamples, math.ceil(n_weeks / BLOCK_WEEKS)))
        drawn = resampled_week_indices(starts, n_weeks)
        combined += sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
    return combined / len(totals)


def percentile_limits(means: np.ndarray) -> tuple[float, float]:
    """The 2.5% and 97.5% percentiles, with linear interpolation."""
    lower, upper = np.percentile(means, [2.5, 97.5], method="linear")
    return float(lower), float(upper)


def block_bootstrap_interval(
    seasons: Sequence[str], match_dates: Sequence[dt.date], differences: Sequence[float]
) -> BlockBootstrapInterval:
    """95% percentile interval from the circular block bootstrap defined by D-046.

    The generator (PCG64) is seeded afresh with `SEED` on every call, so the same data always
    give the same limits. The order of the input rows does not matter.
    """
    totals = weekly_totals(seasons, match_dates, differences)
    estimate = _mean([math.fsum(sums) / int(counts.sum()) for sums, counts in totals.values()])
    rng = np.random.Generator(np.random.PCG64(SEED))
    lower, upper = percentile_limits(resampled_means(totals, RESAMPLES, rng))
    if not all(math.isfinite(v) for v in (estimate, lower, upper)):
        raise ComparisonError("differences are too large to aggregate")
    return BlockBootstrapInterval(estimate, lower, upper)


def comparison_intervals(comparison: Comparison) -> ComparisonIntervals | None:
    """Both intervals for the log-loss difference, or None if it is not comparable (D-029).

    The comparison must cover all ten validation seasons and nothing else.
    """
    if not isinstance(comparison, Comparison):
        raise TypeError("comparison must be a Comparison (use compare)")
    frame = comparison.per_match()
    _check_seasons(frame["season"])
    log_loss = comparison.metric("log_loss")
    if log_loss.status != "comparable":
        return None
    return ComparisonIntervals(
        season_t=season_t_interval(dict(log_loss.by_season)),
        block_bootstrap=block_bootstrap_interval(
            list(frame["season"]), list(frame["match_date"]), frame["d_log_loss"].tolist()
        ),
    )


def classify(lower: float, upper: float) -> str:
    """D-042's rule for a log-loss difference A - B: is A better, worse or not resolved?

    An interval that touches 0 is not resolved.
    """
    if upper < 0:
        return BETTER
    if lower > 0:
        return WORSE
    return NOT_RESOLVED


@dataclass(frozen=True)
class LagAutocorrelation:
    """Autocorrelation at one lag. `value` is None if it is undefined."""

    lag: int
    pairs: int
    value: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def week_autocorrelation(
    seasons: Sequence[str], match_dates: Sequence[dt.date], differences: Sequence[float]
) -> tuple[LagAutocorrelation, ...]:
    """Autocorrelation of match-week mean differences within seasons. Descriptive only (D-048).

    - **Series:** for each season, the mean difference of each match week, in date order. Weeks
      are those of the bootstrap: Monday to Sunday, without empty weeks.
    - **Centring:** each season's own unweighted mean of its week values is removed.
    - **Lag k:** pairs a match week with the k-th next match week of the same season, however long
      the gap between them. Pairs never cross seasons or wrap.
    - **Value:** the sum of the products of all such pairs, over the ten seasons, divided by the
      sum of squares of all the centred values. It lies between -1 and 1.
    - **Undefined (None):** no pairs at that lag, or no variation within any season. A season
      whose week values differ by less than about 1e-12 of their size counts as constant.

    Removing each season's mean pulls the values slightly below zero, by about 1 / (number of
    weeks) even for independent weeks. Weeks count equally however many matches they have. The
    values say nothing about dependence between seasons, and small ones do not show independence.
    """
    centred = []
    for sums, counts in weekly_totals(seasons, match_dates, differences).values():
        means = [float(s) / int(n) for s, n in zip(sums, counts, strict=True)]
        centre = _mean(means)
        deviations = [m - centre for m in means]
        if max(map(abs, deviations)) <= _ROUNDING * max(map(abs, means)):
            deviations = [0.0] * len(means)  # constant, apart from rounding in the week means
        centred.append(deviations)
    total = math.fsum(z * z for series in centred for z in series)
    result = []
    for lag in LAGS:
        products = [a * b for z in centred for a, b in zip(z, z[lag:], strict=False)]
        value = math.fsum(products) / total if products and total > 0 else None
        result.append(LagAutocorrelation(lag, len(products), value))
    return tuple(result)


def comparison_autocorrelation(comparison: Comparison) -> tuple[LagAutocorrelation, ...] | None:
    """`week_autocorrelation` of the log-loss difference, or None if it is not comparable."""
    if not isinstance(comparison, Comparison):
        raise TypeError("comparison must be a Comparison (use compare)")
    frame = comparison.per_match()
    _check_seasons(frame["season"])
    if comparison.metric("log_loss").status != "comparable":
        return None
    return week_autocorrelation(
        list(frame["season"]), list(frame["match_date"]), frame["d_log_loss"].tolist()
    )


def autocorrelation_settings() -> dict:
    """The fixed definition of the diagnostic, as recorded with every saved comparison."""
    return {
        "role": "descriptive only; not used by any interval, conclusion or selection",
        "method": "pooled_within_season_match_week_means/1",
        "series": "mean difference per match week, in date order within each season",
        "centring": "each season's unweighted mean of its match weeks",
        "lag_unit": "match weeks of the same season; no wrapping, no pairs across seasons",
        "lags": list(LAGS),
    }


def interval_settings() -> dict:
    """The fixed method settings, as recorded with every saved comparison."""
    return {
        "season_t": {
            "role": "primary",
            "method": "student_t_season_means/1",
            "confidence": CONFIDENCE,
            "degrees_of_freedom": DEGREES_OF_FREEDOM,
            "critical_value": T_CRITICAL,
            "variation_covered": "between seasons, including match noise",
            "assumes": "approximately independent, not strongly skewed season differences",
        },
        "block_bootstrap": {
            "role": "sensitivity",
            "method": "circular_block_bootstrap_match_weeks/1",
            "confidence": CONFIDENCE,
            "block_weeks": BLOCK_WEEKS,
            "week": "monday_to_sunday_with_matches",
            "resamples": RESAMPLES,
            "seed": SEED,
            "generator": "numpy.PCG64",
            "percentiles": "2.5 and 97.5, linear",
            "variation_covered": "between match weeks within the ten seasons, taken as fixed",
            "assumes": "dependence no longer than about a block; no dependence between seasons",
        },
    }
