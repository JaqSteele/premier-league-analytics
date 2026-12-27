"""Intervals for paired differences (D-042, D-046). Hand-calculated and invented data only."""

import math
from datetime import date, timedelta

import numpy as np
import pytest
from eval_helpers import dev_tables, forecasts

from pla.evaluation import (
    VALIDATION_SEASONS,
    ComparisonError,
    align,
    block_bootstrap_interval,
    build_scope,
    classify,
    compare,
    comparison_autocorrelation,
    comparison_intervals,
    development_data_from_frames,
    evaluate,
    season_t_interval,
    validate_forecast_table,
    week_autocorrelation,
)
from pla.evaluation.uncertainty import (
    BLOCK_WEEKS,
    LAGS,
    RESAMPLES,
    SEED,
    T_CRITICAL,
    percentile_limits,
    resampled_means,
    resampled_week_indices,
    week_start,
    weekly_totals,
)


def by_season(values):
    return dict(zip(VALIDATION_SEASONS, values, strict=True))


# --- Primary: season t interval ---


def test_critical_value_against_the_exact_distribution():
    # For 9 degrees of freedom, P(|T| <= t) has a closed form in the angle atan(t / 3).
    angle = math.atan(T_CRITICAL / 3)
    c = math.cos(angle)
    series = c + 2 / 3 * c**3 + 8 / 15 * c**5 + 16 / 35 * c**7
    assert 2 / math.pi * (angle + math.sin(angle) * series) == pytest.approx(0.95, abs=1e-15)
    # Independently, Simpson's rule on the t density from 0 to the critical value.
    constant = math.gamma(5) / (math.sqrt(9 * math.pi) * math.gamma(4.5))
    x = np.linspace(0, T_CRITICAL, 2001)
    y = constant * (1 + x**2 / 9) ** -5
    area = (x[1] - x[0]) / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum())
    assert area == pytest.approx(0.475, abs=1e-13)


def test_hand_calculated_t_interval():
    # 1..10: mean 5.5; squared deviations sum to 82.5, so s^2 = 82.5 / 9 = 55 / 6 and the
    # standard error is sqrt(55 / 60). Half width 2.2621571628 x 0.9574271078 = 2.1658505897.
    t = season_t_interval(by_season(range(1, 11)))
    assert t.estimate == 5.5
    assert t.standard_deviation == pytest.approx(math.sqrt(55 / 6), abs=1e-14)
    assert t.standard_error == pytest.approx(math.sqrt(55 / 60), abs=1e-14)
    assert t.lower == pytest.approx(3.3341494103, abs=1e-9)
    assert t.upper == pytest.approx(7.6658505897, abs=1e-9)


def test_hand_calculated_interval_around_zero():
    # Five values of +0.03 and five of -0.03: mean 0, s^2 = 10 x 0.0009 / 9 = 0.001.
    t = season_t_interval(by_season([0.03, -0.03] * 5))
    assert t.estimate == 0
    assert t.upper == pytest.approx(T_CRITICAL * 0.01, abs=1e-15)
    assert t.lower == -t.upper
    assert classify(t.lower, t.upper) == "not resolved"


@pytest.mark.parametrize("value", [0.0, 0.1, -0.0123456789, 1 / 3])
def test_equal_season_differences_give_a_single_point(value):
    t = season_t_interval(by_season([value] * 10))
    assert (t.estimate, t.standard_deviation, t.lower, t.upper) == (value, 0.0, value, value)


def test_season_order_does_not_matter():
    values = by_season([0.3, -0.1, 0.7, 0.2, 0.0, -0.4, 0.05, 0.6, -0.2, 0.11])
    assert season_t_interval(values) == season_t_interval(dict(reversed(values.items())))


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, None, "0.1", True, 1j])
def test_invalid_season_means_are_refused(bad):
    with pytest.raises(ComparisonError, match="2015-16"):
        season_t_interval(by_season([0.1] * 10) | {"2015-16": bad})


def test_missing_and_unexpected_seasons_are_refused():
    values = by_season([0.1] * 10)
    with pytest.raises(ComparisonError, match="all ten validation seasons.*2020-21"):
        season_t_interval({s: v for s, v in values.items() if s != "2020-21"})
    with pytest.raises(ComparisonError, match="validation seasons only.*2021-22"):
        season_t_interval(values | {"2021-22": 0.1})
    with pytest.raises(ComparisonError, match="must map"):
        season_t_interval([0.1] * 10)


def test_values_too_large_to_aggregate_are_refused():
    with pytest.raises(ComparisonError, match="too large"):
        season_t_interval(by_season([1e200, -1e200] * 5))


@pytest.mark.parametrize(
    ("lower", "upper", "expected"),
    [
        (-0.2, -0.1, "better"),
        (0.1, 0.2, "worse"),
        (-0.1, 0.1, "not resolved"),
        (-0.1, 0.0, "not resolved"),
        (0.0, 0.1, "not resolved"),
        (0.0, 0.0, "not resolved"),
    ],
)
def test_conclusion_rule(lower, upper, expected):
    assert classify(lower, upper) == expected


# --- Sensitivity: block bootstrap ---


def sample(seed=0, weeks=(5, 9)):
    """Invented rows: varying match weeks per season, matches per week and gaps between weeks."""
    rng = np.random.default_rng(seed)
    rows = []
    for season in VALIDATION_SEASONS:
        monday = week_start(date(int(season[:4]), 8, 14))
        for _ in range(int(rng.integers(*weeks))):
            for _ in range(int(rng.integers(1, 6))):
                day = monday + timedelta(days=int(rng.integers(0, 7)))
                rows.append((season, day, float(rng.normal(0, 0.2))))
            monday += timedelta(days=7 * int(rng.integers(1, 4)))
    return rows


def columns(rows):
    return tuple(list(c) for c in zip(*rows, strict=True))


def test_weeks_run_from_monday_to_sunday():
    assert week_start(date(2015, 8, 10)) == date(2015, 8, 10)  # a Monday
    assert week_start(date(2015, 8, 16)) == date(2015, 8, 10)  # the Sunday after it
    assert week_start(date(2015, 8, 17)) == date(2015, 8, 17)


def test_weekly_totals_skip_empty_weeks_and_never_mix_seasons():
    rows = []
    for season in VALIDATION_SEASONS:
        monday = week_start(date(int(season[:4]), 8, 14))
        for week, values in ((0, [1.0, 2.0]), (1, [3.0]), (4, [4.0, 5.0, 6.0]), (30, [7.0])):
            rows += [
                (season, monday + timedelta(days=7 * week + i), v) for i, v in enumerate(values)
            ]
    # The same calendar week in two seasons stays two separate weeks.
    shared = week_start(date(2011, 8, 14)) + timedelta(days=7 * 30)
    rows.append(("2012-13", shared, 100.0))
    totals = weekly_totals(*columns(rows))
    assert list(totals) == list(VALIDATION_SEASONS)
    assert totals["2011-12"][0].tolist() == [3.0, 3.0, 15.0, 7.0]
    assert totals["2011-12"][1].tolist() == [2, 1, 3, 1]
    assert totals["2012-13"][0].tolist() == [100.0, 3.0, 3.0, 15.0, 7.0]


def test_blocks_wrap_and_are_cut_to_the_season_length():
    # Five weeks need two blocks. Weeks 3, 4, then wrapping to 0, 1; then 0 from the second block.
    assert resampled_week_indices(np.array([[3, 0]]), 5).tolist() == [[3, 4, 0, 1, 0]]
    assert resampled_week_indices(np.array([[2]]), 4).tolist() == [[2, 3, 0, 1]]


class FixedStarts:
    def __init__(self, starts):
        self.starts = [np.array(s) for s in starts]

    def integers(self, low, high, size):
        starts = self.starts.pop(0)
        assert low == 0 and starts.shape == size and starts.max() < high
        return starts


def test_hand_calculated_resample_with_unequal_match_counts():
    totals = {
        # Weeks 3, 4, 0, 1, 0: (4 + 5 + 1 + 2 + 1) / (1 + 5 + 1 + 2 + 1) = 13 / 10
        "a": (np.array([1.0, 2.0, 3.0, 4.0, 5.0]), np.array([1, 2, 1, 1, 5])),
        # Weeks 2, 3, 0, 1: every week once, so the season's own mean, 10 / 8
        "b": (np.array([1.0, 2.0, 3.0, 4.0]), np.array([2, 2, 2, 2])),
    }
    means = resampled_means(totals, 1, FixedStarts([[[3, 0]], [[2]]]))
    assert means.tolist() == [(1.3 + 1.25) / 2]  # seasons count equally, not by matches


def test_matches_an_independent_calculation():
    rows = sample(seed=4)
    seasons, days, values = columns(rows)
    rng = np.random.default_rng(SEED)  # PCG64
    combined = [0.0] * RESAMPLES
    for season in VALIDATION_SEASONS:
        weeks = {}
        for s, d, v in rows:
            if s == season:
                weeks.setdefault(d.isocalendar()[:2], []).append(v)  # ISO weeks start on Mondays
        weeks = [weeks[k] for k in sorted(weeks)]
        n = len(weeks)
        starts = rng.integers(0, n, size=(RESAMPLES, -(-n // BLOCK_WEEKS)))
        for r, chosen in enumerate(starts.tolist()):
            order = [(start + i) % n for start in chosen for i in range(BLOCK_WEEKS)][:n]
            drawn = [v for w in order for v in weeks[w]]
            combined[r] += sum(drawn) / len(drawn) / 10
    interval = block_bootstrap_interval(seasons, days, values)
    assert interval.lower == pytest.approx(np.percentile(combined, 2.5), abs=1e-12)
    assert interval.upper == pytest.approx(np.percentile(combined, 97.5), abs=1e-12)
    means = [np.mean([v for s, _, v in rows if s == season]) for season in VALIDATION_SEASONS]
    assert interval.estimate == pytest.approx(np.mean(means), abs=1e-14)


def test_bootstrap_is_deterministic_and_ignores_row_order():
    rows = sample(seed=9)
    first = block_bootstrap_interval(*columns(rows))
    np.random.seed(1)  # global random state must have no effect
    assert block_bootstrap_interval(*columns(rows)) == first
    shuffled = [rows[i] for i in np.random.default_rng(3).permutation(len(rows))]
    assert block_bootstrap_interval(*columns(shuffled)) == first
    assert first.lower < first.estimate < first.upper


def test_constant_differences_give_a_single_point():
    seasons, days, _ = columns(sample(seed=2))
    interval = block_bootstrap_interval(seasons, days, [0.1] * len(seasons))
    assert interval.lower == pytest.approx(0.1, abs=1e-15)
    assert interval.upper == pytest.approx(0.1, abs=1e-15)


def test_bootstrap_leaves_out_variation_between_seasons():
    # Constant within each season but different between them: the bootstrap has no variation left,
    # while the t interval is wide. The two intervals describe different uncertainty.
    seasons, days, _ = columns(sample(seed=2))
    level = by_season([0.1 * i for i in range(10)])
    bootstrap = block_bootstrap_interval(seasons, days, [level[s] for s in seasons])
    t = season_t_interval(level)
    assert bootstrap.upper - bootstrap.lower < 1e-12
    assert t.upper - t.lower > 0.4
    assert bootstrap.estimate == pytest.approx(t.estimate, abs=1e-12)


def test_percentiles_use_linear_interpolation():
    assert percentile_limits(np.arange(11.0)) == pytest.approx((0.25, 9.75), abs=1e-12)


@pytest.mark.parametrize("bad", [math.nan, math.inf, None, "x", True])
def test_invalid_differences_are_refused(bad):
    seasons, days, values = columns(sample())
    values[3] = bad
    with pytest.raises(ComparisonError, match="difference must be"):
        block_bootstrap_interval(seasons, days, values)


def test_mismatched_incomplete_or_invalid_rows_are_refused():
    seasons, days, values = columns(sample())
    with pytest.raises(ComparisonError, match="equal lengths"):
        block_bootstrap_interval(seasons, days, values[:-1])
    with pytest.raises(ComparisonError, match="all ten validation seasons"):
        block_bootstrap_interval(["2011-12"] * len(days), days, values)
    with pytest.raises(ComparisonError, match="match_date must be"):
        block_bootstrap_interval(seasons, ["2015-08-10"] * len(days), values)
    with pytest.raises(ComparisonError, match="at least 4"):
        block_bootstrap_interval(*columns(sample(weeks=(3, 4))))


# --- Descriptive autocorrelation (D-048) ---


def weekly_rows(series, gap_after=None):
    """One match per week with the given values, for every season; optionally a long break."""
    rows = []
    for season in VALIDATION_SEASONS:
        monday = week_start(date(int(season[:4]), 8, 14))
        for i, value in enumerate(series(season)):
            pause = 10 if gap_after is not None and i > gap_after else 0
            rows.append((season, monday + timedelta(days=7 * (i + pause)), value))
    return rows


def test_hand_calculated_autocorrelation():
    # Every season is 1, 2, 3, 4, 5: centred -2, -1, 0, 1, 2, with sum of squares 10.
    # Lag 1: 2 + 0 + 0 + 2 = 4; lag 2: 0 - 1 + 0 = -1; lag 3: -2 - 2 = -4; lag 4: -4.
    lags = week_autocorrelation(*columns(weekly_rows(lambda s: [1.0, 2.0, 3.0, 4.0, 5.0])))
    assert [v.lag for v in lags] == list(LAGS) == list(range(1, 9))
    assert [v.pairs for v in lags] == [40, 30, 20, 10, 0, 0, 0, 0]
    assert [v.value for v in lags[:4]] == pytest.approx([0.4, -0.1, -0.4, -0.4], abs=1e-15)
    assert [v.value for v in lags[4:]] == [None] * 4  # no season is long enough


def test_autocorrelation_centres_each_season_and_never_crosses_seasons():
    # Large differences between seasons, alternating within them: only the alternation counts.
    def series(season):
        return [100.0 * int(season[:4]) + (-1.0) ** i for i in range(6)]

    lags = week_autocorrelation(*columns(weekly_rows(series)))
    assert [v.value for v in lags[:3]] == pytest.approx([-5 / 6, 4 / 6, -3 / 6], abs=1e-9)
    assert lags[0].pairs == 50  # 5 per season, none from one season to the next


def test_autocorrelation_uses_week_means_and_counts_match_weeks_across_breaks():
    values = [0.3, -0.2, 0.5, 0.1, -0.4]
    rows = weekly_rows(lambda s: values)
    expected = week_autocorrelation(*columns(rows))
    assert week_autocorrelation(*columns(weekly_rows(lambda s: values, gap_after=2))) == expected
    # Splitting each week into two matches with the same mean changes nothing.
    split = [
        (s, d + timedelta(days=i), v + e) for s, d, v in rows for i, e in ((0, 0.25), (3, -0.25))
    ]
    found = week_autocorrelation(*columns(split))
    assert [v.value for v in found[:4]] == pytest.approx([v.value for v in expected[:4]], abs=1e-12)
    assert week_autocorrelation(*columns(split[::-1])) == found


@pytest.mark.parametrize("value", [0.0, 0.1, 1 / 3])
def test_autocorrelation_of_constant_differences_is_undefined(value):
    seasons, days, _ = columns(sample(seed=2))
    lags = week_autocorrelation(seasons, days, [value] * len(seasons))
    assert [v.value for v in lags] == [None] * len(LAGS)
    # Constant within seasons but different between them is still no variation within a season.
    levels = by_season([value + i for i in range(10)])
    lags = week_autocorrelation(seasons, days, [levels[s] for s in seasons])
    assert [v.value for v in lags] == [None] * len(LAGS)


def test_autocorrelation_does_not_depend_on_the_size_of_the_differences():
    seasons, days, values = columns(sample(seed=6))
    expected = [v.value for v in week_autocorrelation(seasons, days, values)]
    found = week_autocorrelation(seasons, days, [v * 1e-9 for v in values])
    assert [v.value for v in found] == pytest.approx(expected, abs=1e-9)


def test_autocorrelation_recovers_simulated_dependence():
    def lag_one(rho):
        rng = np.random.default_rng(5)
        series = {}
        for season in VALIDATION_SEASONS:
            x = [rng.normal()]
            while len(x) < 200:
                x.append(rho * x[-1] + math.sqrt(1 - rho**2) * rng.normal())
            series[season] = x
        return week_autocorrelation(*columns(weekly_rows(series.get)))[0].value

    assert lag_one(0.0) == pytest.approx(0.0, abs=0.06)
    assert lag_one(0.6) == pytest.approx(0.6, abs=0.06)


def test_autocorrelation_validates_its_input():
    seasons, days, values = columns(sample())
    with pytest.raises(ComparisonError, match="difference must be finite"):
        week_autocorrelation(seasons, days, [math.inf, *values[1:]])
    with pytest.raises(ComparisonError, match="equal lengths"):
        week_autocorrelation(seasons, days[1:], values)


# --- Integration with compare ---


def test_a_comparison_without_all_ten_seasons_has_no_intervals():
    data = development_data_from_frames(*dev_tables())
    scope = build_scope(data, ["2021-22", "2022-23"])

    def result(run_id, probs):
        table = forecasts(list(scope.match_ids), data.matches(), run_id=run_id, probs=probs)
        return evaluate(align(validate_forecast_table(table), scope, data), data)

    comparison = compare(result("run-a", (0.5, 0.3, 0.2)), result("run-b", (0.4, 0.3, 0.3)))
    with pytest.raises(ComparisonError, match="all ten validation seasons"):
        comparison_intervals(comparison)
    with pytest.raises(ComparisonError, match="all ten validation seasons"):
        comparison_autocorrelation(comparison)
    for function in (comparison_intervals, comparison_autocorrelation):
        with pytest.raises(TypeError, match="use compare"):
            function(comparison.per_match())
