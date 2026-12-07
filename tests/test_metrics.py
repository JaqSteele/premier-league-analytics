"""1X2 metrics (D-001): hand-calculated values and strict validation (synthetic values only, D-020).

Expected values are calculated by hand from the definitions in docs/metrics.md.
"""

import math
import warnings

import numpy as np
import pytest

from pla.evaluation import (
    METRICS_VERSION,
    SUM_TOL,
    EvaluationInputError,
    accuracy_per_match,
    brier_per_match,
    log_loss_per_match,
    mean_score,
    rps_per_match,
    score_summary,
    validate_forecasts,
)

VALUE_TOL = 1e-12
ORDER_TOL = 1e-15
THIRD = 1.0 / 3.0
UNIFORM = [THIRD, THIRD, THIRD]
PER_MATCH = {
    "log_loss": log_loss_per_match,
    "rps": rps_per_match,
    "brier": brier_per_match,
    "accuracy": accuracy_per_match,
}

# (probabilities H, D, A), outcome, log loss, RPS, Brier, accuracy credit
HAND_CALCULATED = [
    ([0.5, 0.3, 0.2], 0, math.log(2), 0.145, 0.38, 1.0),
    ([0.5, 0.3, 0.2], 1, -math.log(0.3), 0.145, 0.78, 0.0),
    ([0.5, 0.3, 0.2], 2, math.log(5), 0.445, 0.98, 0.0),
    (UNIFORM, 0, math.log(3), 5 / 18, 2 / 3, THIRD),
    (UNIFORM, 1, math.log(3), 1 / 9, 2 / 3, THIRD),
    (UNIFORM, 2, math.log(3), 5 / 18, 2 / 3, THIRD),
    ([0.6, 0.3, 0.1], 0, -math.log(0.6), 0.085, 0.26, 1.0),
    ([0.6, 0.1, 0.3], 0, -math.log(0.6), 0.125, 0.26, 1.0),
    ([1.0, 0.0, 0.0], 0, 0.0, 0.0, 0.0, 1.0),
    ([1.0, 0.0, 0.0], 1, math.inf, 0.5, 2.0, 0.0),
    ([1.0, 0.0, 0.0], 2, math.inf, 1.0, 2.0, 0.0),
    ([0.4, 0.4, 0.2], 0, -math.log(0.4), 0.2, 0.56, 0.5),
    ([0.4, 0.4, 0.2], 1, -math.log(0.4), 0.1, 0.56, 0.5),
    ([0.4, 0.4, 0.2], 2, -math.log(0.2), 0.4, 0.96, 0.0),
]


def assert_close(actual, expected, tol=VALUE_TOL):
    if math.isinf(expected):
        assert actual == expected
    else:
        assert abs(actual - expected) <= tol, (actual, expected)


@pytest.mark.parametrize(
    ("probs", "outcome", "log_loss", "rps", "brier", "accuracy"), HAND_CALCULATED
)
def test_hand_calculated_per_match_values(probs, outcome, log_loss, rps, brier, accuracy):
    expected = {"log_loss": log_loss, "rps": rps, "brier": brier, "accuracy": accuracy}
    for name, function in PER_MATCH.items():
        result = function([probs], [outcome])
        assert result.shape == (1,)
        assert result.dtype == np.float64
        assert_close(float(result[0]), expected[name])


def test_hand_calculated_values_also_hold_as_one_batch():
    probs = [row[0] for row in HAND_CALCULATED]
    outcomes = [row[1] for row in HAND_CALCULATED]
    for column, name in enumerate(PER_MATCH, start=2):
        result = PER_MATCH[name](probs, outcomes)
        for value, row in zip(result, HAND_CALCULATED, strict=True):
            assert_close(float(value), row[column])


def test_metric_ranges_on_extreme_forecasts():
    probs = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
    outcomes = [2, 0, 1]  # confident and wrong, then confident and right
    assert rps_per_match(probs, outcomes).tolist() == [1.0, 1.0, 0.0]
    assert brier_per_match(probs, outcomes).tolist() == [2.0, 2.0, 0.0]


def test_perfect_prediction_log_loss_is_positive_zero():
    for outcome in (0, 1, 2):
        probs = np.zeros((1, 3))
        probs[0, outcome] = 1.0
        value = float(log_loss_per_match(probs, [outcome])[0])
        assert value == 0.0
        assert math.copysign(1.0, value) == 1.0


def test_zero_observed_probability_gives_infinity_without_a_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = log_loss_per_match([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]], [1, 2])
    assert result.tolist() == [math.inf, math.inf]


def test_zero_on_an_unobserved_outcome_is_finite():
    assert_close(float(log_loss_per_match([[0.5, 0.5, 0.0]], [0])[0]), math.log(2))


def test_rps_rewards_probability_near_the_outcome_where_log_loss_and_brier_do_not():
    near = [[0.6, 0.3, 0.1]]
    far = [[0.6, 0.1, 0.3]]
    assert log_loss_per_match(near, [0])[0] == log_loss_per_match(far, [0])[0]
    assert abs(brier_per_match(near, [0])[0] - brier_per_match(far, [0])[0]) <= VALUE_TOL
    assert rps_per_match(near, [0])[0] < rps_per_match(far, [0])[0]


def test_rps_depends_on_the_draw_being_in_the_middle():
    probs = np.array([[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.1, 0.1, 0.8]])
    outcomes = np.array([1, 0, 2])
    reversed_rps = rps_per_match(probs[:, ::-1], 2 - outcomes)
    assert np.all(np.abs(rps_per_match(probs, outcomes) - reversed_rps) <= ORDER_TOL)
    # Draw moved out of the middle (order H, A, D): a different, wrong score.
    wrong = rps_per_match([[0.5, 0.2, 0.3]], [2])[0]
    assert_close(float(wrong), 0.37)
    assert_close(float(rps_per_match([[0.5, 0.3, 0.2]], [1])[0]), 0.145)


def test_rps_uses_home_plus_draw_not_one_minus_away():
    # Row sums to 1 + 5e-10 (within SUM_TOL). With F2 = p_H + p_D = 0.8 + 5e-10 and outcome A,
    # RPS = (0.5^2 + (0.8 + 5e-10)^2) / 2; using 1 - p_A = 0.8 would lose the 5e-10.
    probs = [[0.5, 0.3 + 5e-10, 0.2]]
    f2 = 0.5 + (0.3 + 5e-10)
    expected = (0.5**2 + f2**2) / 2
    assert float(rps_per_match(probs, [2])[0]) == expected
    assert expected != (0.5**2 + 0.8**2) / 2


def test_exact_ties_share_accuracy_credit():
    assert accuracy_per_match([UNIFORM] * 3, [0, 1, 2]).tolist() == [THIRD] * 3
    assert accuracy_per_match([[0.4, 0.4, 0.2]] * 3, [0, 1, 2]).tolist() == [0.5, 0.5, 0.0]
    assert accuracy_per_match([[0.2, 0.4, 0.4]], [2]).tolist() == [0.5]


def test_near_ties_are_not_ties():
    nudged = float(np.nextafter(0.4, 1.0))
    probs = [[0.4, nudged, 0.2]] * 2
    assert accuracy_per_match(probs, [0, 1]).tolist() == [0.0, 1.0]


def test_mean_of_hand_calculated_rows():
    probs = [[0.5, 0.3, 0.2]] * 3
    outcomes = [0, 1, 2]
    summary = score_summary(probs, outcomes)
    assert summary["n"] == 3
    assert_close(summary["log_loss"], (math.log(2) - math.log(0.3) + math.log(5)) / 3)
    assert_close(summary["log_loss"], 1.168852632, tol=1e-9)
    assert_close(summary["rps"], 0.245)
    assert_close(summary["brier"], 0.713333333333333)
    assert_close(summary["accuracy"], THIRD)
    assert summary["n_log_loss_infinite"] == 0
    assert summary["metrics_version"] == METRICS_VERSION == "1"


def test_summary_is_the_mean_of_the_per_match_scores():
    probs = [[0.5, 0.3, 0.2], UNIFORM, [0.6, 0.1, 0.3], [0.4, 0.4, 0.2]]
    outcomes = [2, 1, 0, 1]
    summary = score_summary(probs, outcomes)
    for name, function in PER_MATCH.items():
        assert summary[name] == mean_score(function(probs, outcomes))


def test_summary_reports_infinite_log_losses():
    probs = [[0.5, 0.3, 0.2], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    summary = score_summary(probs, [0, 1, 1])
    assert summary["log_loss"] == math.inf
    assert summary["n_log_loss_infinite"] == 2
    assert_close(summary["rps"], (0.145 + 0.5 + 0.5) / 3)
    assert_close(summary["brier"], (0.38 + 2.0 + 2.0) / 3)
    assert summary["accuracy"] == 0.0 + 1.0 / 3


def test_summary_keys():
    assert set(score_summary([UNIFORM], [0])) == {
        "n",
        "log_loss",
        "n_log_loss_infinite",
        "rps",
        "brier",
        "accuracy",
        "metrics_version",
    }


def test_mean_score_is_the_arithmetic_mean():
    assert mean_score([1.0, 2.0, 6.0]) == 3.0
    assert mean_score(np.array([0.1] * 10)) == 0.1
    assert mean_score([4]) == 4.0
    assert isinstance(mean_score(np.array([1.0], dtype=np.float32)), float)


def test_mean_score_propagates_positive_infinity():
    assert mean_score([0.5, math.inf, 1.0]) == math.inf
    assert mean_score([math.inf, math.inf]) == math.inf


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ([0.5, math.nan], "must not be NaN"),
        ([0.5, -math.inf], "must not be -inf"),
        ([math.inf, -math.inf], "must not be -inf"),
        ([], "must not be empty"),
        ([[0.5]], "1-dimensional"),
        ([True, 0.5], "integers or floats"),
        (np.array([True]), "integer or float dtype"),
        (["0.5"], "integers or floats"),
        (bytearray(b"\x01\x02"), "numeric array or sequence"),
        (memoryview(np.array([1.0, 2.0])), "numeric array or sequence"),
        (np.ma.array([1.0, 2.0]), "masked arrays are not accepted"),
        (np.ma.array([1.0, 9.0], mask=[False, True]), "masked arrays are not accepted"),
        ([1.0, memoryview(b"\x01")], "nested memoryview"),
    ],
)
def test_mean_score_rejects_invalid_input(values, message):
    with pytest.raises(EvaluationInputError, match=message):
        mean_score(values)


def test_failing_mean_score_rows_are_named():
    with pytest.raises(EvaluationInputError, match=r"1 row\(s\).*\[2\]"):
        mean_score([0.1, 0.2, math.nan])


def test_mean_score_overflow_raises_a_validation_error():
    values = [1e308, 1e308]  # finite, but their sum exceeds the float64 maximum
    with pytest.raises(
        EvaluationInputError, match="per_match: finite scores could not be aggregated safely"
    ):
        mean_score(values)
    assert values == [1e308, 1e308]


def test_mean_score_large_finite_values_are_not_clipped():
    assert mean_score([1e308, -1e308, 1e308]) == 1e308 / 3


@pytest.mark.parametrize(
    ("probs", "message"),
    [
        ([[math.nan, 0.5, 0.5]], "finite"),
        ([[math.inf, 0.0, 0.0]], "finite"),
        ([[-math.inf, 1.0, 1.0]], "finite"),
        ([[-0.1, 0.6, 0.5]], r"within \[0, 1\]"),
        ([[1.2, -0.1, -0.1]], r"within \[0, 1\]"),
        ([[-1e-17, 0.5, 0.5]], r"within \[0, 1\]"),
        ([[0.5, 0.3, 0.18]], "sum to 1 within 1e-09"),
        ([[0.5 + 2e-9, 0.3, 0.2]], "sum to 1 within 1e-09"),
        ([[0.5, 0.5, 0.5]], "sum to 1"),
        ([[True, False, False]], "integers or floats"),
        (np.array([[True, False, False]]), "integer or float dtype"),
        ([["0.5", "0.3", "0.2"]], "integers or floats"),
        (np.array([[0.5, 0.3, 0.2]], dtype=object), "integer or float dtype"),
        (np.array([[0.5 + 0j, 0.3, 0.2]]), "integer or float dtype"),
        ([[0.5, 0.3, None]], "integers or floats"),
        ([[0.5, 0.5]], r"shape \(n, 3\)"),
        ([[0.25, 0.25, 0.25, 0.25]], r"shape \(n, 3\)"),
        ([0.5, 0.3, 0.2], "2-dimensional"),
        (np.empty((0, 3)), "must not be empty"),
        ([[0.5, 0.3, 0.2], [0.5, 0.3]], "could not be read|integers or floats"),
        (memoryview(np.array([[1.0, 0.0, 0.0]])), "numeric array or sequence"),
        (bytearray(b"\x01\x00\x00"), "numeric array or sequence"),
        ([bytearray(b"\x01\x00\x00")], "nested bytearray"),
        (np.ma.array([[0.5, 0.3, 0.2]]), "masked arrays are not accepted"),
        ([np.ma.array([0.5, 0.3, 0.2], mask=[True, True, True])], "nested MaskedArray"),
    ],
)
def test_invalid_probabilities_are_rejected(probs, message):
    outcomes = [0] * (len(probs) if len(probs) else 1)
    with pytest.raises(EvaluationInputError, match=message):
        validate_forecasts(probs, outcomes)


def test_failing_probability_rows_are_named():
    probs = [[0.5, 0.3, 0.2]] * 8
    for row in (1, 2, 4, 5, 6, 7):
        probs[row] = [0.5, 0.3, 0.1]
    with pytest.raises(
        EvaluationInputError,
        match=r"probs: .*6 row\(s\) fail; first row indices: \[1, 2, 4, 5, 6, \.\.\.\]",
    ):
        validate_forecasts(probs, [0] * 8)


def test_masked_probabilities_are_rejected_not_scored():
    # Row 1 is hidden by the mask; np.asarray would drop the mask and score it as a valid row.
    probs = np.ma.array([[0.5, 0.3, 0.2], [0.2, 0.3, 0.5]], mask=[[False] * 3, [True] * 3])
    for function in [*PER_MATCH.values(), score_summary, validate_forecasts]:
        with pytest.raises(EvaluationInputError, match="probs: masked arrays are not accepted"):
            function(probs, [0, 0])


def test_bytes_like_probabilities_are_rejected_not_scored():
    # A 2-D memoryview converts to a valid-looking (1, 3) probability array.
    probs = memoryview(np.array([[1.0, 0.0, 0.0]]))
    for function in [*PER_MATCH.values(), score_summary, validate_forecasts]:
        with pytest.raises(
            EvaluationInputError, match="probs: must be a numeric array or sequence"
        ):
            function(probs, [0])


def test_row_sum_tolerance_accepts_rounding_error():
    assert sum([0.7, 0.2, 0.1]) != 1.0  # 0.9999999999999999 in float64
    validate_forecasts([[0.7, 0.2, 0.1]], [0])
    validate_forecasts([[0.5 + 5e-10, 0.3, 0.2]], [0])
    assert SUM_TOL == 1e-9


def test_probabilities_are_not_renormalised():
    probs = [[0.5 + 5e-10, 0.3, 0.2]]
    p, _ = validate_forecasts(probs, [0])
    assert p[0, 0] == 0.5 + 5e-10
    assert float(log_loss_per_match(probs, [0])[0]) == -math.log(0.5 + 5e-10)


def test_integer_and_low_precision_probabilities_are_accepted_as_float64():
    p, o = validate_forecasts(np.array([[1, 0, 0]], dtype=np.int64), [0.0])
    assert p.dtype == np.float64 and o.dtype == np.int64
    p, _ = validate_forecasts(np.array([[0.5, 0.25, 0.25]], dtype=np.float32), [0])
    assert p.dtype == np.float64


@pytest.mark.parametrize(
    ("outcomes", "message"),
    [
        ([3], "0 \\(home win\\)"),
        ([-1], "0 \\(home win\\)"),
        ([1.5], "whole numbers"),
        ([math.nan], "finite"),
        ([True], "integers or floats"),
        (np.array([False]), "integer or float dtype"),
        (["H"], "integers or floats"),
        ([0, 1], "same number of rows"),
        ([], "must not be empty"),
        (np.ma.array([0]), "masked arrays are not accepted"),
        (bytearray(b"\x00"), "numeric array or sequence"),
    ],
)
def test_invalid_outcomes_are_rejected(outcomes, message):
    with pytest.raises(EvaluationInputError, match=message):
        validate_forecasts([[0.5, 0.3, 0.2]], outcomes)


@pytest.mark.parametrize("function", list(PER_MATCH.values()))
def test_every_metric_validates_its_inputs(function):
    with pytest.raises(EvaluationInputError):
        function([[0.5, 0.3, 0.1]], [0])
    with pytest.raises(EvaluationInputError):
        function([[0.5, 0.3, 0.2]], [True])
    with pytest.raises(EvaluationInputError):
        function(np.empty((0, 3)), np.empty(0, dtype=np.int64))


def _batch(seed=7, n=200):
    rng = np.random.default_rng(seed)
    probs = rng.dirichlet([2.0, 1.5, 2.0], size=n)
    outcomes = rng.integers(0, 3, size=n)
    return probs, outcomes


def test_results_are_deterministic():
    probs, outcomes = _batch()
    first = score_summary(probs, outcomes)
    second = score_summary(probs.copy(), outcomes.copy())
    assert first == second
    for function in PER_MATCH.values():
        assert np.array_equal(function(probs, outcomes), function(probs, outcomes))


def test_row_order_does_not_change_the_means():
    probs, outcomes = _batch()
    order = np.random.default_rng(11).permutation(len(outcomes))
    original = score_summary(probs, outcomes)
    shuffled = score_summary(probs[order], outcomes[order])
    for name in PER_MATCH:
        assert abs(original[name] - shuffled[name]) <= ORDER_TOL


def test_inputs_are_not_modified_and_outputs_are_new_arrays():
    probs, outcomes = _batch(n=20)
    probs[0] = [1.0, 0.0, 0.0]
    outcomes[0] = 2  # infinite log loss on row 0
    probs_before, outcomes_before = probs.copy(), outcomes.copy()
    for function in PER_MATCH.values():
        result = function(probs, outcomes)
        assert not np.shares_memory(result, probs)
        assert not np.shares_memory(result, outcomes)
    score_summary(probs, outcomes)
    p, o = validate_forecasts(probs, outcomes)
    assert not np.shares_memory(p, probs)
    assert not np.shares_memory(o, outcomes)
    p[:] = 0.0
    o[:] = 0
    assert np.array_equal(probs, probs_before)
    assert np.array_equal(outcomes, outcomes_before)


def test_list_inputs_are_not_modified():
    probs = [[0.5, 0.3, 0.2]]
    outcomes = [1]
    score_summary(probs, outcomes)
    assert probs == [[0.5, 0.3, 0.2]]
    assert outcomes == [1]
