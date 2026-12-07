"""Outcome encoding and outcome-index validation (synthetic values only, D-020)."""

import numpy as np
import pytest

from pla.evaluation import (
    AWAY,
    DRAW,
    HOME,
    OUTCOMES,
    EvaluationInputError,
    as_outcome_index,
    outcome_index,
)


def test_outcome_order_is_home_draw_away():
    assert OUTCOMES == ("H", "D", "A")
    assert (HOME, DRAW, AWAY) == (0, 1, 2)


def test_goals_convert_to_outcomes():
    result = outcome_index([2, 1, 0], [0, 1, 3])
    assert result.tolist() == [HOME, DRAW, AWAY]
    assert result.dtype == np.int64


def test_goals_accept_whole_floats_and_numpy_integers():
    result = outcome_index(np.array([3.0, 0.0], dtype=np.float64), np.array([3, 1], dtype=np.uint8))
    assert result.tolist() == [DRAW, AWAY]


def test_goals_do_not_modify_inputs():
    home = np.array([1, 2])
    away = np.array([1, 0])
    outcome_index(home, away)
    assert home.tolist() == [1, 2]
    assert away.tolist() == [1, 0]


@pytest.mark.parametrize(
    ("home", "away", "message"),
    [
        ([-1, 0], [0, 0], "goals must be >= 0"),
        ([1.5], [0], "whole numbers"),
        ([float("nan")], [0], "finite"),
        ([float("inf")], [0], "finite"),
        ([True], [0], "integers or floats"),
        (np.array([True]), [0], "integer or float dtype"),
        (["1"], [0], "integers or floats"),
        ([1, 2], [1], "same length"),
        ([], [], "must not be empty"),
        ([[1, 2]], [[0, 0]], "1-dimensional"),
        (bytearray(b"\x01"), [0], "numeric array or sequence"),
        ([1], memoryview(bytes([0])), "numeric array or sequence"),
        (np.ma.array([1, 2]), [0, 0], "masked arrays are not accepted"),
        ([1, 2], np.ma.array([0, 5], mask=[False, True]), "masked arrays are not accepted"),
        ([np.ma.array([1, 2])], [0, 0], "nested MaskedArray"),
    ],
)
def test_invalid_goals_are_rejected(home, away, message):
    with pytest.raises(EvaluationInputError, match=message):
        outcome_index(home, away)


def test_failing_goal_rows_are_named():
    with pytest.raises(EvaluationInputError, match=r"away_goals.*1 row\(s\).*\[2\]"):
        outcome_index([0, 0, 0], [0, 1, -2])


@pytest.mark.parametrize(
    "values",
    [
        [0, 1, 2],
        [0.0, 1.0, 2.0],
        np.array([0, 1, 2], dtype=np.int8),
        np.array([0, 1, 2], dtype=np.uint8),
        np.array([0.0, 1.0, 2.0], dtype=np.float32),
        [np.int64(0), np.float64(1.0), 2],
    ],
)
def test_valid_outcome_indices_become_int64(values):
    result = as_outcome_index(values)
    assert result.tolist() == [0, 1, 2]
    assert result.dtype == np.int64


def test_outcome_index_returns_a_copy():
    values = np.array([0, 1, 2], dtype=np.int64)
    result = as_outcome_index(values)
    result[0] = 2
    assert values.tolist() == [0, 1, 2]


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ([3], "0 \\(home win\\), 1 \\(draw\\) or 2 \\(away win\\)"),
        ([-1], "0 \\(home win\\)"),
        ([1.5], "whole numbers"),
        ([float("nan")], "finite"),
        ([float("inf")], "finite"),
        ([True], "integers or floats"),
        ([True, 0], "integers or floats"),
        ([np.bool_(False)], "integers or floats"),
        (np.array([True, False]), "integer or float dtype"),
        (["1"], "integers or floats"),
        (["H", "D"], "integers or floats"),
        ("H", "numeric array"),
        (b"\x00", "numeric array"),
        (np.array(["H"]), "integer or float dtype"),
        (np.array([1 + 0j]), "integer or float dtype"),
        (np.array([1, 2], dtype=object), "integer or float dtype"),
        ([None], "integers or floats"),
        ([], "must not be empty"),
        (np.empty(0, dtype=np.int64), "must not be empty"),
        ([[0, 1]], "1-dimensional"),
        (1, "1-dimensional"),
        (bytearray(b"\x00\x01\x02"), "numeric array or sequence"),
        (memoryview(bytes([0, 1, 2])), "numeric array or sequence"),
        (np.ma.array([0, 1, 2]), "masked arrays are not accepted"),
        (np.ma.array([0, 1, 2], mask=[False, True, False]), "masked arrays are not accepted"),
        ([bytearray(b"\x00"), 1], "nested bytearray"),
        ((0, memoryview(b"\x01")), "nested memoryview"),
        ([np.ma.array([0, 1])], "nested MaskedArray"),
    ],
)
def test_invalid_outcome_indices_are_rejected(values, message):
    with pytest.raises(EvaluationInputError, match=message):
        as_outcome_index(values)


def test_failing_outcome_rows_are_named():
    with pytest.raises(EvaluationInputError, match=r"outcomes.*2 row\(s\).*\[1, 3\]"):
        as_outcome_index([0, 5, 1, -1])


def test_error_is_a_value_error():
    assert issubclass(EvaluationInputError, ValueError)
