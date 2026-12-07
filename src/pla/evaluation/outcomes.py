"""1X2 outcome encoding: the fixed outcome order and strict conversion to outcome indices.

The order is fixed everywhere in the evaluation code: home win, draw, away win. Probability
columns and outcome indices both follow it, and the ranked probability score depends on it.
"""

from __future__ import annotations

import numpy as np

from pla.evaluation.errors import EvaluationInputError

OUTCOMES: tuple[str, str, str] = ("H", "D", "A")
HOME = 0
DRAW = 1
AWAY = 2

_MAX_ROWS_SHOWN = 5


def _fail(name: str, rule: str, mask: np.ndarray | None = None) -> EvaluationInputError:
    """Build an error naming the input, the rule and (if given) the failing rows."""
    message = f"{name}: {rule}"
    if mask is not None:
        rows = np.flatnonzero(mask)
        shown = ", ".join(str(int(r)) for r in rows[:_MAX_ROWS_SHOWN])
        more = ", ..." if rows.size > _MAX_ROWS_SHOWN else ""
        message += f"; {rows.size} row(s) fail; first row indices: [{shown}{more}]"
    return EvaluationInputError(message)


def _is_plain_number(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return False
    return isinstance(value, (int, float, np.integer, np.floating))


_NESTED_REJECTED = (bytearray, memoryview, np.ma.MaskedArray)


def _first_nested_rejected(values: list | tuple) -> object | None:
    """The first bytes-like object or masked array nested anywhere inside lists or tuples."""
    stack = list(values)
    while stack:
        item = stack.pop()
        if isinstance(item, _NESTED_REJECTED):
            return item
        if isinstance(item, (list, tuple)):
            stack.extend(item)
    return None


def _real_array(values: object, name: str, ndim: int) -> np.ndarray:
    """Return `values` as an integer or float NumPy array with `ndim` dimensions and >= 1 row.

    Booleans, strings, bytes-like inputs (bytes, bytearray, memoryview), NumPy masked arrays,
    complex numbers and object arrays are rejected, including bytes-like objects and masked arrays
    nested inside lists or tuples. Masked arrays are rejected even when nothing is masked, because
    conversion would silently discard the mask. Python sequences are checked element by element
    before conversion, because NumPy silently turns a mixed list such as ``[True, 0]`` into
    integers. The returned array may share memory with `values`; callers never write to it.
    """
    if isinstance(values, (str, bytes, bytearray, memoryview)):
        raise _fail(name, f"must be a numeric array or sequence, got {type(values).__name__}")
    if isinstance(values, np.ma.MaskedArray):
        raise _fail(
            name,
            "masked arrays are not accepted, even with nothing masked, because conversion "
            "would discard the mask; pass a plain array without hidden values",
        )
    if isinstance(values, (list, tuple)):
        nested = _first_nested_rejected(values)
        if nested is not None:
            raise _fail(
                name,
                f"found a nested {type(nested).__name__}; bytes-like inputs and masked arrays "
                "are not accepted inside sequences either",
            )
    if not isinstance(values, np.ndarray) and not hasattr(values, "__array__"):
        try:
            elements = np.asarray(values, dtype=object)
        except ValueError as exc:
            raise _fail(name, f"could not be read as an array ({exc})") from None
        for element in elements.flat:
            if not _is_plain_number(element):
                raise _fail(
                    name,
                    "values must be integers or floats; "
                    f"found {type(element).__name__} {element!r}",
                )
    try:
        array = np.asarray(values)
    except (ValueError, OverflowError) as exc:
        raise _fail(name, f"could not be read as an array ({exc})") from None
    if array.dtype.kind not in "iuf":
        raise _fail(name, f"must have an integer or float dtype, got {array.dtype}")
    if array.ndim != ndim:
        raise _fail(name, f"must be {ndim}-dimensional, got shape {array.shape}")
    if array.shape[0] < 1:
        raise _fail(name, "must not be empty")
    return array


def _whole_number_array(values: object, name: str) -> np.ndarray:
    """A 1-D, non-empty array of finite whole numbers (in its own integer or float dtype)."""
    array = _real_array(values, name, ndim=1)
    if array.dtype.kind == "f":
        finite = np.isfinite(array)
        if not finite.all():
            raise _fail(name, "values must be finite (no NaN or infinity)", ~finite)
        whole = array == np.floor(array)
        if not whole.all():
            raise _fail(name, "values must be whole numbers", ~whole)
    return array


def as_outcome_index(values: object, *, name: str = "outcomes") -> np.ndarray:
    """Validate outcome indices (0 = H, 1 = D, 2 = A) and return them as a new int64 array.

    Integer and float values are accepted only if finite, whole-valued and in {0, 1, 2}.
    Booleans, strings (including labels such as "H"), fractional values and other types raise
    `EvaluationInputError`. The input must be 1-D and non-empty.
    """
    array = _whole_number_array(values, name)
    valid = (array >= HOME) & (array <= AWAY)
    if not valid.all():
        raise _fail(name, "values must be 0 (home win), 1 (draw) or 2 (away win)", ~valid)
    return array.astype(np.int64)


def outcome_index(home_goals: object, away_goals: object) -> np.ndarray:
    """Convert full-time goals to outcome indices: home > away is H, equal is D, less is A.

    Goals must be finite whole numbers >= 0, in 1-D, non-empty inputs of equal length.
    Returns a new int64 array.
    """
    home = _whole_number_array(home_goals, "home_goals")
    away = _whole_number_array(away_goals, "away_goals")
    for name, goals in (("home_goals", home), ("away_goals", away)):
        negative = goals < 0
        if negative.any():
            raise _fail(name, "goals must be >= 0", negative)
    if home.shape != away.shape:
        raise _fail(
            "home_goals/away_goals",
            f"must have the same length, got {home.shape[0]} and {away.shape[0]}",
        )
    result = np.full(home.shape, AWAY, dtype=np.int64)
    result[home == away] = DRAW
    result[home > away] = HOME
    return result
