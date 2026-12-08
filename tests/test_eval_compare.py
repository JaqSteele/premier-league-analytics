"""Paired comparison (D-001, D-029; synthetic data only, D-020)."""

import math

import numpy as np
import pytest
from eval_helpers import ROWS, dev_tables, forecasts

from pla.evaluation import (
    METRICS_VERSION,
    Comparison,
    ComparisonError,
    align,
    build_scope,
    compare,
    development_data_from_frames,
    evaluate,
    log_loss_per_match,
    rps_per_match,
    validate_forecast_table,
)

ALL_DEV = ["d1a", "d1b", "d1c", "d1d", "d1e", "d2a", "d2b", "d2c", "d2d"]
OUTCOMES = np.array([0, 1, 2, 1, 0, 2, 1, 0, 2])  # in ALL_DEV order


@pytest.fixture
def data():
    return development_data_from_frames(*dev_tables())


def result(
    data,
    run_id,
    probs=(0.5, 0.3, 0.2),
    overrides=None,
    seasons=("2021-22", "2022-23"),
    match_ids=None,
):
    scope = build_scope(data, list(seasons), match_ids=match_ids)
    table = forecasts(list(scope.match_ids), data.matches(), run_id=run_id, probs=probs)
    for match_id, p in (overrides or {}).items():
        table.loc[table["match_id"] == match_id, ["p_home", "p_draw", "p_away"]] = p
    return evaluate(align(validate_forecast_table(table), scope, data), data)


def test_hand_calculated_differences(data):
    a = result(data, "run-a", probs=(0.5, 0.3, 0.2))
    b = result(data, "run-b", probs=(1 / 3, 1 / 3, 1 / 3))
    c = compare(a, b)
    pa = np.array([[0.5, 0.3, 0.2]] * 9)
    pb = np.array([[1 / 3, 1 / 3, 1 / 3]] * 9)
    d_ll = log_loss_per_match(pa, OUTCOMES) - log_loss_per_match(pb, OUTCOMES)
    d_rps = rps_per_match(pa, OUTCOMES) - rps_per_match(pb, OUTCOMES)
    ll = c.metric("log_loss")
    assert ll.status == "comparable" and ll.role == "selection" and ll.better_when == "lower"
    assert ll.n == 9
    assert ll.mean_difference == pytest.approx(d_ll.mean(), abs=1e-12)
    assert dict(ll.by_season)["2021-22"] == pytest.approx(d_ll[:5].mean(), abs=1e-12)
    assert dict(ll.by_season)["2022-23"] == pytest.approx(d_ll[5:].mean(), abs=1e-12)
    assert c.metric("rps").mean_difference == pytest.approx(d_rps.mean(), abs=1e-12)
    # Accuracy: A picks home every time (3 home wins of 9); uniform gets 1/3 credit each.
    assert c.metric("accuracy").mean_difference == pytest.approx(3 / 9 - 1 / 3, abs=1e-12)
    assert c.metric("accuracy").better_when == "higher"
    for name in ("rps", "brier", "accuracy"):
        assert c.metric(name).role == "diagnostic"
    frame = c.per_match()
    assert list(frame["match_id"]) == ALL_DEV
    assert list(frame.columns) == [
        "match_id",
        "season",
        "match_date",
        "d_log_loss",
        "d_rps",
        "d_brier",
        "d_accuracy",
    ]
    assert np.allclose(frame["d_log_loss"].to_numpy(), d_ll, atol=1e-12, rtol=0)
    assert ll.infinite_counts == (("run-a", 0), ("run-b", 0))


def test_differences_are_antisymmetric(data):
    a = result(data, "run-a", overrides={"d1c": (0.1, 0.1, 0.8)})
    b = result(data, "run-b")
    ab, ba = compare(a, b), compare(b, a)
    for name in ("log_loss", "rps", "brier", "accuracy"):
        assert ab.metric(name).mean_difference == pytest.approx(
            -ba.metric(name).mean_difference, abs=1e-15
        )


@pytest.mark.parametrize(
    ("over_a", "over_b", "counts", "ids"),
    [
        ({"d1c": (1.0, 0.0, 0.0)}, {}, (1, 0), (("d1c",), ())),
        ({}, {"d2d": (0.0, 1.0, 0.0)}, (0, 1), ((), ("d2d",))),
        ({"d1c": (1.0, 0.0, 0.0)}, {"d1c": (0.0, 1.0, 0.0)}, (1, 1), (("d1c",), ("d1c",))),
    ],
)
def test_infinite_log_loss_is_not_comparable(data, over_a, over_b, counts, ids):
    c = compare(result(data, "run-a", overrides=over_a), result(data, "run-b", overrides=over_b))
    ll = c.metric("log_loss")
    assert ll.status == "not_comparable"
    assert ll.mean_difference is None and ll.by_season == ()
    assert ll.infinite_counts == (("run-a", counts[0]), ("run-b", counts[1]))
    assert ll.infinite_match_ids == (("run-a", ids[0]), ("run-b", ids[1]))
    assert "d_log_loss" not in c.per_match().columns
    for name in ("rps", "brier", "accuracy"):
        diagnostic = c.metric(name)
        assert diagnostic.status == "comparable"
        assert math.isfinite(diagnostic.mean_difference)
    assert ll.to_dict()["infinite_match_ids"] == {"run-a": list(ids[0]), "run-b": list(ids[1])}


def test_no_field_ranks_the_runs(data):
    c = compare(result(data, "run-a"), result(data, "run-b", probs=(0.4, 0.3, 0.3)))
    names = {f for m in c.metrics for f in m.to_dict()} | set(vars(c))
    assert not {n for n in names if any(w in n for w in ("winner", "best", "rank", "better_run"))}


def test_pairing_is_by_match_id_not_row_position(data):
    a = result(data, "run-a", overrides={"d1a": (0.9, 0.05, 0.05)})
    b = result(data, "run-b")
    c = compare(a, b)
    reversed_b = b._per_match.iloc[::-1].reset_index(drop=True)  # row order must not matter
    object.__setattr__(b, "_per_match", reversed_b)
    assert compare(a, b).per_match().equals(c.per_match())


def test_identical_run_ids_are_rejected(data):
    with pytest.raises(ComparisonError, match="both results are from run"):
        compare(result(data, "run-a"), result(data, "run-a"))


def test_different_scopes_are_rejected(data):
    a = result(data, "run-a")
    b = result(data, "run-b", seasons=("2021-22",))
    with pytest.raises(ComparisonError, match="different matches"):
        compare(a, b)
    c = result(data, "run-c", seasons=("2021-22",), match_ids=["d1a", "d1b"])
    with pytest.raises(ComparisonError, match="different matches"):
        compare(b, c)


def test_different_snapshots_are_rejected(data):
    changed = [r if r[0] != "d2d" else (*r[:5], 3, 3) for r in ROWS]
    other = development_data_from_frames(*dev_tables(changed))
    with pytest.raises(ComparisonError, match="different data"):
        compare(result(data, "run-a"), result(other, "run-b"))


def test_different_metrics_versions_are_rejected(data):
    a, b = result(data, "run-a"), result(data, "run-b")
    object.__setattr__(b, "metrics_version", "0")
    assert a.metrics_version == METRICS_VERSION
    with pytest.raises(ComparisonError, match="metrics versions differ"):
        compare(a, b)


def test_duplicate_or_missing_per_match_rows_are_rejected(data):
    a, b = result(data, "run-a"), result(data, "run-b")
    duplicated = b._per_match.copy()
    duplicated.loc[1, "match_id"] = duplicated.loc[0, "match_id"]
    object.__setattr__(b, "_per_match", duplicated)
    with pytest.raises(ComparisonError, match="duplicate match_ids in run run-b"):
        compare(a, b)
    b2 = result(data, "run-c")
    object.__setattr__(b2, "_per_match", b2._per_match.iloc[1:])
    with pytest.raises(ComparisonError, match="does not cover its scope exactly"):
        compare(a, b2)


def test_inconsistent_paired_rows_are_rejected(data):
    a, b = result(data, "run-a"), result(data, "run-b")
    changed = b._per_match.copy()
    changed.loc[0, "outcome"] = 2
    object.__setattr__(b, "_per_match", changed)
    with pytest.raises(ComparisonError, match="disagree"):
        compare(a, b)


def test_inputs_must_be_evaluation_results(data):
    with pytest.raises(TypeError, match="EvaluationResult"):
        compare(result(data, "run-a"), {"run_id": "run-b"})


def test_comparison_cannot_be_constructed_directly():
    with pytest.raises(TypeError, match="compare"):
        Comparison("run-a", "run-b", "0" * 64, (), None)
