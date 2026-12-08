"""Scoring aligned forecasts (synthetic data only, D-020)."""

import json
import math

import numpy as np
import pandas as pd
import pytest
from eval_helpers import dev_tables, forecasts

from pla.evaluation import (
    METRICS_VERSION,
    AlignedForecasts,
    AlignmentError,
    EvaluationResult,
    ProvenanceError,
    RunManifest,
    accuracy_per_match,
    align,
    brier_per_match,
    build_scope,
    canonical_json,
    development_data_from_frames,
    evaluate,
    log_loss_per_match,
    rps_per_match,
    score_summary,
    validate_forecast_table,
)

ALL_DEV = ["d1a", "d1b", "d1c", "d1d", "d1e", "d2a", "d2b", "d2c", "d2d"]
OUTCOMES = {
    "d1a": 0,
    "d1b": 1,
    "d1c": 2,
    "d1d": 1,
    "d1e": 0,
    "d2a": 2,
    "d2b": 1,
    "d2c": 0,
    "d2d": 2,
}


@pytest.fixture
def data():
    return development_data_from_frames(*dev_tables())


def run(data, probs_by_match=None, run_id="run-a", manifest=None, seasons=("2021-22", "2022-23")):
    scope = build_scope(data, list(seasons))
    table = forecasts(list(scope.match_ids), data.matches(), run_id=run_id)
    for match_id, probs in (probs_by_match or {}).items():
        table.loc[table["match_id"] == match_id, ["p_home", "p_draw", "p_away"]] = probs
    aligned = align(validate_forecast_table(table), scope, data)
    return evaluate(aligned, data, manifest=manifest)


def test_per_match_scores_equal_the_m21_functions(data):
    result = run(data, {"d1c": (0.2, 0.2, 0.6), "d2b": (0.1, 0.8, 0.1)})
    frame = result.per_match()
    assert list(frame.columns) == [
        "match_id",
        "season",
        "match_date",
        "outcome",
        "log_loss",
        "rps",
        "brier",
        "accuracy",
    ]
    assert list(frame["match_id"]) == ALL_DEV  # sorted by date, then match_id
    assert frame.set_index("match_id")["outcome"].to_dict() == OUTCOMES
    probs = np.array([[0.5, 0.3, 0.2]] * 9)
    probs[ALL_DEV.index("d1c")] = (0.2, 0.2, 0.6)
    probs[ALL_DEV.index("d2b")] = (0.1, 0.8, 0.1)
    outcomes = np.array([OUTCOMES[m] for m in ALL_DEV])
    for name, function in [
        ("log_loss", log_loss_per_match),
        ("rps", rps_per_match),
        ("brier", brier_per_match),
        ("accuracy", accuracy_per_match),
    ]:
        assert np.array_equal(frame[name].to_numpy(), function(probs, outcomes))
    assert frame.loc[0, "log_loss"] == pytest.approx(math.log(2), abs=1e-12)


def test_summaries_equal_score_summary_overall_and_by_season(data):
    result = run(data)
    probs = np.array([[0.5, 0.3, 0.2]] * 9)
    outcomes = np.array([OUTCOMES[m] for m in ALL_DEV])
    assert result.overall == score_summary(probs, outcomes)
    assert set(result.by_season) == {"2021-22", "2022-23"}
    assert result.by_season["2021-22"] == score_summary(probs[:5], outcomes[:5])
    assert result.by_season["2022-23"] == score_summary(probs[5:], outcomes[5:])
    assert result.overall["n_log_loss_infinite"] == 0
    assert result.infinite_log_loss_match_ids == ()


def test_infinite_log_losses_are_reported(data):
    result = run(data, {"d1c": (1.0, 0.0, 0.0), "d2d": (0.0, 1.0, 0.0)})
    assert result.infinite_log_loss_match_ids == ("d1c", "d2d")
    assert result.overall["log_loss"] == math.inf
    assert result.overall["n_log_loss_infinite"] == 2
    assert result.by_season["2021-22"]["n_log_loss_infinite"] == 1


def test_evaluation_is_deterministic(data):
    a, b = run(data), run(data)
    assert a.per_match().equals(b.per_match())
    assert a.overall == b.overall and a.by_season == b.by_season
    assert a.to_record() == b.to_record()


def test_returned_values_are_copies(data):
    result = run(data)
    frame = result.per_match()
    frame.loc[0, "log_loss"] = 99.0
    summary = result.overall
    summary["log_loss"] = 99.0
    seasons = result.by_season
    seasons["2021-22"]["log_loss"] = 99.0
    assert result.per_match().loc[0, "log_loss"] != 99.0
    assert result.overall["log_loss"] != 99.0
    assert result.by_season["2021-22"]["log_loss"] != 99.0


def test_scope_and_snapshot_are_carried(data):
    result = run(data, seasons=("2022-23",))
    assert result.scope.match_ids == ("d2a", "d2b", "d2c", "d2d")
    assert result.data_snapshot_sha256 == data.snapshot_sha256
    assert result.metrics_version == METRICS_VERSION == "1"


def test_record_format(data):
    m = RunManifest.create(
        run_id="run-a",
        model_id="uniform",
        model_version="1",
        config={"k": 1},
        data_snapshot_sha256=data.snapshot_sha256,
        created_at_utc="2026-12-08T00:00:00+00:00",
    )
    record = run(data, {"d1c": (1.0, 0.0, 0.0)}, manifest=m).to_record()
    assert record["record_format"] == "pla.evaluation.record/1"
    assert record["run_id"] == "run-a"
    assert record["manifest"]["config"] == {"k": 1}
    assert record["scope"]["n_matches"] == 9
    assert record["overall"]["log_loss"] == "+inf"
    assert record["by_season"]["2022-23"]["log_loss"] != "+inf"
    assert record["infinite_log_loss_match_ids"] == ["d1c"]
    assert json.loads(canonical_json(record)) == record
    assert "per_match" not in record


def test_record_without_manifest(data):
    assert run(data).to_record()["manifest"] is None


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"run_id": "run-b"}, "run_id"),
        ({"data_snapshot_sha256": "b" * 64}, "data_snapshot_sha256"),
    ],
)
def test_manifest_must_match_the_evaluation(data, override, message):
    values = {
        "run_id": "run-a",
        "model_id": "m",
        "model_version": "1",
        "config": {},
        "data_snapshot_sha256": data.snapshot_sha256,
        **override,
    }
    with pytest.raises(ProvenanceError, match=message):
        run(data, manifest=RunManifest.create(**values))


def test_manifest_metrics_version_must_match(data):
    good = RunManifest.create(
        run_id="run-a",
        model_id="m",
        model_version="1",
        config={},
        data_snapshot_sha256=data.snapshot_sha256,
    )
    stale = RunManifest(**{**good.__dict__, "metrics_version": "0"})
    with pytest.raises(ProvenanceError, match="metrics_version"):
        run(data, manifest=stale)


def test_evaluating_against_different_data_is_rejected(data):
    scope = build_scope(data, ["2021-22"])
    aligned = align(
        validate_forecast_table(forecasts(list(scope.match_ids), data.matches())), scope, data
    )
    rows = dev_tables()
    rows[1].loc[0, "home_goals"] = 7
    other = development_data_from_frames(*rows)
    with pytest.raises(AlignmentError, match="different data"):
        evaluate(aligned, other)


def test_inputs_must_be_validated_objects(data):
    with pytest.raises(TypeError, match="AlignedForecasts"):
        evaluate(forecasts(["d1a"], data.matches()), data)
    scope = build_scope(data, ["2021-22"])
    aligned = align(
        validate_forecast_table(forecasts(list(scope.match_ids), data.matches())), scope, data
    )
    with pytest.raises(TypeError, match="DevelopmentData"):
        evaluate(aligned, dev_tables())
    with pytest.raises(TypeError, match="RunManifest"):
        evaluate(aligned, data, manifest={"run_id": "run-a"})


def test_result_cannot_be_constructed_directly(data):
    with pytest.raises(TypeError, match="evaluate"):
        EvaluationResult("run-a", None, "1", None, None, {}, {}, ())


# --- evaluate checks coverage itself (audit D2) ---
# These objects are built without running AlignedForecasts' own checks, to simulate a corrupted
# or forged object; evaluate must still refuse to score it.


def corrupted(aligned, *, scope=None, frame=None):
    forged = object.__new__(AlignedForecasts)
    object.__setattr__(forged, "run_id", aligned.run_id)
    object.__setattr__(forged, "scope", aligned.scope if scope is None else scope)
    object.__setattr__(forged, "_frame", aligned.frame() if frame is None else frame)
    return forged


@pytest.fixture
def aligned_2122(data):
    scope = build_scope(data, ["2021-22"])
    table = validate_forecast_table(forecasts(list(scope.match_ids), data.matches()))
    return align(table, scope, data)


def test_scope_that_does_not_match_the_forecasts_is_refused(data, aligned_2122):
    # The audit case: a one-match scope attached to five aligned forecasts.
    small = build_scope(data, ["2021-22"], match_ids=["d1a"])
    with pytest.raises(AlignmentError, match="outside the scope; 4 affected"):
        evaluate(corrupted(aligned_2122, scope=small), data)


def test_missing_aligned_rows_are_refused(data, aligned_2122):
    frame = aligned_2122.frame().iloc[1:]
    with pytest.raises(
        AlignmentError, match=r"missing from aligned forecasts; 1 affected: \[d1a\]"
    ):
        evaluate(corrupted(aligned_2122, frame=frame), data)


def test_extra_aligned_rows_are_refused(data, aligned_2122):
    other = align(
        validate_forecast_table(forecasts(["d2a", "d2b", "d2c", "d2d"], data.matches())),
        build_scope(data, ["2022-23"]),
        data,
    ).frame()
    frame = pd.concat([aligned_2122.frame(), other.iloc[:1]], ignore_index=True)
    with pytest.raises(AlignmentError, match=r"outside the scope; 1 affected: \[d2a\]"):
        evaluate(corrupted(aligned_2122, frame=frame), data)


def test_duplicate_aligned_rows_are_refused(data, aligned_2122):
    frame = pd.concat([aligned_2122.frame(), aligned_2122.frame().iloc[:1]], ignore_index=True)
    with pytest.raises(AlignmentError, match=r"duplicate match_ids in aligned forecasts"):
        evaluate(corrupted(aligned_2122, frame=frame), data)


@pytest.mark.parametrize("bad", ["", None, 5])
def test_invalid_aligned_match_ids_are_refused(data, aligned_2122, bad):
    frame = aligned_2122.frame()
    frame["match_id"] = frame["match_id"].astype(object)
    frame.loc[0, "match_id"] = bad
    with pytest.raises(AlignmentError):
        evaluate(corrupted(aligned_2122, frame=frame), data)


def test_record_always_matches_the_scored_rows(data, aligned_2122):
    result = evaluate(aligned_2122, data)
    record = result.to_record()
    assert record["scope"]["n_matches"] == len(result.per_match()) == result.overall["n"]
