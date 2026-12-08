"""Walk-forward driver (D-023, D-032, D-033). Synthetic data only."""

import dataclasses
import inspect
from datetime import timedelta

import numpy as np
import pytest
from league_helpers import VALIDATION, league

from pla.evaluation import (
    HoldoutLockError,
    ScopeError,
    WalkForwardError,
    align,
    build_scope,
    development_data_from_frames,
    evaluate,
    validate_forecast_table,
)
from pla.evaluation.walk_forward import WalkForwardRun, run_walk_forward
from pla.models import BaseRateForecaster, UniformForecaster

CREATED = "2026-12-08T00:00:00+00:00"


@pytest.fixture(scope="module")
def data():
    matches, results, _ = league()
    return development_data_from_frames(matches, results)


@pytest.fixture(scope="module")
def scope(data):
    return build_scope(data, list(VALIDATION))


class Recorder:
    """Wraps a model and records what the driver gives it."""

    def __init__(self, model):
        self.model = model
        self.model_id = model.model_id
        self.model_version = model.model_version
        self.calls = []

    def config(self):
        return self.model.config()

    def predict(self, history, targets):
        self.calls.append((history, targets))
        return self.model.predict(history, targets)


def run(model, data, scope, run_id="run-a", **kwargs):
    return run_walk_forward(model, data, scope, run_id=run_id, created_at_utc=CREATED, **kwargs)


def test_one_call_per_date_in_ascending_order(data, scope):
    recorder = Recorder(UniformForecaster())
    result = run(recorder, data, scope)
    dates = [targets.as_of for _, targets in recorder.calls]
    matches = data.matches().set_index("match_id").loc[list(scope.match_ids)]
    assert dates == sorted(set(matches["match_date"]))
    assert result.dates == tuple(dates)
    assert result.n_dates == len(dates)
    assert sum(len(t) for _, t in recorder.calls) == len(scope.match_ids)
    # Odd rounds have one match a day later: some dates have several targets, some one.
    assert {len(t) for _, t in recorder.calls} == {1, 2, 3}


def test_history_is_strictly_before_each_date(data, scope):
    recorder = Recorder(BaseRateForecaster())
    run(recorder, data, scope)
    for history, targets in recorder.calls:
        assert history.as_of == targets.as_of
        assert all(d < targets.as_of for d in history.matches()["match_date"])
        assert not set(history.results()["match_id"]) & set(targets.match_ids)


def test_cutoff_is_the_day_before_the_match(data, scope):
    result = run(BaseRateForecaster(), data, scope)
    forecasts = result.forecasts.frame().set_index("match_id")
    dates = data.matches().set_index("match_id")["match_date"]
    for match_id, cutoff in forecasts["information_cutoff_date"].items():
        assert cutoff == dates[match_id] - timedelta(days=1)


def test_result_equals_scoring_through_m22_directly(data, scope):
    result = run(BaseRateForecaster(), data, scope)
    table = validate_forecast_table(result.forecasts.frame())
    direct = evaluate(align(table, scope, data), data)
    assert direct.overall == result.result.overall
    assert direct.by_season == result.result.by_season
    assert direct.per_match().equals(result.result.per_match())


def test_manifest_records_model_driver_and_git_state(data, scope):
    commit = "0123456789abcdef0123456789abcdef01234567"
    result = run(BaseRateForecaster(), data, scope, git_commit=commit, git_dirty=False)
    m = result.manifest
    assert (m.run_id, m.model_id, m.model_version) == ("run-a", "base-rate", "1")
    assert m.git_commit == commit and m.git_dirty is False
    assert m.data_snapshot_sha256 == data.snapshot_sha256
    assert m.config == {
        # This synthetic league includes the 2021-22 holdout season's results (D-036 records it).
        "data": {
            "result_seasons": ["2010-11", "2011-12", "2012-13", "2021-22"],
            "result_access": "includes_other_seasons",
        },
        "model": {"alpha": 3, "prior": "uniform", "window": "all_history"},
        "walk_forward": {
            "driver_version": "1",
            "cutoff_rule": "match_date_minus_1_day",
            "batching": "match_date",
        },
    }
    assert result.result.manifest is m
    assert result.summary()["cutoff_rule"] == "match_date_minus_1_day"


def test_runs_are_deterministic(data, scope):
    a, b = run(BaseRateForecaster(), data, scope), run(BaseRateForecaster(), data, scope)
    assert a.forecasts.frame().equals(b.forecasts.frame())
    assert a.result.to_record() == b.result.to_record()


def test_uniform_log_loss_is_ln3(data, scope):
    result = run(UniformForecaster(), data, scope)
    assert result.result.overall["log_loss"] == pytest.approx(np.log(3), abs=1e-12)


# --- Scope rules ---


def test_burn_in_season_is_never_scored(data):
    with pytest.raises(ScopeError, match="burn-in"):
        run(UniformForecaster(), data, build_scope(data, ["2010-11"]))
    with pytest.raises(ScopeError, match="burn-in"):
        run(UniformForecaster(), data, build_scope(data, ["2010-11", "2011-12"]))


def test_holdout_cannot_be_scored(data):
    with pytest.raises(HoldoutLockError):
        run(UniformForecaster(), data, build_scope(data, ["2021-22"]))
    with pytest.raises(HoldoutLockError):
        run(UniformForecaster(), data, build_scope(data, ["2012-13", "2021-22"]))


def test_there_is_no_option_to_open_the_holdout():
    parameters = set(inspect.signature(run_walk_forward).parameters)
    assert parameters == {
        "forecaster",
        "data",
        "scope",
        "run_id",
        "git_commit",
        "git_dirty",
        "created_at_utc",
    }


# --- Failures stop the run ---


class Faulty:
    model_id = "faulty"
    model_version = "1"

    def __init__(self, output):
        self.output = output

    def config(self):
        return {}

    def predict(self, history, targets):
        value = self.output(len(targets))
        if isinstance(value, Exception):
            raise value
        return value


INVALID = "model 'faulty' returned invalid output on 2011-08-14"


@pytest.mark.parametrize(
    ("output", "message"),
    [
        (lambda n: RuntimeError("boom"), "failed on 2011-08-14: RuntimeError: boom"),
        (lambda n: np.full((n, 2), 0.5), INVALID + r".*shape \(n, 3\)"),
        (lambda n: np.full((n + 1, 3), 1 / 3), INVALID + ".*same number of rows"),
        (lambda n: np.full(3, 1 / 3), INVALID + ".*2-dimensional"),
        (lambda n: np.full((n, 3), np.nan), INVALID + ".*finite"),
        (lambda n: np.tile([0.5, 0.3, 0.18], (n, 1)), INVALID + ".*sum to 1"),
        (lambda n: np.tile([1.2, -0.1, -0.1], (n, 1)), INVALID + r".*within \[0, 1\]"),
        (lambda n: [["a", "b", "c"]] * n, INVALID + ".*integers or floats"),
        (lambda n: None, INVALID),
    ],
)
def test_model_failures_stop_the_run(data, scope, output, message):
    with pytest.raises(WalkForwardError, match=message):
        run(Faulty(output), data, scope)


# Audit M1: output must not be converted to float before validation.
@pytest.mark.parametrize(
    ("output", "message"),
    [
        (lambda n: np.tile([True, False, False], (n, 1)), "integer or float dtype"),
        (lambda n: [[True, False, False]] * n, "integers or floats"),
        (lambda n: [["0.5", "0.3", "0.2"]] * n, "integers or floats"),
        (lambda n: np.array([["0.5", "0.3", "0.2"]] * n), "integer or float dtype"),
        (lambda n: np.array([[0.5, 0.3, 0.2]] * n, dtype=object), "integer or float dtype"),
        (lambda n: np.tile([0.5 + 0j, 0.3, 0.2], (n, 1)), "integer or float dtype"),
    ],
)
def test_output_is_not_coerced_before_validation(data, scope, output, message):
    with pytest.raises(WalkForwardError, match=INVALID + ".*" + message):
        run(Faulty(output), data, scope)


@pytest.mark.parametrize(
    "output",
    [
        lambda n: np.tile([0.5, 0.3, 0.2], (n, 1)),
        lambda n: [[0.5, 0.3, 0.2]] * n,
        lambda n: np.tile([1, 0, 0], (n, 1)),
        lambda n: np.tile(np.array([0.5, 0.25, 0.25], dtype=np.float32), (n, 1)),
    ],
)
def test_valid_numeric_output_is_accepted(data, scope, output):
    result = run(Faulty(output), data, scope)
    assert result.forecasts.frame()["p_home"].dtype == np.float64


def test_scope_from_different_data_is_refused_before_forecasting(data):
    # Audit L2: previously a raw KeyError from the fixture lookup.
    matches, results, _ = league(dev_seasons=("2011-12",))
    other = development_data_from_frames(matches, results)
    recorder = Recorder(UniformForecaster())
    with pytest.raises(WalkForwardError, match="different data"):
        run(recorder, other, build_scope(data, ["2012-13"]))
    assert recorder.calls == []


def test_invalid_model_identity_or_configuration(data, scope):
    bad_id = Faulty(lambda n: np.full((n, 3), 1 / 3))
    bad_id.model_id = "bad\tid"
    with pytest.raises(WalkForwardError, match="must not contain"):
        run(bad_id, data, scope)
    bad_config = Faulty(lambda n: np.full((n, 3), 1 / 3))
    bad_config.config = lambda: {"x": float("nan")}
    with pytest.raises(WalkForwardError, match="invalid configuration"):
        run(bad_config, data, scope)
    with pytest.raises(TypeError, match="no 'model_id'"):
        run(object(), data, scope)


def test_invalid_run_id_is_refused_before_forecasting(data, scope):
    recorder = Recorder(UniformForecaster())
    with pytest.raises(WalkForwardError, match="run_id must match"):
        run(recorder, data, scope, run_id="Bad Run")
    assert recorder.calls == []


def test_walk_forward_run_cannot_be_constructed_or_replaced(data, scope):
    result = run(UniformForecaster(), data, scope)
    with pytest.raises(TypeError, match="run_walk_forward"):
        dataclasses.replace(result)
    with pytest.raises(TypeError, match="run_walk_forward"):
        WalkForwardRun(result.manifest, result.forecasts, result.result, result.dates)
    assert "_token" not in vars(result)
