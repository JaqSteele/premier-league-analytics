"""Validated objects cannot be created outside their factories (audit D1; synthetic data only).

The construction token is an InitVar: it is not stored on the object, so dataclasses.replace
cannot copy it. These tests guard against accidental or public-API bypasses; Python frozen
dataclasses are not a security boundary (object.__setattr__ can still alter an object).
"""

import copy
import dataclasses
import importlib
from datetime import date

import pytest
from eval_helpers import dev_tables, forecasts, tables

from pla.evaluation import (
    AlignedForecasts,
    AlignmentError,
    Comparison,
    ComparisonError,
    DataContractError,
    DevelopmentData,
    EvaluationResult,
    EvaluationScope,
    FinalTestLockError,
    ForecastSchemaError,
    ForecastTable,
    History,
    ScopeError,
    TemporalIntegrityError,
    align,
    build_scope,
    compare,
    development_data_from_frames,
    evaluate,
    history_before,
    validate_forecast_table,
)

# The package exports functions named `compare` and `evaluate`, which shadow the submodules as
# package attributes, so the modules are fetched explicitly.
alignment_module = importlib.import_module("pla.evaluation.alignment")
compare_module = importlib.import_module("pla.evaluation.compare")
data_module = importlib.import_module("pla.evaluation.data")
evaluate_module = importlib.import_module("pla.evaluation.evaluate")
forecasts_module = importlib.import_module("pla.evaluation.forecasts")
history_module = importlib.import_module("pla.evaluation.history")


@pytest.fixture(scope="module")
def objects():
    data = development_data_from_frames(*dev_tables())
    scope = build_scope(data, ["2021-22"])
    small = build_scope(data, ["2021-22"], match_ids=["d1a"])
    table = validate_forecast_table(forecasts(list(scope.match_ids), data.matches()))
    aligned = align(table, scope, data)
    result_a = evaluate(aligned, data)
    table_b = validate_forecast_table(
        forecasts(list(scope.match_ids), data.matches(), run_id="run-b", probs=(0.4, 0.3, 0.3))
    )
    result_b = evaluate(align(table_b, scope, data), data)
    return {
        "data": data,
        "scope": scope,
        "small": small,
        "table": table,
        "aligned": aligned,
        "history": history_before(data, date(2022, 1, 1)),
        "result": result_a,
        "comparison": compare(result_a, result_b),
    }


# (object key, a public field to change, a new value)
CASES = [
    ("data", "seasons", ("2021-22",)),
    ("scope", "match_ids", ("d1a",)),
    ("table", "run_id", "other-run"),
    ("aligned", "run_id", "other-run"),
    ("history", "as_of", date(2021, 9, 1)),
    ("result", "metrics_version", "0"),
    ("comparison", "run_a", "run-z"),
]
CLASSES = {
    "data": DevelopmentData,
    "scope": EvaluationScope,
    "table": ForecastTable,
    "aligned": AlignedForecasts,
    "history": History,
    "result": EvaluationResult,
    "comparison": Comparison,
}


@pytest.mark.parametrize(("key", "field_name", "value"), CASES)
def test_replace_cannot_create_a_validated_object(objects, key, field_name, value):
    obj = objects[key]
    with pytest.raises(TypeError, match="create"):
        dataclasses.replace(obj)
    with pytest.raises(TypeError, match="create"):
        dataclasses.replace(obj, **{field_name: value})


@pytest.mark.parametrize("key", list(CLASSES))
def test_copying_public_fields_into_the_constructor_is_refused(objects, key):
    obj = objects[key]
    values = {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
    with pytest.raises(TypeError, match="create"):
        CLASSES[key](**values)


@pytest.mark.parametrize("key", list(CLASSES))
def test_the_token_is_not_stored_on_the_object(objects, key):
    obj = objects[key]
    assert "_token" not in vars(obj)
    assert "_token" not in {f.name for f in dataclasses.fields(obj)}


@pytest.mark.parametrize("key", list(CLASSES))
def test_copies_of_valid_objects_remain_usable(objects, key):
    # copy/deepcopy reproduce an already validated object exactly; this is accepted behaviour.
    obj = objects[key]
    assert type(copy.copy(obj)) is type(obj)
    assert type(copy.deepcopy(obj)) is type(obj)


# --- Invariants re-checked on creation (simulating internal misuse with the private token) ---


def test_scope_hash_must_match_its_match_ids(objects):
    with pytest.raises(ScopeError, match="scope_sha256 does not match"):
        dataclasses.replace(objects["scope"], match_ids=("d1a",), _token=data_module._TOKEN)
    with pytest.raises(ScopeError, match="sorted tuple without duplicates"):
        dataclasses.replace(objects["scope"], match_ids=("d1b", "d1a"), _token=data_module._TOKEN)
    with pytest.raises(FinalTestLockError, match="final-test seasons"):
        dataclasses.replace(objects["scope"], seasons=("2023-24",), _token=data_module._TOKEN)


def test_development_data_cannot_hold_locked_results(objects):
    _, all_results = tables()
    with pytest.raises(FinalTestLockError, match="locked results"):
        dataclasses.replace(objects["data"], _results=all_results, _token=data_module._TOKEN)
    with pytest.raises(DataContractError, match="seasons do not match"):
        dataclasses.replace(objects["data"], seasons=("2021-22",), _token=data_module._TOKEN)


def test_forecast_table_run_id_is_rechecked(objects):
    with pytest.raises(ForecastSchemaError, match="run_id must match"):
        dataclasses.replace(objects["table"], run_id="BAD RUN", _token=forecasts_module._TOKEN)
    with pytest.raises(ForecastSchemaError, match="must not contain"):
        dataclasses.replace(objects["table"], run_id="run\ta", _token=forecasts_module._TOKEN)
    with pytest.raises(ForecastSchemaError, match="do not all carry"):
        dataclasses.replace(objects["table"], run_id="run-z", _token=forecasts_module._TOKEN)


def test_aligned_forecasts_must_cover_their_scope(objects):
    with pytest.raises(AlignmentError, match="outside the scope"):
        dataclasses.replace(
            objects["aligned"], scope=objects["small"], _token=alignment_module._TOKEN
        )
    with pytest.raises(AlignmentError, match="run_id must match"):
        dataclasses.replace(objects["aligned"], run_id="BAD", _token=alignment_module._TOKEN)


def test_history_dates_are_rechecked(objects):
    with pytest.raises(TemporalIntegrityError, match="on or after as_of"):
        dataclasses.replace(
            objects["history"], as_of=date(2021, 9, 1), _token=history_module._TOKEN
        )


def test_evaluation_result_must_cover_its_scope(objects):
    with pytest.raises(AlignmentError, match="outside the scope"):
        dataclasses.replace(
            objects["result"], scope=objects["small"], _token=evaluate_module._TOKEN
        )
    with pytest.raises(AlignmentError, match="run_id must match"):
        dataclasses.replace(objects["result"], run_id="BAD RUN", _token=evaluate_module._TOKEN)


def test_comparison_invariants(objects):
    c = objects["comparison"]
    with pytest.raises(ComparisonError, match="two different runs"):
        dataclasses.replace(c, run_b=c.run_a, _token=compare_module._TOKEN)
    with pytest.raises(ComparisonError, match="every metric"):
        dataclasses.replace(c, metrics=c.metrics[:2], _token=compare_module._TOKEN)
