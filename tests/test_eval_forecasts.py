"""Forecast table validation (decision D-026; synthetic data only, D-020)."""

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest
from eval_helpers import dev_tables, forecasts

from pla.evaluation import (
    EvaluationInputError,
    ForecastSchemaError,
    ForecastTable,
    validate_forecast_table,
)

MATCHES, _ = dev_tables()


def table(ids=("d1a", "d1b", "d1c"), **kwargs):
    return forecasts(list(ids), MATCHES, **kwargs)


def test_valid_table_is_normalised():
    validated = validate_forecast_table(table())
    frame = validated.frame()
    assert validated.run_id == "run-a"
    assert len(validated) == 3
    assert list(frame.columns) == [
        "run_id",
        "match_id",
        "p_home",
        "p_draw",
        "p_away",
        "information_cutoff_date",
    ]
    assert frame["p_home"].dtype == np.float64
    assert frame["information_cutoff_date"].tolist()[0] == date(2021, 8, 13)


def test_column_order_does_not_matter_and_input_is_not_modified():
    df = table()
    shuffled = df[list(reversed(df.columns))]
    before = shuffled.copy()
    validate_forecast_table(shuffled)
    pd.testing.assert_frame_equal(shuffled, before)


def test_returned_frames_are_copies():
    validated = validate_forecast_table(table())
    copy = validated.frame()
    copy.loc[0, "p_home"] = 0.9
    assert validated.frame().loc[0, "p_home"] == 0.5


def test_forecast_table_cannot_be_constructed_directly():
    with pytest.raises(TypeError, match="validate_forecast_table"):
        ForecastTable("run-a", table())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda df: df.drop(columns="p_draw"), "missing \\['p_draw'\\]"),
        (lambda df: df.assign(home_goals=1), "unexpected \\['home_goals'\\]"),
        (lambda df: df.assign(season="2021-22"), "unexpected \\['season'\\]"),
        (lambda df: df.iloc[0:0], "empty"),
        (lambda df: df.assign(run_id=["run-a", "run-b", "run-a"]), "exactly one run_id"),
        (lambda df: df.assign(run_id="Run A"), "run_id must match"),
        (lambda df: df.assign(run_id="r"), "run_id must match"),
        (lambda df: df.assign(run_id="run\ta"), "must not contain"),
        (lambda df: df.assign(match_id=["d1a", "d1a", "d1c"]), "duplicate match_id"),
        (lambda df: df.assign(match_id=["d1a", "", "d1c"]), "must not be empty"),
        (lambda df: df.assign(match_id=["d1a", "d\n1", "d1c"]), "must not contain"),
        (lambda df: df.assign(match_id=["d1a", 5, "d1c"]), "must be a string"),
        (
            lambda df: df.assign(information_cutoff_date=[datetime(2021, 8, 13)] * 3),
            "datetime.date",
        ),
        (lambda df: df.assign(information_cutoff_date="2021-08-13"), "datetime.date"),
        (
            lambda df: df.assign(information_cutoff_date=pd.to_datetime(["2021-08-13"] * 3)),
            "datetime.date",
        ),
    ],
)
def test_schema_violations_are_rejected(change, message):
    with pytest.raises(ForecastSchemaError, match=message):
        validate_forecast_table(change(table()))


@pytest.mark.parametrize("column", ["run_id", "match_id", "p_home", "information_cutoff_date"])
def test_nulls_are_rejected(column):
    df = table()
    df[column] = df[column].astype(object)
    df.loc[1, column] = None
    with pytest.raises(ForecastSchemaError, match=f"{column} has nulls"):
        validate_forecast_table(df)


@pytest.mark.parametrize(
    ("probs", "message"),
    [
        ((0.5, 0.3, 0.1), "sum to 1"),
        ((1.2, -0.1, -0.1), "within \\[0, 1\\]"),
        ((np.inf, 0.0, 0.0), "finite"),
    ],
)
def test_probabilities_follow_the_m21_rules(probs, message):
    with pytest.raises(EvaluationInputError, match=message):
        validate_forecast_table(table(probs=probs))


def test_boolean_probability_columns_are_rejected():
    df = table().assign(p_home=True, p_draw=False, p_away=False)
    with pytest.raises(EvaluationInputError):
        validate_forecast_table(df)


def test_not_a_dataframe():
    with pytest.raises(ForecastSchemaError, match="DataFrame"):
        validate_forecast_table(table().to_dict())
