"""Forecast alignment, final-test lock and cutoff rule (D-024, D-027, D-028; synthetic only)."""

from datetime import date

import pytest
from eval_helpers import ROWS, dev_tables, forecasts

from pla.evaluation import (
    AlignedForecasts,
    AlignmentError,
    FinalTestLockError,
    TemporalIntegrityError,
    align,
    build_scope,
    development_data_from_frames,
    validate_forecast_table,
)

SEASON_2122 = ["d1a", "d1b", "d1c", "d1d", "d1e"]


@pytest.fixture
def data():
    return development_data_from_frames(*dev_tables())


@pytest.fixture
def scope(data):
    return build_scope(data, ["2021-22"])


def fc(ids, data, **kwargs):
    matches = data.matches()
    all_matches, _ = dev_tables()
    return validate_forecast_table(
        forecasts(ids, all_matches if kwargs.pop("all", False) else matches, **kwargs)
    )


def test_complete_forecasts_align(data, scope):
    aligned = align(fc(list(reversed(SEASON_2122)), data), scope, data)
    frame = aligned.frame()
    assert aligned.run_id == "run-a"
    assert aligned.scope == scope
    assert list(frame["match_id"]) == ["d1a", "d1b", "d1c", "d1d", "d1e"]
    assert list(frame.columns) == [
        "match_id",
        "season",
        "match_date",
        "p_home",
        "p_draw",
        "p_away",
        "information_cutoff_date",
    ]
    assert frame["season"].unique().tolist() == ["2021-22"]


def test_row_order_does_not_change_the_aligned_output(data, scope):
    a = align(fc(SEASON_2122, data), scope, data).frame()
    b = align(fc(list(reversed(SEASON_2122)), data), scope, data).frame()
    assert a.equals(b)


def test_final_test_forecasts_are_refused_even_outside_the_scope(data, scope):
    with pytest.raises(FinalTestLockError, match="final-test matches"):
        align(fc([*SEASON_2122, "f1a"], data, all=True), scope, data)


def test_final_test_lock_takes_precedence_over_other_errors(data, scope):
    # Also missing forecasts and an out-of-scope match: the lock is reported first.
    with pytest.raises(FinalTestLockError):
        align(fc(["d1a", "d2a", "f1b"], data, all=True), scope, data)


def test_scope_from_different_data_is_rejected(data, scope):
    changed = [r if r[0] != "d1a" else (*r[:5], 9, 9) for r in ROWS]
    other = development_data_from_frames(*dev_tables(changed))
    with pytest.raises(AlignmentError, match="different data"):
        align(fc(SEASON_2122, data), scope, other)


def test_unknown_matches_are_rejected(data, scope):
    table = forecasts(SEASON_2122, data.matches())
    extra = table.iloc[:1].assign(match_id="zz", information_cutoff_date=date(2021, 1, 1))
    import pandas as pd

    with pytest.raises(AlignmentError, match="unknown matches"):
        align(validate_forecast_table(pd.concat([table, extra])), scope, data)


def test_out_of_scope_matches_are_rejected(data, scope):
    with pytest.raises(AlignmentError, match="outside the scope"):
        align(fc([*SEASON_2122, "d2a"], data), scope, data)


def test_missing_forecasts_are_rejected(data, scope):
    with pytest.raises(AlignmentError, match=r"without a forecast; 2 affected: \[d1d, d1e\]"):
        align(fc(SEASON_2122[:3], data), scope, data)


@pytest.mark.parametrize("cutoff_days", [0, -1, -30])
def test_cutoff_on_or_after_the_match_date_is_rejected(data, scope, cutoff_days):
    with pytest.raises(TemporalIntegrityError, match="before the match date"):
        align(fc(SEASON_2122, data, cutoff_days=cutoff_days), scope, data)


def test_cutoff_the_day_before_is_accepted(data, scope):
    frame = align(fc(SEASON_2122, data, cutoff_days=1), scope, data).frame()
    assert all(c < d for c, d in zip(frame["information_cutoff_date"], frame["match_date"]))


def test_one_late_cutoff_is_reported_by_match_id(data, scope):
    import pandas as pd

    table = forecasts(SEASON_2122, data.matches())
    table.loc[table["match_id"] == "d1c", "information_cutoff_date"] = date(2021, 12, 28)
    with pytest.raises(TemporalIntegrityError, match=r"1 affected: \[d1c\]"):
        align(validate_forecast_table(pd.DataFrame(table)), scope, data)


def test_inputs_must_be_validated_objects(data, scope):
    raw = forecasts(SEASON_2122, data.matches())
    with pytest.raises(TypeError, match="ForecastTable"):
        align(raw, scope, data)
    with pytest.raises(TypeError, match="EvaluationScope"):
        align(fc(SEASON_2122, data), tuple(SEASON_2122), data)
    with pytest.raises(TypeError, match="DevelopmentData"):
        align(fc(SEASON_2122, data), scope, dev_tables())


def test_aligned_forecasts_cannot_be_constructed_directly(scope):
    with pytest.raises(TypeError, match="align"):
        AlignedForecasts("run-a", scope, None)
