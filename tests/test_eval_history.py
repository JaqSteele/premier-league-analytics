"""Point-in-time history (D-015, D-028; synthetic data only, D-020)."""

from datetime import date, datetime

import pandas as pd
import pytest
from eval_helpers import FINAL_IDS, dev_tables

from pla.evaluation import (
    History,
    TemporalIntegrityError,
    development_data_from_frames,
    history_before,
)


@pytest.fixture
def data():
    return development_data_from_frames(*dev_tables())


def test_only_strictly_earlier_matches_are_returned(data):
    history = history_before(data, date(2021, 12, 28))
    assert list(history.matches()["match_id"]) == ["d1a", "d1b"]
    assert all(d < date(2021, 12, 28) for d in history.matches()["match_date"])
    assert history.as_of == date(2021, 12, 28)


def test_same_day_matches_are_excluded(data):
    assert history_before(data, date(2021, 8, 14)).matches().empty
    assert list(history_before(data, date(2021, 8, 15)).matches()["match_id"]) == ["d1a", "d1b"]


def test_results_belong_only_to_the_returned_matches(data):
    history = history_before(data, date(2022, 1, 3))
    assert list(history.results()["match_id"]) == list(history.matches()["match_id"])
    assert list(history.results().columns) == ["match_id", "home_goals", "away_goals"]
    assert history.results().set_index("match_id").loc["d1c"].tolist() == [1, 3]


def test_history_across_the_new_year(data):
    ids = list(history_before(data, date(2023, 1, 1)).matches()["match_id"])
    assert ids[-1] == "d2c" and "d2d" not in ids


@pytest.mark.parametrize("as_of", [date(2024, 6, 1), date(2099, 1, 1)])
def test_final_test_results_never_appear(data, as_of):
    history = history_before(data, as_of)
    assert not set(history.results()["match_id"]) & set(FINAL_IDS)
    assert not set(history.matches()["match_id"]) & set(FINAL_IDS)
    assert len(history.results()) == 9


@pytest.mark.parametrize("as_of", [datetime(2022, 1, 1), "2022-01-01", pd.Timestamp("2022-01-01")])
def test_as_of_must_be_a_date(data, as_of):
    with pytest.raises(TemporalIntegrityError, match="datetime.date"):
        history_before(data, as_of)


def test_history_returns_copies_and_leaves_data_unchanged(data):
    history = history_before(data, date(2022, 6, 1))
    results = history.results()
    results.loc[0, "home_goals"] = 99
    assert history.results().loc[0, "home_goals"] != 99
    matches = history.matches()
    matches.loc[0, "home_team_id"] = "changed"
    assert "changed" not in set(history.matches()["home_team_id"])
    assert "changed" not in set(data.matches()["home_team_id"])


def test_history_requires_development_data():
    with pytest.raises(TypeError, match="DevelopmentData"):
        history_before(dev_tables(), date(2022, 1, 1))


def test_history_cannot_be_constructed_directly():
    with pytest.raises(TypeError, match="history_before"):
        History(date(2022, 1, 1), pd.DataFrame(), pd.DataFrame())
