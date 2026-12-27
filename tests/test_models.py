"""Model interface, registry and the two baselines (D-033, D-034). Synthetic data only."""

import math
from datetime import date

import numpy as np
import pandas as pd
import pytest
from league_helpers import league
from leakage_checks import TEST_CONFIGS

from pla.evaluation import (
    development_data_from_frames,
    history_before,
    log_loss_per_match,
    make_targets,
)
from pla.models import (
    MODELS,
    BaseRateForecaster,
    Forecaster,
    ModelConfigError,
    UniformForecaster,
    create_model,
)

COLUMNS = ["match_id", "season", "match_date", "status", "home_team_id", "away_team_id"]


@pytest.fixture(scope="module")
def data():
    matches, results, _ = league()
    return development_data_from_frames(matches, results)


def first_targets(data, season="2011-12"):
    matches = data.matches()
    first = matches.loc[matches["season"] == season, "match_date"].min()
    ids = list(matches.loc[matches["match_date"] == first, "match_id"])
    return history_before(data, first), make_targets(data, ids, first)


def tiny_data(outcomes, target_date=date(2012, 1, 10)):
    """Development data whose history before target_date has the given outcomes (H, D, A)."""
    goals = {"H": (2, 0), "D": (1, 1), "A": (0, 1)}
    rows, results = [], []
    for i, outcome in enumerate(outcomes):
        match_id = f"h{i:02d}"
        rows.append((match_id, "2011-12", date(2011, 9, 1 + i % 28), "finished", "a", "b"))
        results.append((match_id, *goals[outcome]))
    rows.append(("same-day", "2011-12", target_date, "finished", "a", "b"))
    results.append(("same-day", 5, 0))
    rows.append(("target", "2011-12", target_date, "finished", "b", "a"))
    results.append(("target", 0, 7))
    rows.append(("future", "2011-12", date(2012, 2, 1), "finished", "a", "b"))
    results.append(("future", 9, 0))
    matches = pd.DataFrame(rows, columns=COLUMNS)
    res = pd.DataFrame(results, columns=["match_id", "home_goals", "away_goals"])
    data = development_data_from_frames(matches, res)
    return history_before(data, target_date), make_targets(data, ["target"], target_date)


def test_registry():
    assert sorted(MODELS) == [
        "base-rate",
        "dixon-coles-2s",
        "dixon-coles-2s-season-ahead",
        "elo",
        "elo-season-ahead",
        "poisson",
        "poisson-season-ahead",
        "uniform",
    ]
    for name in MODELS:
        model = create_model(name, TEST_CONFIGS.get(name))
        assert isinstance(model, Forecaster)
        assert model.model_id == name and model.model_version == "1"
    with pytest.raises(ModelConfigError, match="unknown model"):
        create_model("glicko")


# --- Uniform ---


def test_uniform_is_one_third_and_scores_ln3(data):
    history, targets = first_targets(data)
    probs = UniformForecaster().predict(history, targets)
    assert probs.shape == (len(targets), 3)
    assert (probs == 1.0 / 3.0).all()
    outcomes = np.array([0, 1, 2] * len(targets))[: len(targets)]
    assert log_loss_per_match(probs, outcomes) == pytest.approx(math.log(3), abs=1e-12)


def test_uniform_configuration():
    assert UniformForecaster().config() == {}
    assert isinstance(UniformForecaster.from_config(None), UniformForecaster)
    with pytest.raises(ModelConfigError, match="takes no configuration"):
        UniformForecaster.from_config({"x": 1})


# --- Historical base rate ---


def test_base_rate_hand_calculated():
    history, targets = tiny_data("HHHHHDDDAA")  # counts 5, 3, 2
    probs = BaseRateForecaster().predict(history, targets)
    assert probs.shape == (1, 3)
    assert probs[0].tolist() == pytest.approx([6 / 13, 4 / 13, 3 / 13], abs=1e-15)
    assert probs.sum() == pytest.approx(1.0, abs=1e-15)


def test_base_rate_with_empty_history_is_uniform(data):
    history, targets = first_targets(data, season="2010-11")
    assert history.results().empty
    probs = BaseRateForecaster().predict(history, targets)
    assert np.array_equal(probs, np.full((len(targets), 3), 1 / 3))


def test_base_rate_ignores_same_day_target_and_future_results():
    # tiny_data gives the same-day match, the target and a future match extreme results;
    # none of them may count: the counts stay 1, 0, 0.
    history, targets = tiny_data("H")
    probs = BaseRateForecaster().predict(history, targets)
    assert probs[0].tolist() == pytest.approx([2 / 4, 1 / 4, 1 / 4], abs=1e-15)


def test_base_rate_is_never_zero_and_same_for_every_target(data):
    history, targets = first_targets(data, season="2012-13")
    probs = BaseRateForecaster().predict(history, targets)
    assert (probs > 0).all()
    assert (probs == probs[0]).all()


def test_base_rate_configuration_is_fixed():
    assert BaseRateForecaster().config() == {
        "alpha": 3,
        "prior": "uniform",
        "window": "all_history",
    }
    for config in (None, {}, {"alpha": 3, "prior": "uniform", "window": "all_history"}):
        assert isinstance(BaseRateForecaster.from_config(config), BaseRateForecaster)
    for config in ({"alpha": 1}, {"alpha": 3}, {"alpha": 3, "prior": "uniform"}, {"window": 380}):
        with pytest.raises(ModelConfigError, match="fixed configuration"):
            BaseRateForecaster.from_config(config)


def test_models_require_history_and_targets(data):
    history, targets = first_targets(data)
    for model in (UniformForecaster(), BaseRateForecaster()):
        with pytest.raises(TypeError, match="History"):
            model.predict(data.matches(), targets)
        with pytest.raises(TypeError, match="Targets"):
            model.predict(history, targets.frame())
    later_history = history_before(data, date(2013, 1, 1))
    with pytest.raises(ValueError, match="same as_of"):
        BaseRateForecaster().predict(later_history, targets)
