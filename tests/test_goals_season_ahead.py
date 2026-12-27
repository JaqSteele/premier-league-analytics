"""The two season-ahead goals models (D-056, D-061). Invented data only.

They are also in the shared leakage suite (test_model_leakage.py), which covers every registered
model.
"""

import dataclasses

import numpy as np
import pytest
from league_helpers import changing_league
from leakage_checks import GOALS_SCHEDULE_CONFIG as CONFIG
from stage_c_helpers import run_model

from pla.evaluation import (
    VALIDATION_SEASONS,
    development_data_from_frames,
    history_before,
    make_targets,
)
from pla.models import ModelConfigError, create_model
from pla.models import goals_season_ahead as module
from pla.models.goals import DEFAULT, approved_grid, fit_goals, forecast_probabilities
from pla.models.goals_season_ahead import fit_for

PAIRS = {
    "poisson-season-ahead": "poisson",
    "dixon-coles-2s-season-ahead": "dixon-coles-2s",
}
BOTH = pytest.mark.parametrize("adaptive", sorted(PAIRS))


@pytest.fixture(scope="module")
def data():
    matches, results, _ = changing_league(("2010-11", *VALIDATION_SEASONS[:4]), ())
    return development_data_from_frames(matches, results)


def forecasts(data, model, seasons):
    frame = run_model(data, model, "check-1", seasons=seasons).forecasts.frame()
    return frame.set_index("match_id")[["p_home", "p_draw", "p_away"]]


def with_entry(season, parameters):
    return {"schedule": CONFIG["schedule"] | {season: parameters.to_dict()}}


@BOTH
def test_every_season_equals_its_fixed_model_bit_for_bit(data, adaptive):
    seasons = VALIDATION_SEASONS[:3]
    found = forecasts(data, create_model(adaptive, CONFIG), seasons)
    for season in seasons:
        fixed = create_model(PAIRS[adaptive], CONFIG["schedule"][season])
        expected = forecasts(data, fixed, [season])
        assert found.loc[expected.index].equals(expected)
    # The entries differ, so using a neighbour's would have been noticed.
    other = forecasts(
        data, create_model(PAIRS[adaptive], CONFIG["schedule"]["2012-13"]), ["2013-14"]
    )
    assert not found.loc[other.index].equals(other)


@BOTH
def test_a_schedule_entry_affects_its_own_season_and_no_other(data, adaptive):
    seasons = VALIDATION_SEASONS[:3]
    changed = with_entry("2012-13", approved_grid()[-1])
    before, after = (forecasts(data, create_model(adaptive, c), seasons) for c in (CONFIG, changed))
    season_of = data.matches().set_index("match_id")["season"]
    for season in seasons:
        rows = [m for m in before.index if season_of[m] == season]
        assert before.loc[rows].equals(after.loc[rows]) == (season != "2012-13")


@BOTH
def test_a_model_that_reads_the_next_seasons_entry_is_detected(data, adaptive):
    base = type(create_model(adaptive, CONFIG))

    class NextSeason(base):  # negative control
        def for_season(self, season):
            return super().for_season(VALIDATION_SEASONS[VALIDATION_SEASONS.index(season) + 1])

    changed = with_entry("2012-13", approved_grid()[-1])
    one, two = (forecasts(data, NextSeason.from_config(c), ["2011-12"]) for c in (CONFIG, changed))
    assert not one.equals(two)


@BOTH
def test_a_schedule_does_not_react_to_results(data, adaptive):
    """The configuration used for a date is fixed before the run: later and same-season results
    cannot change which one is used."""
    model = create_model(adaptive, CONFIG)
    used = {s: model.for_season(s).parameters.to_dict() for s in VALIDATION_SEASONS}
    forecasts(data, model, ["2011-12"])
    assert used == CONFIG["schedule"]
    assert {s: model.for_season(s).parameters.to_dict() for s in VALIDATION_SEASONS} == used


@BOTH
def test_the_selection_reference_is_provenance_only(data, adaptive):
    reference = {"selection_id": "selection-1", "content_sha256": "a" * 64}
    plain, named = (
        create_model(adaptive, CONFIG),
        create_model(adaptive, CONFIG | {"selection": reference}),
    )
    assert "selection" not in plain.config() and named.config()["selection"] == reference
    assert forecasts(data, plain, ["2011-12"]).equals(forecasts(data, named, ["2011-12"]))
    for bad in (
        {},
        None,
        "selection-1",
        {"selection_id": "x"},
        reference | {"content_sha256": "A" * 64},
    ):
        with pytest.raises(ModelConfigError, match="selection must have"):
            create_model(adaptive, CONFIG | {"selection": bad})


@BOTH
def test_configuration_rules(data, adaptive):
    model = create_model(adaptive, CONFIG)
    assert create_model(adaptive, model.config()).config() == model.config()
    fixed = create_model(PAIRS[adaptive]).config()
    assert {k: v for k, v in model.config().items() if k != "schedule"} == {
        k: v for k, v in fixed.items() if k not in DEFAULT.to_dict()
    }
    schedule = CONFIG["schedule"]
    for bad, message in (
        (None, "only a schedule"),
        ({}, "only a schedule"),
        (model.config() | {"solver": "other"}, "only a schedule"),
        ({"schedule": [1]}, "must map each season"),
        ({"schedule": {s: p for s, p in schedule.items() if s != "2020-21"}}, "exactly the ten"),
        ({"schedule": schedule | {"2021-22": DEFAULT.to_dict()}}, "exactly the ten"),
        (with_entry("2011-12", approved_grid()[0]), "must use the default"),
        (
            {
                "schedule": schedule
                | {"2015-16": {"half_life_days": 90, "sigma": 0.1, "delta": 0.0}}
            },
            "must be one of",
        ),
        (
            {"schedule": schedule | {"2015-16": {"k": 20, "c": 0.75, "delta": 0}}},
            "exactly half_life",
        ),
    ):
        with pytest.raises(ModelConfigError, match=message):
            create_model(adaptive, bad)
    day = data.matches()["match_date"].min()
    ids = list(data.matches().query("match_date == @day")["match_id"])
    with pytest.raises(ModelConfigError, match="no configuration for 2010-11"):
        model.predict(history_before(data, day), make_targets(data, ids, day))


def test_a_recorded_configuration_cannot_move_between_the_families():
    poisson = create_model("poisson-season-ahead", CONFIG).config()
    dixon_coles = create_model("dixon-coles-2s-season-ahead", CONFIG).config()
    with pytest.raises(ModelConfigError):
        create_model("poisson-season-ahead", dixon_coles)
    with pytest.raises(ModelConfigError):
        create_model("dixon-coles-2s-season-ahead", poisson)


@pytest.mark.parametrize("name", [*PAIRS, *PAIRS.values()])
def test_fit_for_is_the_fit_behind_predict(data, name, monkeypatch):
    matches = data.matches()
    day = sorted(matches.loc[matches["season"] == "2013-14", "match_date"].unique())[3]
    ids = list(matches.loc[matches["match_date"] == day, "match_id"])
    history, targets = history_before(data, day), make_targets(data, ids, day)
    model = create_model(name, CONFIG if name in PAIRS else None)
    fit = fit_for(model, history, targets)
    assert np.array_equal(forecast_probabilities(fit), model.predict(history, targets))
    entry = CONFIG["schedule"]["2013-14"] if name in PAIRS else DEFAULT.to_dict()
    assert fit.parameters.to_dict() == entry
    assert (fit.rho is None) == name.startswith("poisson")
    # One implementation: `fit_for` calls the accepted `fit_goals` and nothing else.
    marker = dataclasses.replace(fit, intercept=0.0)
    monkeypatch.setattr(module, "fit_goals", lambda *a, **k: marker)
    assert fit_for(model, history, targets) is marker
    assert module.fit_goals is not fit_goals
    with pytest.raises(TypeError, match="one of the goals models"):
        fit_for(create_model("base-rate"), history, targets)
