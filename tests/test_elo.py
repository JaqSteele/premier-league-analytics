"""Davidson Elo (D-038 to D-041, D-044). Hand-calculated and invented data only.

The hand-calculated figures come from D-039's formula evaluated separately with 40-digit
arithmetic, not from the package.
"""

import itertools
import math
import warnings
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from league_helpers import MATCH_COLUMNS, TEAMS, changing_league, season_rows

from pla.evaluation import (
    VALIDATION_SEASONS,
    build_scope,
    config_sha256,
    development_data_from_frames,
    history_before,
    make_targets,
    run_walk_forward,
)
from pla.models import BaseRateForecaster, EloForecaster, ModelConfigError, create_model
from pla.models.elo import (
    C_GRID,
    DEFAULT,
    EloChronologyError,
    EloParameters,
    approved_grid,
    davidson_probabilities,
    home_and_draw_terms,
    next_season,
    replay,
)

PROBABILITIES = ["p_home", "p_draw", "p_away"]
# F is relegated after 2010-11 and returns in 2012-13; G is promoted and relegated at once;
# H is promoted in 2013-14.
ROSTERS = {
    "2010-11": "ABCDEF",
    "2011-12": "ABCDEG",
    "2012-13": "ABCDEF",
    "2013-14": "ABCDFH",
}
SCORED = ["2011-12", "2012-13", "2013-14"]


def dataset(rows):
    """Development data from (match_id, season, date, home, away, goals...) rows."""
    frame = pd.DataFrame(
        [(m, s, d, "scheduled" if hg is None else "finished", h, a, hg, ag)
         for m, s, d, h, a, hg, ag in rows],
        columns=[*MATCH_COLUMNS, "home_goals", "away_goals"],
    )  # fmt: skip
    results = frame.loc[frame["status"] == "finished", ["match_id", "home_goals", "away_goals"]]
    return development_data_from_frames(frame[MATCH_COLUMNS], results.reset_index(drop=True))


def rows_of(rosters, seed=3):
    return [r for s, teams in rosters.items() for r in season_rows(s, tuple(teams), seed)]


@pytest.fixture(scope="module")
def data():
    return dataset(rows_of(ROSTERS))


def forecasts(model, data, seasons):
    run = run_walk_forward(model, data, build_scope(data, list(seasons)), run_id="elo-test")
    return run.forecasts.frame().set_index("match_id")[PROBABILITIES]


def state_before(data, day, parameters=DEFAULT, trace=None):
    return replay(history_before(data, day), parameters, trace)


def first_date(data, season):
    matches = data.matches()
    return matches.loc[matches["season"] == season, "match_date"].min()


def starting_ratings(data, season, parameters):
    state = state_before(data, first_date(data, season), parameters)
    state.enter_season(season)
    return {t: state.rating(t) for t in ROSTERS[season]}


# --- Probabilities ---


def test_equal_ratings_give_the_smoothed_base_rates():
    # 4 home wins, 2 draws, 1 away win: smoothed rates 5/10, 3/10, 2/10.
    terms = home_and_draw_terms(4, 2, 1)
    assert davidson_probabilities(1500, 1500, *terms) == pytest.approx((0.5, 0.3, 0.2), abs=1e-15)


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ((4, 2, 1), (0.8131822306712865, 0.1542904801018619, 0.0325272892268514)),
        ((0, 0, 0), (0.7061011116965424, 0.2232887771338033, 0.0706101111696542)),
    ],
)
def test_hand_calculated_probabilities_400_points_apart(counts, expected):
    found = davidson_probabilities(1700, 1300, *home_and_draw_terms(*counts))
    assert found == pytest.approx(expected, abs=1e-15)


def test_probabilities_are_normalised_positive_and_symmetric():
    rng = np.random.default_rng(1)
    for _ in range(500):
        home, away = rng.normal(1500, 200, 2)
        eta, log_nu = rng.normal(0, 1, 2)
        p = davidson_probabilities(home, away, eta, log_nu)
        assert min(p) > 0 and math.fsum(p) == pytest.approx(1, abs=1e-15)
        # Swapping the teams and reversing home advantage swaps home and away wins.
        assert davidson_probabilities(away, home, -eta, log_nu) == pytest.approx(p[::-1], abs=1e-15)
        # Only the difference between the ratings matters.
        assert davidson_probabilities(home + 64, away + 64, eta, log_nu) == pytest.approx(
            p, abs=1e-12
        )


def test_probabilities_rise_with_the_rating_difference():
    terms = home_and_draw_terms(45, 26, 29)
    wins = [davidson_probabilities(1500 + d, 1500, *terms) for d in range(-600, 601, 50)]
    assert all(a[0] < b[0] and a[2] > b[2] for a, b in itertools.pairwise(wins))


@pytest.mark.parametrize("gap", [1e3, 1e5, 1e8, 1e300])
def test_extreme_ratings_are_numerically_stable(gap):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for difference in (gap, -gap):
            p = davidson_probabilities(difference, 0.0, 0.4, -0.3)
            assert all(math.isfinite(v) and 0 <= v <= 1 for v in p)
            assert math.fsum(p) == pytest.approx(1, abs=1e-15)


def test_update_is_the_gradient_of_the_log_likelihood():
    # S - E is the derivative of ln P(outcome) with respect to theta (here moved through eta).
    h = 1e-6
    for score, outcome in ((1.0, 0), (0.5, 1), (0.0, 2)):
        p = davidson_probabilities(1580, 1490, 0.4, -0.2)
        up = davidson_probabilities(1580, 1490, 0.4 + h, -0.2)
        down = davidson_probabilities(1580, 1490, 0.4 - h, -0.2)
        slope = (math.log(up[outcome]) - math.log(down[outcome])) / (2 * h)
        assert slope == pytest.approx(score - (p[0] + p[1] / 2), abs=1e-9)


# --- Rating updates ---


def test_hand_calculated_updates():
    rows = [
        ("m1", "2011-12", date(2011, 8, 13), "A", "B", 2, 0),
        ("m2", "2011-12", date(2011, 8, 20), "B", "A", 1, 1),
        ("m3", "2011-12", date(2011, 8, 27), "A", "B", 0, 3),
    ]
    data, trace = dataset(rows), []
    # First match: no history, so 1/3 each, E = 1/2 and the winner gains 20 x 1/2 = 10.
    state = state_before(data, date(2011, 8, 20))
    assert state.ratings == {"A": 1510.0, "B": 1490.0} and state.counts == [1, 0, 0]
    state = state_before(data, date(2011, 9, 1), trace=trace)
    second, third = trace[1][-1], trace[2][-1]
    assert second == pytest.approx((0.4783233222212971, 0.2533328804510428, 0.2683437973276599))
    assert trace[2][3:5] == pytest.approx((1512.0997952489363, 1487.9002047510636), abs=1e-10)
    assert third == pytest.approx((0.4223507916850127, 0.3939343252521199, 0.1837148830628672))
    assert state.ratings["A"] == pytest.approx(1499.7134361627149, abs=1e-10)
    assert state.ratings["B"] == pytest.approx(1500.2865638372850, abs=1e-10)


def test_a_date_is_forecast_completely_before_any_update():
    day = date(2011, 8, 13)
    rows = [
        ("m1", "2011-12", day, "A", "B", 5, 0),
        ("m2", "2011-12", day, "C", "D", 5, 0),
        ("m3", "2011-12", day + timedelta(days=7), "A", "C", 1, 0),
    ]
    trace = []
    state = state_before(dataset(rows), date(2011, 9, 1), trace=trace)
    # m1's home win is not used for m2's base rates: both are forecast at 1/3 each.
    assert trace[0][-1] == trace[1][-1] == pytest.approx((1 / 3, 1 / 3, 1 / 3), abs=1e-15)
    assert trace[2][3:5] == (1510.0, 1510.0)
    # Reversing the order within the date changes nothing.
    renamed = [("z9", *rows[0][1:]), rows[1], rows[2]]
    assert state_before(dataset(renamed), date(2011, 9, 1)).ratings == state.ratings


def test_ratings_only_move_points_between_teams(data):
    trace = []
    state = state_before(data, first_date(data, "2011-12"), trace=trace)
    assert math.fsum(state.ratings.values()) == pytest.approx(6 * 1500, abs=1e-9)
    assert len(set(state.ratings.values())) == 6


def test_a_match_without_a_result_changes_no_rating_but_shows_membership():
    rows = [
        ("m1", "2011-12", date(2011, 8, 13), "A", "B", 1, 0),
        ("m2", "2011-12", date(2011, 8, 20), "C", "D", None, None),
        ("m3", "2012-13", date(2012, 8, 18), "A", "C", 1, 0),
    ]
    state = state_before(dataset(rows), date(2012, 8, 18))
    assert state.ratings == {"A": 1510.0, "B": 1490.0, "C": 1500.0, "D": 1500.0}
    assert state.counts == [1, 0, 0]
    state.enter_season("2012-13")
    assert state.rating("C") == 1500.0  # a team of the previous season, not a new one
    assert state.rating("X") == 1425.0


# --- Equivalence with the base rate (D-044) ---


@pytest.mark.parametrize("c", C_GRID)
def test_k0_delta0_equals_the_base_rate_through_promotion_and_return(data, c):
    expected = forecasts(BaseRateForecaster(), data, SCORED)
    found = forecasts(EloForecaster(EloParameters(0, c, 0)), data, SCORED)
    assert np.abs(found - expected).to_numpy().max() <= 1e-12


def test_k0_with_an_offset_does_not_equal_the_base_rate(data):
    expected = forecasts(BaseRateForecaster(), data, SCORED)
    found = forecasts(EloForecaster(EloParameters(0, 0.75, -75)), data, SCORED)
    gap = np.abs(found - expected).max(axis=1)
    matches = data.matches().set_index("match_id").loc[gap.index]
    for season, new in (("2011-12", "G"), ("2012-13", "F"), ("2013-14", "H")):
        here = matches["season"] == season
        involved = (matches["home_team_id"] == new) | (matches["away_team_id"] == new)
        assert gap[here & involved].min() > 1e-2
        if season != "2013-14":
            assert gap[here & ~involved].max() <= 1e-12
    # By 2013-14 the offset has carried over: F differs from the others although it is not new.
    carried = (matches["season"] == "2013-14") & (matches["home_team_id"] != "H")
    assert gap[carried & (matches["away_team_id"] != "H")].max() > 1e-2


def test_unchanging_membership_would_hide_the_offset():
    static = dataset(rows_of(dict.fromkeys(ROSTERS, TEAMS)))
    expected = forecasts(BaseRateForecaster(), static, SCORED)
    found = forecasts(EloForecaster(EloParameters(0, 0.75, -75)), static, SCORED)
    assert np.abs(found - expected).to_numpy().max() <= 1e-12  # why ROSTERS must change


# --- Season changes ---


def test_hand_calculated_starting_ratings(data):
    offset = EloParameters(0, 0.75, -75)
    # 2012-13: the 2011-12 mean is (5 x 1500 + 1425) / 6 = 1487.5; A to E start at
    # 1500 + 0.75 x 12.5. F returns after a season away and counts as new.
    expected = {**dict.fromkeys("ABCDE", 1509.375), "F": 1425.0}
    assert starting_ratings(data, "2012-13", offset) == pytest.approx(expected, abs=1e-9)
    # 2013-14: the mean is (5 x 1509.375 + 1425) / 6 = 1495.3125.
    expected = {**dict.fromkeys("ABCD", 1510.546875), "F": 1447.265625, "H": 1425.0}
    assert starting_ratings(data, "2013-14", offset) == pytest.approx(expected, abs=1e-9)
    assert starting_ratings(data, "2010-11", offset) == dict.fromkeys("ABCDEF", 1500.0)


@pytest.mark.parametrize("parameters", [EloParameters(40, 0.5, -75), EloParameters(10, 1.0, 0)])
def test_starting_ratings_follow_from_the_previous_season_only(data, parameters):
    final = state_before(data, first_date(data, "2012-13"), parameters).ratings
    assert set(final) == set("ABCDEG")  # relegated G counts towards the mean
    mean = sum(final.values()) / 6
    found = starting_ratings(data, "2012-13", parameters)
    for team in "ABCDE":
        expected = 1500 + parameters.c * (final[team] - mean)
        assert found[team] == pytest.approx(expected, abs=1e-9)
    # F's own rating from 2010-11 is discarded.
    assert found["F"] == 1500 + parameters.delta
    earlier = state_before(data, first_date(data, "2011-12"), parameters).ratings["F"]
    assert abs(earlier - 1500) > 1


def test_season_change_happens_before_the_first_forecast_of_the_season(data):
    day = first_date(data, "2012-13")
    matches = data.matches()
    ids = list(matches.loc[matches["match_date"] == day, "match_id"])
    history, targets = history_before(data, day), make_targets(data, ids, day)
    found = EloForecaster().predict(history, targets)
    start = starting_ratings(data, "2012-13", DEFAULT)
    terms = home_and_draw_terms(*replay(history, DEFAULT).counts)
    frame = targets.frame()
    expected = [
        davidson_probabilities(start[h], start[a], *terms)
        for h, a in zip(frame["home_team_id"], frame["away_team_id"], strict=True)
    ]
    assert found.tolist() == [list(p) for p in expected]


# --- History growth (D-044) ---


def test_ratings_are_unchanged_when_the_history_grows():
    matches, results, _ = changing_league(("2010-11", *VALIDATION_SEASONS), ())
    data = development_data_from_frames(matches, results)
    dates = sorted(set(matches["match_date"]))
    full = []
    replay(history_before(data, dates[-1] + timedelta(days=1)), DEFAULT, full)
    assert len(full) == len(matches)
    for day in dates[::7]:
        trace = []
        replay(history_before(data, day), DEFAULT, trace)
        assert trace == [t for t in full if t[0] < day]  # bit for bit


def test_earlier_ratings_do_not_depend_on_later_teams_or_results(data):
    cut = first_date(data, "2013-14")
    other = dataset(
        [r for r in rows_of(ROSTERS) if r[2] < cut] + rows_of({"2013-14": "ABWXYZ"}, seed=99)
    )
    end, one, two = date(2014, 7, 31), [], []
    state_before(data, end, trace=one)
    state_before(other, end, trace=two)
    before = [t for t in one if t[0] < cut]
    assert before == [t for t in two if t[0] < cut] and len(before) == 90
    assert one != two


# --- Invalid chronology ---


def test_a_missing_season_is_refused():
    rows = rows_of({"2010-11": "ABCDEF", "2012-13": "ABCDEF"})
    with pytest.raises(EloChronologyError, match="2012-13 cannot follow 2010-11"):
        state_before(dataset(rows), date(2013, 7, 1))


def test_seasons_out_of_order_or_mixed_on_a_date_are_refused():
    late = ("x1", "2010-11", date(2011, 9, 1), "A", "B", 1, 0)
    rows = rows_of({"2010-11": "ABCDEF", "2011-12": "ABCDEF"})
    with pytest.raises(EloChronologyError, match="2010-11 cannot follow 2011-12"):
        state_before(dataset([*rows, late]), date(2012, 7, 1))
    mixed = ("x1", "2010-11", date(2011, 8, 14), "Y", "Z", 1, 0)
    with pytest.raises(EloChronologyError, match="several seasons"):
        state_before(dataset([*rows, mixed]), date(2012, 7, 1))


def test_a_team_playing_twice_on_a_date_is_refused():
    day = date(2011, 8, 13)
    rows = [
        ("m1", "2011-12", day, "A", "B", 1, 0),
        ("m2", "2011-12", day, "C", "A", 1, 0),
    ]
    data = dataset(rows)
    with pytest.raises(EloChronologyError, match="plays twice"):
        state_before(data, date(2011, 9, 1))
    with pytest.raises(EloChronologyError, match="plays twice"):
        EloForecaster().predict(history_before(data, day), make_targets(data, ["m1", "m2"], day))


def test_targets_from_an_earlier_or_skipped_season_are_refused(data):
    state = state_before(data, first_date(data, "2012-13"))
    for season in ("2010-11", "2013-14"):
        with pytest.raises(EloChronologyError, match="cannot follow 2011-12"):
            state.enter_season(season)


def test_next_season():
    assert next_season("2010-11") == "2011-12" and next_season("1998-99") == "1999-00"


# --- Configuration ---


def test_grid_and_default():
    grid = approved_grid()
    assert len(grid) == len(set(grid)) == 24 and DEFAULT in grid
    assert DEFAULT.to_dict() == {"k": 20, "c": 0.75, "delta": -75}
    assert {p.k for p in grid} == {10, 20, 30, 40}
    assert {p.c for p in grid} == {0.5, 0.75, 1.0} and {p.delta for p in grid} == {0, -75}
    # Tie-breaking order: smaller k, then smaller c, then delta nearer 0.
    assert list(grid) == sorted(grid, key=lambda p: (p.k, p.c, abs(p.delta)))


def test_configuration_is_complete_and_can_be_reused():
    model = create_model("elo", {"k": 30, "c": 1, "delta": 0})
    assert model.config() == {
        "k": 30,
        "c": 1.0,
        "delta": 0,
        "draws": "davidson",
        "alpha": 3,
        "initial_rating": 1500,
        "scale": 400,
    }
    assert create_model("elo", model.config()).parameters == model.parameters
    assert create_model("elo").parameters == DEFAULT
    # 1 and 1.0 describe the same model, so they must have the same configuration hash.
    same = create_model("elo", {"k": 30.0, "c": 1.0, "delta": 0.0})
    assert config_sha256(same.config()) == config_sha256(model.config())


@pytest.mark.parametrize(
    "config",
    [
        {"k": 0, "c": 0.75, "delta": 0},
        {"k": 25, "c": 0.75, "delta": 0},
        {"k": 20, "c": 0.6, "delta": 0},
        {"k": 20, "c": 0.75, "delta": 75},
        {"k": True, "c": 0.75, "delta": 0},
        {"k": "20", "c": 0.75, "delta": 0},
        {"k": 20, "c": 0.75},
        {"k": 20, "c": 0.75, "delta": 0, "scale": 500},
        {"k": 20, "c": 0.75, "delta": 0, "goals": True},
        [20, 0.75, 0],
    ],
)
def test_only_approved_configurations_are_accepted(config):
    with pytest.raises(ModelConfigError):
        create_model("elo", config)


def test_k0_is_available_to_tests_only():
    assert EloForecaster(EloParameters(0, 0.75, 0)).config()["k"] == 0
    assert not any(p.k == 0 for p in approved_grid())
    with pytest.raises(ModelConfigError, match="mathematical tests only"):
        create_model("elo", {"k": 0, "c": 0.75, "delta": 0})
