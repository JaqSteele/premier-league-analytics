"""The two goals models: configuration, team rules, references, statelessness. Invented data only.

The shared leakage checks for these models are in test_model_leakage.py.
"""

import copy
import dataclasses
import itertools
import math
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from league_helpers import VALIDATION, changing_league
from test_goals_core import REFERENCES

from pla.evaluation import (
    build_scope,
    canonical_json,
    development_data_from_frames,
    history_before,
    make_targets,
    run_walk_forward,
)
from pla.models import (
    ModelConfigError,
    PoissonForecaster,
    TwoStageDixonColesForecaster,
    create_model,
    goals,
    goals_core,
)
from pla.models.goals import (
    DEFAULT,
    GoalsInputError,
    GoalsParameters,
    approved_grid,
    fit_goals,
    forecast_probabilities,
)

COLUMNS = ["match_id", "season", "match_date", "status", "home_team_id", "away_team_id"]
MODELS = ("poisson", "dixon-coles-2s")


def frames(rows):
    """rows: (season, date, home, away, home goals, away goals); goals None = not played."""
    named = [(f"m{k:04d}", *row) for k, row in enumerate(rows)]
    matches = pd.DataFrame(
        [
            (m, s, d, "scheduled" if x is None else "finished", h, a)
            for m, s, d, h, a, x, _ in named
        ],
        columns=COLUMNS,
    )
    results = pd.DataFrame(
        [(m, x, y) for m, _, _, _, _, x, y in named if x is not None],
        columns=["match_id", "home_goals", "away_goals"],
    )
    return development_data_from_frames(matches, results)


def inputs(data, day, ids=None):
    matches = data.matches()
    ids = list(matches.loc[matches["match_date"] == day, "match_id"]) if ids is None else ids
    return history_before(data, day), make_targets(data, ids, day)


@pytest.fixture(scope="module")
def reference_data():
    zero = date.fromisoformat(REFERENCES["matches"]["day_zero"])
    return frames(
        [
            (f"{2010 + s}-{11 + s}", zero + timedelta(days=d), f"t{h:02d}", f"t{a:02d}", x, y)
            for s, d, h, a, x, y in REFERENCES["matches"]["rows"]
        ]
    )


# --- Configuration ---------------------------------------------------------------------------


def test_grid_default_and_tie_order():
    grid = approved_grid()
    assert len(set(grid)) == 24
    assert {p.half_life_days for p in grid} == {180, 365, 730, 1460}
    assert {p.sigma for p in grid} == {0.10, 0.15, 0.22} and {p.delta for p in grid} == {0.0, 0.10}
    assert list(grid) == sorted(grid, key=lambda p: (p.sigma, -p.half_life_days, p.delta))
    assert DEFAULT == GoalsParameters(365, 0.15, 0.10) and DEFAULT in grid
    assert DEFAULT.kappa == pytest.approx(1 / 0.15**2, rel=1e-15)


def test_recorded_configurations():
    common = {
        "half_life_days": 365,
        "sigma": 0.15,
        "delta": 0.1,
        "weight_reference": "forecast_date",
        "offset_rule": "first_season_after_absence",
        "solver": "damped_newton/1",
        "marginal_omitted_mass": 1e-15,
        "rate_range": [1e-6, 50.0],
    }
    assert create_model("poisson").config() == common
    assert create_model("dixon-coles-2s").config() == common | {
        "rho_rule": "plug_in_all_known_pairs/1"
    }
    for name in MODELS:
        texts = set()
        for p in approved_grid():
            model = create_model(name, p.to_dict())
            assert model.parameters == p
            assert create_model(name, model.config()).config() == model.config()
            texts.add(canonical_json(model.config()))
        assert len(texts) == 24
        same = {"half_life_days": 365.0, "sigma": 0.15, "delta": -0.0}
        text = canonical_json(create_model(name, same).config())
        assert text == canonical_json(
            create_model(name, same | {"half_life_days": 365, "delta": 0}).config()
        )
        assert '"delta":0.0' in text and '"half_life_days":365,' in text
        model = create_model(name)
        model.config()["rate_range"].append(1)
        assert model.config()["rate_range"] == [1e-6, 50.0]


VALID = {"half_life_days": 365, "sigma": 0.15, "delta": 0.1}


@pytest.mark.parametrize(
    "config",
    [
        VALID | {"half_life_days": 100},
        VALID | {"half_life_days": 365.5},
        VALID | {"half_life_days": "365"},
        VALID | {"half_life_days": True},
        VALID | {"half_life_days": None},
        VALID | {"half_life_days": math.inf},
        VALID | {"sigma": 0.2},
        VALID | {"sigma": 0},
        VALID | {"sigma": math.nan},
        VALID | {"sigma": [0.15]},
        VALID | {"delta": 0.05},
        VALID | {"delta": -0.1},
        VALID | {"delta": False},
        VALID | {"delta": math.nan},
        VALID | {"rho": 0.1},
        {"half_life_days": 365, "sigma": 0.15},
        VALID | {"solver": "damped_newton/1"},  # some fixed settings but not all
        PoissonForecaster().config() | {"solver": "other"},
        PoissonForecaster().config() | {"rate_range": [1e-6, 60.0]},
        [365, 0.15, 0.1],
        "default",
    ],
    ids=str,
)
@pytest.mark.parametrize("name", MODELS)
def test_only_approved_configurations_are_accepted(name, config):
    with pytest.raises(ModelConfigError):
        create_model(name, config)


def test_a_configuration_cannot_move_between_the_models():
    with pytest.raises(ModelConfigError):
        create_model("poisson", create_model("dixon-coles-2s").config())
    with pytest.raises(ModelConfigError):
        create_model("dixon-coles-2s", create_model("poisson").config())
    with pytest.raises(ModelConfigError, match="GoalsParameters"):
        PoissonForecaster(VALID)


# --- Agreement with independent references ---------------------------------------------------


@pytest.mark.parametrize("case", range(len(REFERENCES["fits"])))
def test_whole_fit_agrees_with_scipy_references(case, reference_data):
    r = REFERENCES["fits"][case]
    day = date.fromisoformat(REFERENCES["matches"]["day_zero"]) + timedelta(days=r["day"])
    parameters = GoalsParameters(r["half_life_days"], r["sigma"], r["delta"])
    history, targets = inputs(reference_data, day)
    fit = fit_goals(history, targets, parameters, estimate_rho=True)
    assert fit.teams == tuple(f"t{t:02d}" for t in r["teams"])
    assert fit.new_teams == tuple(f"t{t:02d}" for t in r["new_teams"])
    for ours, theirs in (
        ((fit.intercept, fit.home_advantage), (r["intercept"], r["home_advantage"])),
        (fit.attack, r["attack"]),
        (fit.defence, r["defence"]),
    ):
        assert np.abs(np.subtract(ours, theirs)).max() <= 1e-9
    assert fit.rho.status == r["rho_status"]
    assert fit.rho.rho == pytest.approx(r["rho"], abs=1e-9)
    assert (fit.rho.lower, fit.rho.upper) == pytest.approx(
        (r["rho_lower"], r["rho_upper"]), abs=1e-9
    )

    fixtures = targets.frame()[["home_team_id", "away_team_id"]].itertuples(index=False, name=None)
    expected = {(f"t{t['home']:02d}", f"t{t['away']:02d}"): t for t in r["targets"]}
    order = [expected[pair] for pair in fixtures]
    assert np.log(fit.home_rates) == pytest.approx(np.log([t["lam"] for t in order]), abs=1e-9)
    assert np.log(fit.away_rates) == pytest.approx(np.log([t["mu"] for t in order]), abs=1e-9)
    for name, column in (("poisson", "poisson"), ("dixon-coles-2s", "two_stage")):
        probabilities = create_model(name, parameters.to_dict()).predict(history, targets)
        assert np.abs(probabilities - [t[column] for t in order]).max() <= 1e-9


def test_references_cover_the_grid_and_short_histories():
    used = {(r["half_life_days"], r["sigma"], r["delta"]) for r in REFERENCES["fits"]}
    assert used == {(p.half_life_days, p.sigma, p.delta) for p in approved_grid()}
    assert len(REFERENCES["fits"]) == 27


# --- Team rules (D-052) ----------------------------------------------------------------------

# Season 1: a b c d. Season 2: a b c e (e is promoted, d relegated). Season 3: a b d e
# (d returns). Season 4 starts with a b d f (f is new, e relegated).
MEMBERS = {"2010-11": "abcd", "2011-12": "abce", "2012-13": "abde", "2013-14": "abdf"}


def small_league(change=None):
    rng = np.random.default_rng(3)
    rows = []
    for season, teams in MEMBERS.items():
        start = date(int(season[:4]), 8, 14)
        for r, (home, away) in enumerate(itertools.permutations(teams, 2)):
            goals_ = int(rng.poisson(1.5)), int(rng.poisson(1.2))
            rows.append((season, start + timedelta(days=7 * r), home, away, *goals_))
    return rows if change is None else change(rows)


def fit_on(rows, day, parameters=DEFAULT, ids=None):
    return fit_goals(*inputs(frames(rows), day, ids), parameters, estimate_rho=True)


def test_new_teams_season_by_season():
    rows = small_league()
    first = {s: date(int(s[:4]), 8, 14) for s in MEMBERS}
    late = timedelta(days=77)  # the last match of each small season
    assert fit_on(rows, first["2010-11"] + late).new_teams == ()  # the first season has none
    # On a season's first day only that day's targets (a against b) are known to be in it.
    assert fit_on(rows, first["2011-12"]).new_teams == ()
    assert fit_on(rows, first["2011-12"] + late).new_teams == ("e",)
    assert fit_on(rows, first["2012-13"] + late).new_teams == ("d",)  # returning counts as new
    assert fit_on(rows, first["2013-14"]).new_teams == ()  # the offset of d has ended
    final = fit_on(rows, first["2013-14"] + late)
    assert final.new_teams == ("f",)
    assert final.teams == tuple("abcdef")  # relegated teams stay in the fit
    assert final.n_matches == 47


def test_prior_means_enter_the_centring_and_a_new_team_starts_at_minus_delta():
    # f's first match of all: it has no data, so its estimates are exactly the prior mean.
    rows = small_league()
    day = next(d for s, d, h, a, *_ in rows if "f" in (h, a))
    fit = fit_on(rows, day)
    f = fit.teams.index("f")
    assert (fit.attack[f], fit.defence[f]) == pytest.approx((-0.1, -0.1), abs=1e-12)
    assert math.fsum(fit.attack) == pytest.approx(-0.1, abs=1e-12)
    assert math.fsum(fit.defence) == pytest.approx(-0.1, abs=1e-12)
    neutral = fit_on(rows, day, GoalsParameters(365, 0.15, 0.0))
    assert neutral.attack[f] == pytest.approx(0, abs=1e-12)


def test_the_offset_ends_abruptly_with_the_season():
    """D-052's accepted limitation: the same history, read one season later, moves the estimate."""
    rows = small_league()
    neutral, offset = GoalsParameters(365, 0.15, 0.0), GoalsParameters(365, 0.15, 0.10)
    end = date(2012, 8, 14) + timedelta(days=77)
    during = [fit_on(rows, end, p) for p in (neutral, offset)]
    k = during[0].teams.index("d")
    assert during[1].attack[k] < during[0].attack[k] - 0.02
    # From the next season's first date the offset has no effect at all.
    after = [fit_on(rows, date(2013, 8, 14), p) for p in (neutral, offset)]
    assert (after[0].attack, after[0].defence) == (after[1].attack, after[1].defence)


def test_old_matches_of_a_returning_team_are_kept_with_their_weights():
    rows = small_league()
    day = date(2012, 8, 14) + timedelta(days=77)
    base = fit_on(rows, day)

    def change(rows):
        k = next(i for i, r in enumerate(rows) if r[0] == "2010-11" and r[2] == "d")
        rows[k] = (*rows[k][:4], rows[k][4] + 5, rows[k][5])
        return rows

    changed = fit_on(small_league(change), day)
    k = base.teams.index("d")
    assert changed.attack[k] > base.attack[k]
    ages = [(day - r[1]).days for r in rows if r[1] < day]
    assert base.total_weight == pytest.approx(math.fsum(0.5 ** (a / 365) for a in ages), rel=1e-14)


def test_weights_are_measured_from_the_forecast_date():
    days = pd.Series([date(2012, 1, 1), date(2011, 1, 1)])
    assert goals._weights(days, date(2012, 12, 31), 365).tolist() == [0.5, 0.25]
    with pytest.raises(GoalsInputError, match="on or after the forecast date"):
        goals._weights(days, date(2012, 1, 1), 365)


def test_a_match_without_a_result_adds_its_teams_only():
    rows = small_league()
    day = date(2011, 8, 14)
    base = fit_on(rows, day)
    extra = [*rows, ("2010-11", date(2011, 5, 1), "a", "z", None, None)]
    ids = ["m0012"]
    fit = fit_on(extra, day, ids=ids)
    assert fit.teams == (*base.teams, "z") and fit.n_matches == base.n_matches
    assert fit.home_rates == pytest.approx(base.home_rates, rel=1e-13)


# --- Same-date dependence --------------------------------------------------------------------


def predictions(data, day, ids, parameters=DEFAULT):
    history, targets = inputs(data, day, ids)
    rows = TwoStageDixonColesForecaster(parameters).predict(history, targets)
    return dict(zip(targets.match_ids, map(tuple, rows), strict=True))


def test_other_targets_change_nothing_unless_a_team_becomes_known_or_new(reference_data):
    zero = date.fromisoformat(REFERENCES["matches"]["day_zero"])
    matches = reference_data.matches()
    day = zero + timedelta(days=REFERENCES["fits"][5]["day"])
    ids = list(matches.loc[matches["match_date"] == day, "match_id"])
    whole = predictions(reference_data, day, ids)
    assert whole == predictions(reference_data, day, ids[::-1])
    for match_id in ids:  # every team already played this season: identical bit for bit
        assert predictions(reference_data, day, [match_id])[match_id] == whole[match_id]


def first_appearance(matches, team, season):
    playing = (matches["home_team_id"] == team) | (matches["away_team_id"] == team)
    row = matches[playing & (matches["season"] == season)].iloc[0]
    return row["match_id"], row["match_date"]


def test_adding_a_team_never_seen_before_barely_moves_the_other_forecasts(reference_data):
    matches = reference_data.matches()
    seen = matches.groupby("home_team_id")["season"].min()
    team = seen[seen == "2011-12"].index[0]
    match_id, day = first_appearance(matches, team, "2011-12")
    ids = list(matches.loc[matches["match_date"] == day, "match_id"])
    others = [m for m in ids if m != match_id]
    whole, alone = (predictions(reference_data, day, i) for i in (ids, others))
    assert max(np.abs(np.subtract(whole[m], alone[m])).max() for m in others) <= 1e-12


def test_adding_a_returning_team_moves_the_other_forecasts_slightly(reference_data):
    """D-052's accepted limitation: its prior mean changes, and with it the whole fit."""
    match_id, day = first_appearance(reference_data.matches(), "t01", "2013-14")
    matches = reference_data.matches()
    ids = list(matches.loc[matches["match_date"] == day, "match_id"])
    others = [m for m in ids if m != match_id]
    whole, alone = (predictions(reference_data, day, i) for i in (ids, others))
    change = max(np.abs(np.subtract(whole[m], alone[m])).max() for m in others)
    assert 1e-9 < change < 2e-3
    no_offset = GoalsParameters(365, 0.15, 0.0)
    whole, alone = (predictions(reference_data, day, i, no_offset) for i in (ids, others))
    assert whole == {match_id: whole[match_id]} | alone  # without an offset nothing changes


# --- rho in the model ------------------------------------------------------------------------


def test_rho_is_admissible_for_every_pair_of_known_teams(reference_data):
    day = date.fromisoformat(REFERENCES["matches"]["day_zero"]) + timedelta(days=1116)
    fit = fit_goals(*inputs(reference_data, day), DEFAULT, estimate_rho=True)
    a, d = np.array(fit.attack), np.array(fit.defence)
    largest = largest_product = 0.0
    for i, j in itertools.permutations(range(len(a)), 2):
        lam = math.exp(fit.intercept + fit.home_advantage + a[i] - d[j])
        mu = math.exp(fit.intercept + a[j] - d[i])
        largest, largest_product = max(largest, lam, mu), max(largest_product, lam * mu)
        for rho in (fit.rho.lower * (1 - 1e-12), fit.rho.upper * (1 - 1e-12), fit.rho.rho):
            assert goals_core.low_score_factors(lam, mu, rho).min() >= 0
    assert fit.rho.lower == pytest.approx(-1 / largest, rel=1e-12)
    assert fit.rho.upper == pytest.approx(min(1, 1 / largest_product), rel=1e-12)


def test_poisson_never_touches_rho(reference_data, monkeypatch):
    day = date.fromisoformat(REFERENCES["matches"]["day_zero"]) + timedelta(days=1116)
    history, targets = inputs(reference_data, day)
    before = PoissonForecaster().predict(history, targets)
    fit = fit_goals(history, targets, DEFAULT, estimate_rho=False)
    assert fit.rho is None

    def fail(*args, **kwargs):
        raise goals.ConvergenceError("rho was used")

    for name in ("fit_rho", "rho_interval", "known_pair_rates"):
        monkeypatch.setattr(goals, name, fail)
    assert np.array_equal(PoissonForecaster().predict(history, targets), before)
    with pytest.raises(goals.ConvergenceError, match="rho was used"):
        TwoStageDixonColesForecaster().predict(history, targets)


def test_same_rates_and_exact_equivalence_at_rho_zero(reference_data):
    day = date.fromisoformat(REFERENCES["matches"]["day_zero"]) + timedelta(days=1116)
    history, targets = inputs(reference_data, day)
    plain = fit_goals(history, targets, DEFAULT, estimate_rho=False)
    two_stage = fit_goals(history, targets, DEFAULT, estimate_rho=True)
    assert dataclasses.replace(two_stage, rho=None) == plain
    zero = dataclasses.replace(two_stage, rho=dataclasses.replace(two_stage.rho, rho=0.0))
    assert np.array_equal(forecast_probabilities(zero), forecast_probabilities(plain))
    assert not np.array_equal(forecast_probabilities(two_stage), forecast_probabilities(plain))


def test_flat_rho_makes_the_two_models_equal():
    scores = [(2, 1), (3, 0), (0, 2), (1, 2), (4, 1), (2, 2)]  # no 0-0, 0-1, 1-0 or 1-1
    pairs = itertools.permutations("abcd", 2)
    rows = [
        ("2010-11", date(2010, 8, 14) + timedelta(days=7 * k), h, a, *scores[k % 6])
        for k, (h, a) in enumerate(pairs)
    ]
    day = rows[-1][1]
    history, targets = inputs(frames(rows), day)
    assert fit_goals(history, targets, DEFAULT, estimate_rho=True).rho.status == "flat"
    poisson, two_stage = (create_model(name).predict(history, targets) for name in MODELS)
    assert np.array_equal(poisson, two_stage)


# --- Invalid histories -----------------------------------------------------------------------


def season(label, teams="abcd", goals_=(2, 1)):
    start = date(int(label[:4]), 8, 14)
    return [
        (label, start + timedelta(days=7 * k), h, a, *goals_)
        for k, (h, a) in enumerate(itertools.permutations(teams, 2))
    ]


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (season("2010-11") + season("2012-13"), "missing or out of order"),
        (
            [
                *season("2010-11"),
                ("2010-11", date(2011, 9, 26), "c", "d", 1, 1),
                *season("2011-12"),
            ],
            "missing or out of order",
        ),
        (
            [
                *season("2010-11"),
                ("2010-11", date(2011, 8, 14), "c", "d", 1, 1),
                *season("2011-12"),
            ],
            "several seasons",
        ),
        ([*season("2010-11"), ("2010-11", date(2010, 8, 14), "a", "c", 1, 1)], "twice on"),
        (season("2010-11", goals_=(0, 1)), "no finite solution"),
        (season("2010-11", goals_=(1, 0)), "no finite solution"),
        (season("2010-11")[:1], "no results"),
    ],
    ids=[
        "missing season",
        "out of order",
        "two seasons",
        "team twice",
        "no home goals",
        "no away goals",
        "empty",
    ],
)
@pytest.mark.parametrize("name", MODELS)
def test_invalid_histories_are_refused(name, rows, message):
    history, targets = inputs(frames(rows), max(r[1] for r in rows))
    with pytest.raises(GoalsInputError, match=message):
        create_model(name).predict(history, targets)


def test_unsupported_rates_stop_the_forecast(monkeypatch):
    history, targets = inputs(frames(season("2010-11")), date(2010, 10, 30))
    monkeypatch.setattr(goals_core, "RATE_RANGE", (1e-6, 1.0))
    with pytest.raises(GoalsInputError, match="unsupported goal rates"):
        PoissonForecaster().predict(history, targets)


def test_wrong_arguments_are_refused(reference_data):
    history, targets = inputs(reference_data, date(2011, 9, 4), None)
    with pytest.raises(TypeError, match="History"):
        PoissonForecaster().predict(history.matches(), targets)
    with pytest.raises(TypeError, match="Targets"):
        PoissonForecaster().predict(history, targets.frame())
    other = history_before(reference_data, date(2012, 1, 1))
    with pytest.raises(ValueError, match="same as_of"):
        PoissonForecaster().predict(other, targets)
    with pytest.raises(ModelConfigError):
        fit_goals(history, targets, VALID, estimate_rho=True)


# --- State, immutability and the driver ------------------------------------------------------


@pytest.mark.parametrize("name", MODELS)
def test_models_keep_no_state(name, reference_data):
    days = [date(2012, 3, 4), date(2013, 11, 6), date(2011, 9, 4)]
    model = create_model(name)
    before = copy.deepcopy(vars(model))
    modules = [{k: id(v) for k, v in vars(m).items()} for m in (goals, goals_core)]
    first = [model.predict(*inputs(reference_data, d)) for d in days]
    assert vars(model) == before and list(before) == ["parameters"]
    assert modules == [{k: id(v) for k, v in vars(m).items()} for m in (goals, goals_core)]
    again = [model.predict(*inputs(reference_data, d)) for d in days[::-1]][::-1]
    fresh = [create_model(name).predict(*inputs(reference_data, d)) for d in days]
    for a, b, c in zip(first, again, fresh, strict=True):
        assert np.array_equal(a, b) and np.array_equal(a, c)


@pytest.mark.parametrize("name", MODELS)
def test_forecasts_come_from_the_reported_fit(name, reference_data):
    history, targets = inputs(reference_data, date(2013, 11, 6))
    model = create_model(name)
    fit = fit_goals(history, targets, DEFAULT, estimate_rho=model.estimates_rho)
    assert np.array_equal(forecast_probabilities(fit), model.predict(history, targets))
    assert fit.match_ids == targets.match_ids and fit.as_of == targets.as_of
    assert fit == fit_goals(history, targets, DEFAULT, estimate_rho=model.estimates_rho)
    hash(fit)  # only immutable contents
    for part in (fit, fit.solver, fit.parameters, *([fit.rho] if fit.rho else [])):
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(part, dataclasses.fields(part)[0].name, None)


@pytest.mark.parametrize("name", MODELS)
def test_repeated_walk_forward_runs_are_identical(name):
    matches, results, _ = changing_league()
    data = development_data_from_frames(matches, results)
    scope = build_scope(data, list(VALIDATION))
    runs = [run_walk_forward(create_model(name), data, scope, run_id="goals-1") for _ in range(2)]
    assert runs[0].forecasts.frame().equals(runs[1].forecasts.frame())
    assert runs[0].manifest.model_id == name and runs[0].manifest.model_version == "1"
    assert '"solver":"damped_newton/1"' in runs[0].manifest.config_json
