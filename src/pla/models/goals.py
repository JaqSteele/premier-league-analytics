"""Goals models: penalised Poisson and two-stage Dixon-Coles (decisions D-051 to D-056).

`poisson` fits team strengths to past scores and turns the two goal rates into 1X2 probabilities,
assuming independent Poisson goals. `dixon-coles-2s` uses the same rates and then estimates rho,
which changes the probabilities of 0-0, 0-1, 1-0 and 1-1, with those rates held fixed. That is a
simplified plug-in estimator, not the jointly fitted Dixon-Coles model. `poisson` never estimates
rho. The equations and numerical rules are in `pla.models.goals_core`.

**Weights.** A match played on date t counts 0.5^((D - t) / H) in a forecast for date D.

**Teams.** Every team in the eligible history or among D's targets is in the fit, relegated ones
included. A team is *new* if it appears in D's season but not in the season before. The first
season of the history has no new teams. A new team's attack and defence are shrunk towards
-delta, every other team's towards 0; older matches of a returning team keep their weights.
Only the history and D's targets are read, never a fixture list.

Two consequences of these rules, both accepted in D-052:

- **Abrupt transition.** The offset ends when the next season starts, so a team's estimates then
  move (by about 0.06 in simulations) without any new result.
- **Same-date dependence.** A team's first appearance of a season can be as a target. If it is a
  returning team, this changes its prior mean, which changes the fit and so, slightly (at most
  0.0007 in simulations), the forecasts of the other matches on D. The order of the targets
  changes nothing, nor do further targets between teams already seen this season or last.

The models are stateless: `predict` calls `fit_goals`, uses its result and keeps nothing.
"""

from __future__ import annotations

import datetime as dt
import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pla.evaluation.history import History
from pla.evaluation.targets import Targets
from pla.models.base import ModelConfigError, check_inputs
from pla.models.elo import next_season
from pla.models.goals_core import (
    MARGINAL_OMITTED,
    RATE_RANGE,
    ConvergenceError,
    GoalsInputError,
    MatchData,
    RhoFit,
    SolverDiagnostics,
    fit_poisson,
    fit_rho,
    known_pair_rates,
    outcome_probabilities,
    rate_tables,
    rho_interval,
)

# D-056's grid. The order of each tuple is the tie-breaking order.
SIGMA_GRID = (0.10, 0.15, 0.22)
HALF_LIFE_GRID = (1460, 730, 365, 180)
DELTA_GRID = (0.0, 0.10)


# --- Configuration ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GoalsParameters:
    """One approved configuration: half-life in days, shrinkage scale and new-team offset."""

    half_life_days: int
    sigma: float
    delta: float

    def __post_init__(self) -> None:
        for name, allowed, kind in (
            ("half_life_days", HALF_LIFE_GRID, int),
            ("sigma", SIGMA_GRID, float),
            ("delta", DELTA_GRID, float),
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ModelConfigError(f"{name} must be a number, got {value!r}")
            if value not in allowed:  # also refuses infinities and values that are not numbers
                raise ModelConfigError(f"{name} must be one of {sorted(allowed)}, got {value!r}")
            # One type each, so equal configurations always have the same configuration hash
            # (adding 0 turns -0.0 into 0.0).
            object.__setattr__(self, name, kind(value) + 0)

    @classmethod
    def from_dict(cls, value: object) -> GoalsParameters:
        if not isinstance(value, dict) or set(value) != {"half_life_days", "sigma", "delta"}:
            raise ModelConfigError(
                f"a goals configuration needs exactly half_life_days, sigma, delta: {value!r}"
            )
        return cls(**value)

    def to_dict(self) -> dict:
        return {"half_life_days": self.half_life_days, "sigma": self.sigma, "delta": self.delta}

    @property
    def kappa(self) -> float:
        return self.sigma**-2


DEFAULT = GoalsParameters(365, 0.15, 0.10)


def approved_grid() -> tuple[GoalsParameters, ...]:
    """The 24 configurations in tie-breaking order: smaller sigma, longer H, then delta = 0."""
    return tuple(
        GoalsParameters(half_life, sigma, delta)
        for sigma in SIGMA_GRID
        for half_life in HALF_LIFE_GRID
        for delta in DELTA_GRID
    )


# --- Fitting ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class GoalsFit:
    """Everything about one date's fit. Immutable, and never kept by a model.

    Forecasts are calculated from this object and nothing else, so a later diagnostic replay
    that calls `fit_goals` with the same inputs describes exactly the fit behind a forecast.
    """

    as_of: dt.date
    parameters: GoalsParameters
    teams: tuple[str, ...]
    new_teams: tuple[str, ...]
    n_matches: int
    total_weight: float
    intercept: float
    home_advantage: float
    attack: tuple[float, ...]  # in the order of `teams`, as is `defence`
    defence: tuple[float, ...]
    match_ids: tuple[str, ...]
    home_rates: tuple[float, ...]  # in the order of `match_ids`, as are `away_rates`
    away_rates: tuple[float, ...]
    solver: SolverDiagnostics
    rho: RhoFit | None  # None: independent Poisson, rho not estimated


def _check_calendar(fixtures: pd.DataFrame) -> None:
    """Seasons are consecutive and in date order, and no team plays twice on one date."""
    days = fixtures[["match_date", "season"]].drop_duplicates().sort_values("match_date")
    if days["match_date"].duplicated().any():
        raise GoalsInputError("matches on one date belong to several seasons")
    seasons = list(days["season"])
    for before, after in itertools.pairwise(seasons):
        if after not in (before, next_season(before)):
            raise GoalsInputError(
                f"{after} cannot follow {before}: a season is missing or out of order"
            )
    day = fixtures["match_date"]
    playing = pd.concat(
        [
            pd.DataFrame({"day": day, "team": fixtures["home_team_id"]}),
            pd.DataFrame({"day": day, "team": fixtures["away_team_id"]}),
        ]
    )
    twice = playing[playing.duplicated()]
    if not twice.empty:
        raise GoalsInputError(f"a team plays twice on {twice['day'].iloc[0]}")


def _new_teams(fixtures: pd.DataFrame, season: str) -> frozenset[str]:
    """Teams seen in `season` but not in the season before, unless `season` is the first."""
    members: dict[str, set[str]] = {}
    for label, group in fixtures.groupby("season"):
        members[label] = set(group["home_team_id"]) | set(group["away_team_id"])
    if season == min(members):
        return frozenset()
    before = next(s for s in members if next_season(s) == season)
    return frozenset(members[season] - members[before])


def _weights(match_dates: pd.Series, as_of: dt.date, half_life_days: int) -> np.ndarray:
    age = np.array([(as_of - day).days for day in match_dates], dtype=np.float64)
    if (age <= 0).any():
        raise GoalsInputError("the history contains matches on or after the forecast date")
    return 0.5 ** (age / half_life_days)


def _fit(
    matches: pd.DataFrame,
    results: pd.DataFrame,
    targets: pd.DataFrame,
    as_of: dt.date,
    parameters: GoalsParameters,
    estimate_rho: bool,
) -> GoalsFit:
    columns = ["season", "match_date", "home_team_id", "away_team_id"]
    fixtures = pd.concat([matches[columns], targets[columns]], ignore_index=True)
    _check_calendar(fixtures)
    teams = tuple(sorted(set(fixtures["home_team_id"]) | set(fixtures["away_team_id"])))
    position = {team: i for i, team in enumerate(teams)}
    new = _new_teams(fixtures, targets["season"].iloc[0])

    # A match without a result adds its teams (as in D-049) but nothing to the likelihood.
    played = matches.merge(results, on="match_id", how="inner", validate="1:1")
    if played.empty:
        raise GoalsInputError("the history has no results to fit")
    data = MatchData(
        home=played["home_team_id"].map(position).to_numpy(),
        away=played["away_team_id"].map(position).to_numpy(),
        home_goals=played["home_goals"].to_numpy(),
        away_goals=played["away_goals"].to_numpy(),
        weights=_weights(played["match_date"], as_of, parameters.half_life_days),
        n_teams=len(teams),
    )
    means = np.array([-parameters.delta if team in new else 0.0 for team in teams])
    theta, solver = fit_poisson(data, parameters.kappa, means)
    home_rates, away_rates = rate_tables(theta, len(teams))

    rho = None
    if estimate_rho:
        lower, upper = rho_interval(*known_pair_rates(theta, len(teams)))
        rho = fit_rho(
            data.home_goals,
            data.away_goals,
            home_rates[data.home, data.away],
            away_rates[data.home, data.away],
            data.weights,
            lower,
            upper,
        )
    pairs = [
        (position[home], position[away])
        for home, away in zip(targets["home_team_id"], targets["away_team_id"], strict=True)
    ]
    n = len(teams)
    return GoalsFit(
        as_of=as_of,
        parameters=parameters,
        teams=teams,
        new_teams=tuple(sorted(new)),
        n_matches=len(played),
        total_weight=float(data.weights.sum()),
        intercept=float(theta[0]),
        home_advantage=float(theta[1]),
        attack=tuple(theta[2 : 2 + n].tolist()),
        defence=tuple(theta[2 + n :].tolist()),
        match_ids=tuple(targets["match_id"]),
        home_rates=tuple(float(home_rates[pair]) for pair in pairs),
        away_rates=tuple(float(away_rates[pair]) for pair in pairs),
        solver=solver,
        rho=rho,
    )


def fit_goals(
    history: History, targets: Targets, parameters: GoalsParameters, *, estimate_rho: bool
) -> GoalsFit:
    """Fit the goals model for one date. A pure function of its arguments.

    With `estimate_rho` false nothing about rho is calculated, so the independent Poisson model
    cannot fail because of it.
    """
    check_inputs(history, targets)
    if not isinstance(parameters, GoalsParameters):
        raise ModelConfigError("parameters must be GoalsParameters")
    return _fit(
        history.matches(),
        history.results(),
        targets.frame(),
        targets.as_of,
        parameters,
        estimate_rho,
    )


def forecast_probabilities(fit: GoalsFit) -> np.ndarray:
    """(n, 3) probabilities in H, D, A order, one row per target of the fit."""
    rho = 0.0 if fit.rho is None else fit.rho.rho
    return np.array(
        [
            outcome_probabilities(lam, mu, rho)
            for lam, mu in zip(fit.home_rates, fit.away_rates, strict=True)
        ],
        dtype=np.float64,
    )


# --- Models ----------------------------------------------------------------------------------


class _GoalsForecaster:
    model_id: str
    model_version = "1"
    estimates_rho: bool

    def __init__(self, parameters: GoalsParameters = DEFAULT):
        if not isinstance(parameters, GoalsParameters):
            raise ModelConfigError("parameters must be GoalsParameters")
        self.parameters = parameters

    @classmethod
    def _fixed(cls) -> dict:
        """The settings that are not tuned. A change to any of them needs a new model version."""
        fixed = {
            "weight_reference": "forecast_date",
            "offset_rule": "first_season_after_absence",
            "solver": "damped_newton/1",
            "marginal_omitted_mass": MARGINAL_OMITTED,
            "rate_range": list(RATE_RANGE),
        }
        if cls.estimates_rho:
            fixed["rho_rule"] = "plug_in_all_known_pairs/1"
        return fixed

    @classmethod
    def from_config(cls, config: dict | None):
        """The default, or one of the 24 approved configurations: half_life_days, sigma, delta.

        A complete recorded configuration (`config()`) is accepted too, if every fixed setting
        is present and unchanged.
        """
        if config is None or config == {}:
            return cls()
        if not isinstance(config, dict):
            raise ModelConfigError(f"a goals configuration must be an object, got {config!r}")
        fixed = cls._fixed()
        if all(key in config and config[key] == value for key, value in fixed.items()):
            config = {key: value for key, value in config.items() if key not in fixed}
        return cls(GoalsParameters.from_dict(config))

    def config(self) -> dict:
        return {**self.parameters.to_dict(), **self._fixed()}

    def predict(self, history: History, targets: Targets) -> np.ndarray:
        return forecast_probabilities(
            fit_goals(history, targets, self.parameters, estimate_rho=self.estimates_rho)
        )


class PoissonForecaster(_GoalsForecaster):
    """Independent Poisson goals. rho is never estimated."""

    model_id = "poisson"
    estimates_rho = False


class TwoStageDixonColesForecaster(_GoalsForecaster):
    """Simplified two-stage (plug-in) Dixon-Coles. Not the jointly fitted model."""

    model_id = "dixon-coles-2s"
    estimates_rho = True


__all__ = [
    "DEFAULT",
    "ConvergenceError",
    "GoalsFit",
    "GoalsInputError",
    "GoalsParameters",
    "PoissonForecaster",
    "TwoStageDixonColesForecaster",
    "approved_grid",
    "fit_goals",
    "forecast_probabilities",
]
