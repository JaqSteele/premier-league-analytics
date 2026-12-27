"""Davidson Elo (decisions D-038 to D-041, D-044, D-045).

For ratings r_h (home) and r_a (away):

    theta = (r_h - r_a) ln(10) / 400 + eta
    P(home) : P(draw) : P(away) = exp(theta / 2) : nu : exp(-theta / 2)
    E = P(home) + P(draw) / 2,   r_h += K (S - E),   r_a -= K (S - E)

with S = 1, 1/2 or 0 for a home win, draw or away win. eta = ln(p_H / p_A) and
nu = p_D / sqrt(p_H p_A) come from the smoothed base rates (D-034) of all results before the date
concerned, so with equal ratings the forecast is exactly the base-rate baseline.

The models are stateless: every `predict` call replays the history from its first match. Matches
are processed by date. Every forecast for a date is made before any of that date's updates.

**New season.** A team that played in the previous season starts at 1500 + c (r - m), with r its
final rating and m the unweighted mean final rating of all that season's teams. Any other team,
including a returning one, starts at 1500 + Delta. A starting rating is looked up when a team
first appears, from values fixed when the previous season ended, so nothing depends on which
teams will appear later. Teams in the first season of the history start at 1500.

`elo` has one configuration. `elo-season-ahead` has one per validation season and uses only the
target season's entry, for the whole replay (D-045).
"""

from __future__ import annotations

import datetime as dt
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from pla.evaluation.history import History
from pla.evaluation.periods import VALIDATION_SEASONS
from pla.evaluation.targets import Targets
from pla.models.base import ModelConfigError, check_inputs
from pla.models.base_rate import ALPHA

INITIAL_RATING = 1500.0
SCALE = 400
_RATE = math.log(10) / SCALE

# D-041's grid. The order of each tuple is the tie-breaking order.
K_GRID = (10, 20, 30, 40)
C_GRID = (0.5, 0.75, 1.0)
DELTA_GRID = (0, -75)

_FIXED = {"draws": "davidson", "alpha": ALPHA, "initial_rating": 1500, "scale": SCALE}


class EloChronologyError(ValueError):
    """The matches cannot be replayed: a season is missing or out of order, or a team plays
    twice on one date."""


# --- Configuration ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EloParameters:
    """One configuration. K = 0 is accepted here for mathematical tests only (D-044)."""

    k: int
    c: float
    delta: int

    def __post_init__(self) -> None:
        for name, allowed in (("k", (0, *K_GRID)), ("c", C_GRID), ("delta", DELTA_GRID)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ModelConfigError(f"Elo {name} must be a number, got {value!r}")
            if value not in allowed:
                raise ModelConfigError(f"Elo {name} must be one of {allowed}, got {value!r}")
        # One type each, so equal configurations always have the same configuration hash.
        object.__setattr__(self, "k", int(self.k))
        object.__setattr__(self, "c", float(self.c))
        object.__setattr__(self, "delta", int(self.delta))

    @classmethod
    def from_dict(cls, value: object) -> EloParameters:
        """An approved configuration: exactly k, c and delta, all from the grid (K = 0 is not)."""
        if not isinstance(value, dict) or set(value) != {"k", "c", "delta"}:
            raise ModelConfigError(f"an Elo configuration needs exactly k, c, delta: {value!r}")
        parameters = cls(**value)
        if parameters.k == 0:
            raise ModelConfigError("Elo k = 0 is for mathematical tests only (D-044)")
        return parameters

    def to_dict(self) -> dict:
        return {"k": self.k, "c": self.c, "delta": self.delta}


DEFAULT = EloParameters(20, 0.75, -75)


def approved_grid() -> tuple[EloParameters, ...]:
    """The 24 configurations in tie-breaking order: smaller K, smaller c, Delta nearer 0."""
    return tuple(EloParameters(k, c, delta) for k in K_GRID for c in C_GRID for delta in DELTA_GRID)


# --- Mathematics -----------------------------------------------------------------------------


def home_and_draw_terms(home: int, draws: int, away: int) -> tuple[float, float]:
    """(eta, ln nu) from the counts of earlier home wins, draws and away wins."""
    # The common divisor N + ALPHA of the smoothed rates cancels in both terms.
    log_h, log_d, log_a = (math.log(n + ALPHA / 3) for n in (home, draws, away))
    return log_h - log_a, log_d - (log_h + log_a) / 2


def davidson_probabilities(
    r_home: float, r_away: float, eta: float, log_nu: float
) -> tuple[float, float, float]:
    """P(home), P(draw), P(away). The largest weight is scaled to 1, so nothing can overflow."""
    half = ((r_home - r_away) * _RATE + eta) / 2
    top = max(half, log_nu, -half)
    home, draw, away = math.exp(half - top), math.exp(log_nu - top), math.exp(-half - top)
    total = home + draw + away
    return home / total, draw / total, away / total


def next_season(season: str) -> str:
    """The label after `season`: 2011-12 after 2010-11."""
    year = int(season[:4]) + 1
    return f"{year}-{(year + 1) % 100:02d}"


# --- Replay ----------------------------------------------------------------------------------


@dataclass
class EloState:
    """Ratings and outcome counts after some dates. Used within a single `predict` call."""

    parameters: EloParameters
    season: str | None = None
    ratings: dict[str, float] = field(default_factory=dict)
    counts: list[int] = field(default_factory=lambda: [0, 0, 0])
    _starting: dict[str, float] | None = None  # None during the first season

    def enter_season(self, season: str) -> None:
        """Move to `season`, which must be the current one or the one after it."""
        if season == self.season:
            return
        if self.season is not None:
            if season != next_season(self.season):
                raise EloChronologyError(
                    f"{season} cannot follow {self.season}: a season is missing or out of order"
                )
            mean = math.fsum(self.ratings.values()) / len(self.ratings)
            c = self.parameters.c
            self._starting = {t: INITIAL_RATING + c * (r - mean) for t, r in self.ratings.items()}
        self.season = season
        self.ratings = {}

    def rating(self, team: str) -> float:
        """The team's current rating; its starting rating if this is its first appearance."""
        if team not in self.ratings:
            if self._starting is None:
                start = INITIAL_RATING
            else:
                start = self._starting.get(team, INITIAL_RATING + self.parameters.delta)
            self.ratings[team] = start
        return self.ratings[team]

    def forecast(self, pairs: Iterable[tuple[str, str]]) -> list[tuple[float, float, float]]:
        """Forecasts for the (home, away) pairs of one date. No rating changes."""
        eta, log_nu = home_and_draw_terms(*self.counts)
        return [
            davidson_probabilities(self.rating(home), self.rating(away), eta, log_nu)
            for home, away in pairs
        ]

    def update(
        self,
        pairs: list[tuple[str, str]],
        probabilities: list[tuple[float, float, float]],
        outcomes: list[int | None],
    ) -> None:
        """Apply one date's results (0 home, 1 draw, 2 away; None if there is no result)."""
        k = self.parameters.k
        for (home, away), (p_home, p_draw, _), outcome in zip(
            pairs, probabilities, outcomes, strict=True
        ):
            if outcome is None:
                continue
            change = k * ((1.0, 0.5, 0.0)[outcome] - (p_home + p_draw / 2))
            self.ratings[home] += change
            self.ratings[away] -= change
            self.counts[outcome] += 1


def _check_date(day: dt.date, seasons: set[str], pairs: list[tuple[str, str]]) -> None:
    if len(seasons) != 1:
        raise EloChronologyError(f"matches on {day} belong to several seasons: {sorted(seasons)}")
    if len({team for pair in pairs for team in pair}) != 2 * len(pairs):
        raise EloChronologyError(f"a team plays twice on {day}")


def replay(
    history: History, parameters: EloParameters, trace: list[tuple] | None = None
) -> EloState:
    """The state after every match in `history`, rebuilt from the beginning.

    If `trace` is given, (date, home, away, r_home, r_away, probabilities) is appended for every
    match, with the ratings before that date's updates.
    """
    matches, results = history.matches(), history.results()
    outcome_of = {
        match_id: 0 if home > away else 1 if home == away else 2
        for match_id, home, away in zip(
            results["match_id"], results["home_goals"], results["away_goals"], strict=True
        )
    }
    by_date: dict[dt.date, tuple[set[str], list[tuple[str, str]], list[int | None]]] = {}
    columns = ("match_id", "season", "match_date", "home_team_id", "away_team_id")
    for match_id, season, day, home, away in zip(*(matches[c] for c in columns), strict=True):
        seasons, pairs, outcomes = by_date.setdefault(day, (set(), [], []))
        seasons.add(season)
        pairs.append((home, away))
        outcomes.append(outcome_of.get(match_id))

    state = EloState(parameters)
    for day in sorted(by_date):
        seasons, pairs, outcomes = by_date[day]
        _check_date(day, seasons, pairs)
        state.enter_season(next(iter(seasons)))
        probabilities = state.forecast(pairs)
        if trace is not None:
            trace += [
                (day, home, away, state.ratings[home], state.ratings[away], p)
                for (home, away), p in zip(pairs, probabilities, strict=True)
            ]
        state.update(pairs, probabilities, outcomes)
    return state


def _forecast_targets(history: History, targets: Targets, parameters: EloParameters) -> np.ndarray:
    frame = targets.frame()
    pairs = list(zip(frame["home_team_id"], frame["away_team_id"], strict=True))
    _check_date(targets.as_of, set(frame["season"]), pairs)
    state = replay(history, parameters)
    state.enter_season(frame["season"].iloc[0])
    return np.array(state.forecast(pairs), dtype=np.float64)


# --- Models ----------------------------------------------------------------------------------


def _without_fixed(config: dict) -> dict:
    """Remove the fixed settings if they are all present, as in a recorded configuration."""
    if all(config.get(key) == value for key, value in _FIXED.items()):
        return {key: value for key, value in config.items() if key not in _FIXED}
    return config


class EloForecaster:
    """Elo with one configuration for every season."""

    model_id = "elo"
    model_version = "1"

    def __init__(self, parameters: EloParameters = DEFAULT):
        if not isinstance(parameters, EloParameters):
            raise ModelConfigError("parameters must be EloParameters")
        self.parameters = parameters

    @classmethod
    def from_config(cls, config: dict | None) -> EloForecaster:
        """The default configuration, or one of the 24 approved ones: {"k", "c", "delta"}."""
        if config in (None, {}):
            return cls()
        if not isinstance(config, dict):
            raise ModelConfigError(f"an Elo configuration must be an object, got {config!r}")
        return cls(EloParameters.from_dict(_without_fixed(config)))

    def config(self) -> dict:
        return {**self.parameters.to_dict(), **_FIXED}

    def predict(self, history: History, targets: Targets) -> np.ndarray:
        check_inputs(history, targets)
        return _forecast_targets(history, targets, self.parameters)


class SeasonAheadEloForecaster:
    """Elo with the configuration that was chosen for each target season (D-045).

    `selection` names the selection record the schedule came from, by id and content hash
    (D-050). It is provenance only: it is recorded in the configuration and never affects a
    forecast. Without it the model can be used in tests, but not run by `pla run`.
    """

    model_id = "elo-season-ahead"
    model_version = "1"

    def __init__(self, schedule: dict[str, EloParameters], selection: dict | None = None):
        if sorted(schedule) != list(VALIDATION_SEASONS):
            raise ModelConfigError("the schedule must have exactly the ten validation seasons")
        if schedule[VALIDATION_SEASONS[0]] != DEFAULT:
            raise ModelConfigError(
                f"{VALIDATION_SEASONS[0]} has no earlier evidence and must use the default "
                f"{DEFAULT.to_dict()}"
            )
        if selection is not None and not (
            isinstance(selection, dict)
            and set(selection) == {"selection_id", "content_sha256"}
            and all(isinstance(v, str) and v for v in selection.values())
            and re.fullmatch("[0-9a-f]{64}", selection["content_sha256"])
        ):
            raise ModelConfigError("selection must have a selection_id and a content_sha256")
        self._schedule = dict(schedule)
        self._selection = None if selection is None else dict(selection)

    @classmethod
    def from_config(cls, config: dict | None) -> SeasonAheadEloForecaster:
        """{"schedule": {season: {"k", "c", "delta"}}} for all ten validation seasons, and
        optionally {"selection": {"selection_id", "content_sha256"}}."""
        config = _without_fixed(config) if isinstance(config, dict) else config
        if not isinstance(config, dict) or set(config) - {"selection"} != {"schedule"}:
            raise ModelConfigError(
                "elo-season-ahead needs a configuration with only a schedule and its selection"
            )
        if not isinstance(config["schedule"], dict):
            raise ModelConfigError("the schedule must map each season to a configuration")
        schedule = {s: EloParameters.from_dict(p) for s, p in config["schedule"].items()}
        return cls(schedule, config.get("selection"))

    def config(self) -> dict:
        schedule = {s: p.to_dict() for s, p in self._schedule.items()}
        selection = {} if self._selection is None else {"selection": dict(self._selection)}
        return {"schedule": schedule, **selection, **_FIXED}

    def predict(self, history: History, targets: Targets) -> np.ndarray:
        check_inputs(history, targets)
        season = targets.frame()["season"].iloc[0]
        if season not in self._schedule:
            raise ModelConfigError(f"the schedule has no configuration for {season}")
        return _forecast_targets(history, targets, self._schedule[season])
