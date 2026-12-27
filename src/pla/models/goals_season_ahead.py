"""Season-ahead goals models: the fixed goals models with one configuration per target season.

`poisson-season-ahead` and `dixon-coles-2s-season-ahead` follow the design of `elo-season-ahead`
(D-045, D-050, D-056). For each date the target season's approved configuration is used for the
whole eligible history, through the fixed model itself, so a forecast equals that fixed model's
forecast bit for bit. The mathematics is all in `pla.models.goals` and `goals_core`.

The schedule covers exactly the ten validation seasons and the first uses the default. It may
name the selection record it came from (id and content hash). That is provenance only: it is
recorded in the configuration and never affects a forecast. A model built directly, without it,
is for tests on invented data; `pla run` accepts only a schedule from a verified selection.
"""

from __future__ import annotations

import re

import numpy as np

from pla.evaluation.history import History
from pla.evaluation.periods import VALIDATION_SEASONS
from pla.evaluation.targets import Targets
from pla.models.base import ModelConfigError, check_inputs
from pla.models.goals import (
    DEFAULT,
    GoalsFit,
    GoalsParameters,
    PoissonForecaster,
    TwoStageDixonColesForecaster,
    _GoalsForecaster,
    fit_goals,
)


def _check_reference(selection: object) -> dict:
    if not (
        isinstance(selection, dict)
        and set(selection) == {"selection_id", "content_sha256"}
        and all(isinstance(v, str) and v for v in selection.values())
        and re.fullmatch("[0-9a-f]{64}", selection["content_sha256"])
    ):
        raise ModelConfigError("selection must have a selection_id and a content_sha256")
    return dict(selection)


class _SeasonAheadGoalsForecaster:
    model_id: str
    model_version = "1"
    fixed: type[_GoalsForecaster]

    def __init__(self, schedule: dict[str, GoalsParameters], selection: dict | None = None):
        if sorted(schedule) != list(VALIDATION_SEASONS):
            raise ModelConfigError("the schedule must have exactly the ten validation seasons")
        if not all(isinstance(p, GoalsParameters) for p in schedule.values()):
            raise ModelConfigError("every schedule entry must be GoalsParameters")
        if schedule[VALIDATION_SEASONS[0]] != DEFAULT:
            raise ModelConfigError(
                f"{VALIDATION_SEASONS[0]} has no earlier evidence and must use the default "
                f"{DEFAULT.to_dict()}"
            )
        self._schedule = dict(schedule)
        self._selection = None if selection is None else _check_reference(selection)

    @classmethod
    def from_config(cls, config: dict | None):
        """{"schedule": {season: {"half_life_days", "sigma", "delta"}}} for all ten validation
        seasons, and optionally {"selection": {"selection_id", "content_sha256"}}. A complete
        recorded configuration is accepted too, if every fixed setting is unchanged."""
        fixed = cls.fixed._fixed()
        if isinstance(config, dict) and all(
            key in config and config[key] == value for key, value in fixed.items()
        ):
            config = {key: value for key, value in config.items() if key not in fixed}
        if not isinstance(config, dict) or set(config) - {"selection"} != {"schedule"}:
            raise ModelConfigError(
                f"{cls.model_id} needs a configuration with only a schedule and its selection"
            )
        if not isinstance(config["schedule"], dict):
            raise ModelConfigError("the schedule must map each season to a configuration")
        schedule = {s: GoalsParameters.from_dict(p) for s, p in config["schedule"].items()}
        if "selection" in config:
            _check_reference(config["selection"])
        return cls(schedule, config.get("selection"))

    def config(self) -> dict:
        schedule = {s: p.to_dict() for s, p in self._schedule.items()}
        selection = {} if self._selection is None else {"selection": dict(self._selection)}
        return {"schedule": schedule, **selection, **self.fixed._fixed()}

    def for_season(self, season: str) -> _GoalsForecaster:
        """The fixed model used for targets in `season`."""
        if season not in self._schedule:
            raise ModelConfigError(f"the schedule has no configuration for {season}")
        return self.fixed(self._schedule[season])

    def predict(self, history: History, targets: Targets) -> np.ndarray:
        check_inputs(history, targets)
        return self.for_season(targets.frame()["season"].iloc[0]).predict(history, targets)


class PoissonSeasonAheadForecaster(_SeasonAheadGoalsForecaster):
    model_id = "poisson-season-ahead"
    fixed = PoissonForecaster


class DixonColesSeasonAheadForecaster(_SeasonAheadGoalsForecaster):
    """Season-ahead two-stage (plug-in) Dixon-Coles. Not the jointly fitted model."""

    model_id = "dixon-coles-2s-season-ahead"
    fixed = TwoStageDixonColesForecaster


GoalsModel = _GoalsForecaster | _SeasonAheadGoalsForecaster


def fit_for(model: GoalsModel, history: History, targets: Targets) -> GoalsFit:
    """The fit behind `model.predict(history, targets)`: same function, same arguments.

    Used by the diagnostics replay and by the over/under 2.5 forecasts, so that neither has a
    second implementation.
    """
    check_inputs(history, targets)
    if isinstance(model, _SeasonAheadGoalsForecaster):
        model = model.for_season(targets.frame()["season"].iloc[0])
    if not isinstance(model, _GoalsForecaster):
        raise TypeError("model must be one of the goals models")
    return fit_goals(history, targets, model.parameters, estimate_rho=model.estimates_rho)


__all__ = [
    "DixonColesSeasonAheadForecaster",
    "GoalsModel",
    "PoissonSeasonAheadForecaster",
    "fit_for",
]
