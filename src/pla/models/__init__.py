"""Forecasting models for the walk-forward driver: the baselines (D-034), Elo (D-039) and the
goals models (D-051, D-053, D-056)."""

from __future__ import annotations

from collections.abc import Callable

from pla.models.base import Forecaster, ModelConfigError
from pla.models.base_rate import BaseRateForecaster
from pla.models.elo import EloForecaster, SeasonAheadEloForecaster
from pla.models.goals import PoissonForecaster, TwoStageDixonColesForecaster
from pla.models.goals_season_ahead import (
    DixonColesSeasonAheadForecaster,
    PoissonSeasonAheadForecaster,
)
from pla.models.uniform import UniformForecaster

MODELS: dict[str, Callable[[dict | None], Forecaster]] = {
    UniformForecaster.model_id: UniformForecaster.from_config,
    BaseRateForecaster.model_id: BaseRateForecaster.from_config,
    EloForecaster.model_id: EloForecaster.from_config,
    SeasonAheadEloForecaster.model_id: SeasonAheadEloForecaster.from_config,
    PoissonForecaster.model_id: PoissonForecaster.from_config,
    TwoStageDixonColesForecaster.model_id: TwoStageDixonColesForecaster.from_config,
    PoissonSeasonAheadForecaster.model_id: PoissonSeasonAheadForecaster.from_config,
    DixonColesSeasonAheadForecaster.model_id: DixonColesSeasonAheadForecaster.from_config,
}


def create_model(model_id: str, config: dict | None = None) -> Forecaster:
    """Instantiate a registered model with its configuration."""
    if model_id not in MODELS:
        raise ModelConfigError(f"unknown model {model_id!r}; available: {sorted(MODELS)}")
    return MODELS[model_id](config)


__all__ = [
    "MODELS",
    "BaseRateForecaster",
    "DixonColesSeasonAheadForecaster",
    "EloForecaster",
    "Forecaster",
    "ModelConfigError",
    "PoissonForecaster",
    "PoissonSeasonAheadForecaster",
    "SeasonAheadEloForecaster",
    "TwoStageDixonColesForecaster",
    "UniformForecaster",
    "create_model",
]
