"""Forecasting models for the walk-forward driver (M2.3: baselines only, decision D-034)."""

from __future__ import annotations

from collections.abc import Callable

from pla.models.base import Forecaster, ModelConfigError
from pla.models.base_rate import BaseRateForecaster
from pla.models.uniform import UniformForecaster

MODELS: dict[str, Callable[[dict | None], Forecaster]] = {
    UniformForecaster.model_id: UniformForecaster.from_config,
    BaseRateForecaster.model_id: BaseRateForecaster.from_config,
}


def create_model(model_id: str, config: dict | None = None) -> Forecaster:
    """Instantiate a registered model with its configuration."""
    if model_id not in MODELS:
        raise ModelConfigError(f"unknown model {model_id!r}; available: {sorted(MODELS)}")
    return MODELS[model_id](config)


__all__ = [
    "MODELS",
    "BaseRateForecaster",
    "Forecaster",
    "ModelConfigError",
    "UniformForecaster",
    "create_model",
]
