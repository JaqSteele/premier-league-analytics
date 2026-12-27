"""Forecasters for over/under 2.5 goals (decisions D-058, D-064). A separate product from 1X2.

`predict(history, targets)` returns (n, 2) probabilities: at most 2 goals (under), at least 3
(over). Both are calculated, never one as the complement of a stored other. The contract is that
of the 1X2 models (D-033): stateless, deterministic, only the history and the five target fields.

**Baseline** `ou25-base-rate` (version 1). With n_u and n_o the numbers of under and over results
among all earlier results (every earlier season, no weights) and N = n_u + n_o,

    P(under) = (n_u + 1) / (N + 2),   P(over) = (n_o + 1) / (N + 2).

One pseudo-count per outcome is the rule of the 1X2 baseline (D-034). It was fixed before any
over/under forecast on real data and is not a tuning parameter.

**Goals models** `ou25-<1X2 model>` turn the fitted goal rates of a 1X2 goals model into
`under_over_25`. The fit is the 1X2 model's own; the configuration can only come from 1X2, and
nothing here chooses one. At equal rates rho does not matter, so with one configuration the
Poisson and Dixon-Coles versions agree exactly.
"""

from __future__ import annotations

import numpy as np

from pla.evaluation.history import History
from pla.evaluation.over_under import PRODUCT, over_index
from pla.evaluation.targets import Targets
from pla.models import create_model
from pla.models.base import ModelConfigError, check_inputs
from pla.models.goals_core import under_over_25
from pla.models.goals_season_ahead import GoalsModel, fit_for

PREFIX = "ou25-"
SOURCES = (
    "poisson",
    "dixon-coles-2s",
    "poisson-season-ahead",
    "dixon-coles-2s-season-ahead",
)
_BASE_CONFIG = {"pseudo_count_per_outcome": 1, "window": "all_history"}


class OverUnderBaseRate:
    product = PRODUCT
    model_id = f"{PREFIX}base-rate"
    model_version = "1"

    @classmethod
    def from_config(cls, config: dict | None) -> OverUnderBaseRate:
        if config not in (None, {}, _BASE_CONFIG):
            raise ModelConfigError(
                f"the over/under baseline has a fixed configuration {_BASE_CONFIG!r}, "
                f"got {config!r}"
            )
        return cls()

    def config(self) -> dict:
        return dict(_BASE_CONFIG)

    def predict(self, history: History, targets: Targets) -> np.ndarray:
        check_inputs(history, targets)
        results = history.results()
        over = total = 0
        if len(results):
            index = over_index(results["home_goals"].to_numpy(), results["away_goals"].to_numpy())
            over, total = int(index.sum()), len(index)
        row = [(total - over + 1) / (total + 2), (over + 1) / (total + 2)]
        return np.tile(row, (len(targets), 1))


class OverUnderFromGoals:
    """Over/under 2.5 from a 1X2 goals model with its own configuration."""

    product = PRODUCT
    model_version = "1"

    def __init__(self, source: GoalsModel):
        if getattr(source, "model_id", None) not in SOURCES:
            raise ModelConfigError(f"the source must be one of {SOURCES}")
        self.source = source
        self.model_id = PREFIX + source.model_id

    def config(self) -> dict:
        return {
            "probability_rule": "under_over_25/1",
            "source": {
                "model_id": self.source.model_id,
                "model_version": self.source.model_version,
                "config": self.source.config(),
            },
        }

    def predict(self, history: History, targets: Targets) -> np.ndarray:
        fit = fit_for(self.source, history, targets)
        return np.array(
            [
                under_over_25(lam, mu)
                for lam, mu in zip(fit.home_rates, fit.away_rates, strict=True)
            ],
            dtype=np.float64,
        )


OVER_UNDER_MODELS: tuple[str, ...] = (
    OverUnderBaseRate.model_id,
    *(PREFIX + source for source in SOURCES),
)


def create_over_under_model(
    model_id: str, source_config: dict | None = None
) -> OverUnderBaseRate | OverUnderFromGoals:
    """An over/under model. `source_config` is the 1X2 goals model's configuration."""
    if model_id not in OVER_UNDER_MODELS:
        raise ModelConfigError(
            f"unknown over/under model {model_id!r}; available: {sorted(OVER_UNDER_MODELS)}"
        )
    if model_id == OverUnderBaseRate.model_id:
        return OverUnderBaseRate.from_config(source_config)
    return OverUnderFromGoals(create_model(model_id.removeprefix(PREFIX), source_config))


def over_under_model_from_record(model_id: str, config: dict):
    """The model behind a recorded configuration, which must be reproduced exactly."""
    if model_id == OverUnderBaseRate.model_id:
        model = OverUnderBaseRate.from_config(config)
    else:
        source = config.get("source") if isinstance(config, dict) else None
        if not isinstance(source, dict) or "config" not in source:
            raise ModelConfigError(f"{model_id}: the configuration names no source model")
        model = create_over_under_model(model_id, source["config"])
    if model.config() != config:
        raise ModelConfigError(f"{model_id}: not the configuration of this version")
    return model
