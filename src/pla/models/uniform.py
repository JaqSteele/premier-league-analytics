"""Uniform baseline (decision D-034): 1/3 for each of home win, draw and away win.

A reference point, not a competitive model. It ignores the history; its log loss is ln 3.
"""

from __future__ import annotations

import numpy as np

from pla.evaluation.history import History
from pla.evaluation.targets import Targets
from pla.models.base import ModelConfigError, check_inputs


class UniformForecaster:
    model_id = "uniform"
    model_version = "1"

    @classmethod
    def from_config(cls, config: dict | None) -> UniformForecaster:
        if config not in (None, {}):
            raise ModelConfigError(f"the uniform model takes no configuration, got {config!r}")
        return cls()

    def config(self) -> dict:
        return {}

    def predict(self, history: History, targets: Targets) -> np.ndarray:
        check_inputs(history, targets)
        return np.full((len(targets), 3), 1.0 / 3.0)
