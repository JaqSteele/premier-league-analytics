"""Historical base-rate baseline (decision D-034).

For a forecast date D, with n_k the number of outcome k (home win, draw, away win) among all
results in the history (development matches dated strictly before D, pooled across seasons)
and N their total:

    p_k = (n_k + alpha / 3) / (N + alpha),   alpha = 3 (fixed)

The pseudo-count alpha = 3 is spread evenly over the three outcomes (one pseudo-count each). It
keeps every probability strictly positive, so log loss cannot be infinite, and pulls estimates
towards uniform when the history is small; with an empty history the forecast is exactly
uniform. Alpha is fixed by D-034 and is not a tuning parameter. Every match on a date receives
the same probabilities: the base rate does not depend on the teams.
"""

from __future__ import annotations

import numpy as np

from pla.evaluation.history import History
from pla.evaluation.outcomes import outcome_index
from pla.evaluation.targets import Targets
from pla.models.base import ModelConfigError, check_inputs

ALPHA = 3
_CONFIG = {"alpha": ALPHA, "prior": "uniform", "window": "all_history"}


class BaseRateForecaster:
    model_id = "base-rate"
    model_version = "1"

    @classmethod
    def from_config(cls, config: dict | None) -> BaseRateForecaster:
        """Accepts no configuration, or exactly the fixed one: alpha is not tunable (D-034)."""
        if config not in (None, {}, _CONFIG):
            raise ModelConfigError(
                f"the base-rate model has a fixed configuration {_CONFIG!r}, got {config!r}"
            )
        return cls()

    def config(self) -> dict:
        return dict(_CONFIG)

    def predict(self, history: History, targets: Targets) -> np.ndarray:
        check_inputs(history, targets)
        results = history.results()
        counts = np.zeros(3)
        if len(results):
            outcomes = outcome_index(
                results["home_goals"].to_numpy(), results["away_goals"].to_numpy()
            )
            counts = np.bincount(outcomes, minlength=3).astype(np.float64)
        probs = (counts + ALPHA / 3) / (counts.sum() + ALPHA)
        return np.tile(probs, (len(targets), 1))
