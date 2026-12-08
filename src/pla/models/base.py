"""The forecasting-model interface (decision D-033).

A model is called once per forecast date by the walk-forward driver with two arguments only:

- `history`: a `History` from `history_before(data, D)`, i.e. development matches dated strictly
  before D and their results;
- `targets`: a `Targets` with the five pre-match fields of the matches dated D.

It returns an array of shape (len(targets), 3): probabilities for home win, draw and away win,
one row per target in `targets.frame()` order. The driver, not the model, decides the order,
the history and the information cutoff.

Contract for M2.3 models: `predict` depends only on the model's configuration, `history` and
`targets`. It must not read files or global state, keep state between calls, or use randomness;
models are stateless and deterministic. The shared leakage checks (tests/leakage_checks.py) test
parts of this contract; they detect some kinds of leakage but cannot prove its absence.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from pla.evaluation.history import History
from pla.evaluation.targets import Targets


class ModelConfigError(ValueError):
    """A model was requested with an unknown name or an invalid configuration."""


@runtime_checkable
class Forecaster(Protocol):
    model_id: str
    model_version: str

    def config(self) -> dict:
        """The complete configuration (all hyperparameters), as canonical-JSON-safe values."""
        ...

    def predict(self, history: History, targets: Targets) -> np.ndarray:
        """Probabilities (n, 3) in H, D, A order, one row per target in targets.frame() order."""
        ...


def check_inputs(history: object, targets: object) -> None:
    """Shared argument check for model implementations."""
    if not isinstance(history, History):
        raise TypeError("history must be a History (from history_before)")
    if not isinstance(targets, Targets):
        raise TypeError("targets must be Targets (from make_targets)")
    if history.as_of != targets.as_of:
        raise ValueError("history and targets must share the same as_of date")
