"""Errors raised by the evaluation package."""

from __future__ import annotations

from collections.abc import Iterable

_MAX_IDS_SHOWN = 5


class EvaluationInputError(ValueError):
    """An evaluation input failed validation.

    The message names the input, the rule it broke and, where rows are involved, how many rows
    failed and the first few failing row indices (0-based).
    """


class DataContractError(EvaluationInputError):
    """Development match or result data breaks the processed-table contract."""


class FinalTestLockError(EvaluationInputError):
    """Final-test data was requested, supplied or referenced (decision D-024)."""


class ScopeError(EvaluationInputError):
    """An evaluation scope cannot be built as requested."""


class ForecastSchemaError(EvaluationInputError):
    """A forecast table breaks the forecast format (decision D-026)."""


class AlignmentError(EvaluationInputError):
    """Forecasts do not cover the evaluation scope exactly (decision D-027)."""


class TemporalIntegrityError(EvaluationInputError):
    """A date breaks the point-in-time rule (decisions D-015, D-028)."""


class ComparisonError(EvaluationInputError):
    """Two evaluation results cannot be compared."""


class ProvenanceError(EvaluationInputError):
    """A provenance record, hash input or manifest is invalid or inconsistent."""


class HoldoutLockError(EvaluationInputError):
    """Selection-holdout seasons were requested for scoring before M3 opens them (D-032)."""


class WalkForwardError(EvaluationInputError):
    """A walk-forward run could not be completed (decision D-023)."""


def with_ids(message: str, ids: Iterable[object]) -> str:
    """Append how many identifiers failed and the first few of them, in sorted order."""
    shown = sorted(str(i) for i in ids)
    head = ", ".join(shown[:_MAX_IDS_SHOWN])
    more = ", ..." if len(shown) > _MAX_IDS_SHOWN else ""
    return f"{message}; {len(shown)} affected: [{head}{more}]"
