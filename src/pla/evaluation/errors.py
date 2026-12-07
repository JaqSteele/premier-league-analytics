"""Errors raised by the evaluation package."""


class EvaluationInputError(ValueError):
    """An evaluation input failed validation.

    The message names the input, the rule it broke and, where rows are involved, how many rows
    failed and the first few failing row indices (0-based).
    """
