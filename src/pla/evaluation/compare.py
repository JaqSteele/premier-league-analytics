"""Paired comparison of two evaluation results (decisions D-001, D-029).

For each metric and match, d_i = score_A,i - score_B,i, joined explicitly by match_id. The mean
difference uses M2.1's `mean_score`; per-season means are reported too. Log loss is the only
selection metric. If either run has any infinite per-match log loss, the log-loss comparison is
`not_comparable`: the counts and match_ids are reported and no difference is calculated, so no
infinity is ever subtracted. RPS, Brier score and accuracy are always finite and are reported as
diagnostics only. Nothing here ranks the runs or names a winner.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import InitVar, dataclass, field

import pandas as pd

from pla.evaluation.errors import ComparisonError, with_ids
from pla.evaluation.evaluate import EvaluationResult
from pla.evaluation.metrics import mean_score

METRIC_ROLES: tuple[tuple[str, str, str], ...] = (
    ("log_loss", "selection", "lower"),
    ("rps", "diagnostic", "lower"),
    ("brier", "diagnostic", "lower"),
    ("accuracy", "diagnostic", "higher"),
)

_TOKEN = object()


@dataclass(frozen=True)
class MetricComparison:
    """The paired difference (A - B) for one metric."""

    metric: str
    role: str
    better_when: str
    status: str
    n: int
    mean_difference: float | None
    by_season: tuple[tuple[str, float], ...]
    infinite_counts: tuple[tuple[str, int], ...] = ()
    infinite_match_ids: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def to_dict(self) -> dict:
        return {
            "metric": self.metric,
            "role": self.role,
            "better_when": self.better_when,
            "status": self.status,
            "n": self.n,
            "mean_difference": self.mean_difference,
            "by_season": dict(self.by_season),
            "infinite_counts": dict(self.infinite_counts),
            "infinite_match_ids": {run: list(ids) for run, ids in self.infinite_match_ids},
        }


@dataclass(frozen=True, eq=False)
class Comparison:
    """Paired comparison of run A against run B on the same scope. Create with `compare`."""

    run_a: str
    run_b: str
    scope_sha256: str
    metrics: tuple[MetricComparison, ...]
    _per_match: pd.DataFrame = field(repr=False)
    _token: InitVar[object] = None

    def __post_init__(self, _token: object) -> None:
        if _token is not _TOKEN:
            raise TypeError("create a Comparison with compare")
        if self.run_a == self.run_b:
            raise ComparisonError("a comparison needs two different runs")
        if [m.metric for m in self.metrics] != [name for name, _, _ in METRIC_ROLES]:
            raise ComparisonError("a comparison must contain every metric, in order")

    def metric(self, name: str) -> MetricComparison:
        for comparison in self.metrics:
            if comparison.metric == name:
                return comparison
        raise KeyError(name)

    def per_match(self) -> pd.DataFrame:
        """A copy of the per-match differences (no d_log_loss column when not comparable)."""
        return self._per_match.copy()


def _check_unique(frame: pd.DataFrame, run_id: str) -> None:
    duplicates = {m for m, n in Counter(frame["match_id"]).items() if n > 1}
    if duplicates:
        raise ComparisonError(with_ids(f"duplicate match_ids in run {run_id}", duplicates))


def compare(a: EvaluationResult, b: EvaluationResult) -> Comparison:
    """Paired differences A - B for every metric, overall and per season."""
    if not isinstance(a, EvaluationResult) or not isinstance(b, EvaluationResult):
        raise TypeError("compare needs two EvaluationResult objects (use evaluate)")
    if a.run_id == b.run_id:
        raise ComparisonError(f"both results are from run {a.run_id!r}")
    if a.metrics_version != b.metrics_version:
        raise ComparisonError(
            f"metrics versions differ: {a.metrics_version!r} and {b.metrics_version!r}"
        )
    if a.data_snapshot_sha256 != b.data_snapshot_sha256:
        raise ComparisonError("the runs were evaluated on different data (snapshot hashes differ)")
    if set(a.scope.match_ids) != set(b.scope.match_ids):
        differ = set(a.scope.match_ids) ^ set(b.scope.match_ids)
        raise ComparisonError(with_ids("the runs cover different matches", differ))

    left, right = a.per_match(), b.per_match()
    _check_unique(left, a.run_id)
    _check_unique(right, b.run_id)
    scope_ids = set(a.scope.match_ids)
    for frame, run_id in ((left, a.run_id), (right, b.run_id)):
        if set(frame["match_id"]) != scope_ids:
            differ = set(frame["match_id"]) ^ scope_ids
            raise ComparisonError(
                with_ids(f"run {run_id} does not cover its scope exactly", differ)
            )
    joined = left.merge(right, on="match_id", how="inner", suffixes=("_a", "_b"), validate="1:1")
    if len(joined) != len(scope_ids):
        raise ComparisonError("paired rows do not match the scope one-to-one")
    mismatch = joined.loc[
        (joined["season_a"] != joined["season_b"])
        | (joined["match_date_a"] != joined["match_date_b"])
        | (joined["outcome_a"] != joined["outcome_b"]),
        "match_id",
    ]
    if not mismatch.empty:
        raise ComparisonError(with_ids("paired rows disagree on season, date or outcome", mismatch))
    joined = joined.sort_values(["match_date_a", "match_id"]).reset_index(drop=True)

    per_match = pd.DataFrame(
        {
            "match_id": joined["match_id"],
            "season": joined["season_a"],
            "match_date": joined["match_date_a"],
        }
    )
    seasons = sorted(set(per_match["season"]))
    results: list[MetricComparison] = []
    for metric, role, better_when in METRIC_ROLES:
        infinite_counts: tuple[tuple[str, int], ...] = ()
        infinite_ids: tuple[tuple[str, tuple[str, ...]], ...] = ()
        if metric == "log_loss":
            inf_a = tuple(sorted(joined.loc[joined["log_loss_a"] == math.inf, "match_id"]))
            inf_b = tuple(sorted(joined.loc[joined["log_loss_b"] == math.inf, "match_id"]))
            infinite_counts = ((a.run_id, len(inf_a)), (b.run_id, len(inf_b)))
            infinite_ids = ((a.run_id, inf_a), (b.run_id, inf_b))
            if inf_a or inf_b:
                results.append(
                    MetricComparison(
                        metric,
                        role,
                        better_when,
                        "not_comparable",
                        len(joined),
                        None,
                        (),
                        infinite_counts,
                        infinite_ids,
                    )
                )
                continue
        difference = (joined[f"{metric}_a"] - joined[f"{metric}_b"]).to_numpy()
        per_match[f"d_{metric}"] = difference
        by_season = tuple(
            (season, mean_score(difference[(per_match["season"] == season).to_numpy()]))
            for season in seasons
        )
        results.append(
            MetricComparison(
                metric,
                role,
                better_when,
                "comparable",
                len(joined),
                mean_score(difference),
                by_season,
                infinite_counts,
                infinite_ids,
            )
        )
    return Comparison(
        run_a=a.run_id,
        run_b=b.run_id,
        scope_sha256=a.scope.scope_sha256,
        metrics=tuple(results),
        _per_match=per_match,
        _token=_TOKEN,
    )
