"""Replay of the fit behind stored goals-model forecasts (decision D-063).

    experiments/diagnostics/<run_id>/artifacts/<YYYY-MM-DD>.json    git-ignored, like forecasts

A run stores probabilities, not fits. A replay refits one forecast date of a stored run from the
same data with the same function (`fit_for`, which the models' own `predict` agrees with), and
describes that fit. It is accepted only if the replayed probabilities equal the stored ones
exactly, as 64-bit floating-point numbers. An approximate match is refused and its size
reported, never saved as a reproduction: another processor or library version can differ in the
last digits, and then the record would describe a slightly different fit.

A record names the run by the hashes of its record and forecasts, the model, configuration, data
and scope, and holds the date's target fixtures with their stored probabilities. Runs and their
forecasts are only read. A failed replay raises `ReplayError`, whose `failure` says at which
stage it stopped and why.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

from pla.evaluation.data import DevelopmentData
from pla.evaluation.forecasts import (
    PROBABILITY_COLUMNS,
    ForecastTable,
    forecast_content_sha256,
    validate_forecast_table,
)
from pla.evaluation.history import History, history_before
from pla.evaluation.targets import Targets, make_targets
from pla.experiments.comparisons import GOALS_MODELS
from pla.experiments.records import (
    CREATION_KEYS,
    check_creation,
    content_sha256,
    creation_facts,
    is_float,
    is_hex,
    keys,
    read_canonical,
    require,
    sha256,
    write_new,
)
from pla.experiments.store import (
    DEFAULT_EXPERIMENTS_DIR,
    DIAGNOSTICS_DIR,
    FORECASTS_PATH,
    RECORD_FILE,
    RunStoreError,
    VerifyReport,
    check_run_id,
    load_run_result,
    read_record,
)
from pla.models import create_model, goals
from pla.models.goals import GoalsFit, forecast_probabilities
from pla.models.goals_core import (
    DECREMENT_TOLERANCE,
    GRADIENT_TOLERANCE,
    MARGINAL_OMITTED,
    MAX_ITERATIONS,
    STEP_TOLERANCE,
    ConvergenceError,
    GoalsInputError,
    ProbabilityError,
    goal_cutoff,
    tail_bound,
)
from pla.models.goals_season_ahead import fit_for

DIAGNOSTICS_FORMAT = "pla.goals.diagnostics/1"
REQUIREMENT = "replayed and stored probabilities are equal as 64-bit floating-point numbers"
_KEYS = {
    "record_format",
    "run",
    "forecast_date",
    "parameters",
    "reproduction",
    "targets",
    "history",
    "teams",
    "strengths",
    "solver",
    "rho",
    *CREATION_KEYS,
}
_RUN_KEYS = {
    "run_id",
    "model_id",
    "model_version",
    "model_config",
    "config_sha256",
    "git_commit",
    "git_dirty",
    "record_sha256",
    "forecasts_sha256",
    "forecast_content_sha256",
    "data_snapshot_sha256",
    "result_access",
    "scope",
}
_TARGET_KEYS = {
    "match_id",
    "season",
    "home_team_id",
    "away_team_id",
    *PROBABILITY_COLUMNS,
    "home_rate",
    "away_rate",
    "omitted_probability_bound",
}


class ReplayError(RunStoreError):
    """A replay stopped or did not reproduce the stored forecasts. Nothing was saved."""

    def __init__(self, run_id: str, as_of: dt.date, stage: str, error: str, reason: str):
        self.failure = {
            "run_id": run_id,
            "forecast_date": as_of.isoformat(),
            "stage": stage,  # fit, probabilities or reproduction
            "error": error,
            "reason": reason,
        }
        super().__init__(f"{run_id} {as_of}: replay failed at stage {stage!r}: {error}: {reason}")


# --- Describing a fit ------------------------------------------------------------------------


def _describe_history(history: History, fit: GoalsFit) -> dict:
    matches = history.matches()
    played = matches[matches["match_id"].isin(set(history.results()["match_id"]))]
    # The model's own weight function, for the dates the fit used.
    weights = goals._weights(played["match_date"], fit.as_of, fit.parameters.half_life_days)
    seasons = played["season"].to_numpy()
    return {
        "matches": len(matches),
        "matches_with_result": len(played),
        "first_date": min(matches["match_date"]).isoformat(),
        "last_date": max(matches["match_date"]).isoformat(),
        "total_weight": fit.total_weight,
        "smallest_weight": float(weights.min()),
        "largest_weight": float(weights.max()),
        "effective_matches": float(weights.sum() ** 2 / (weights**2).sum()),
        "weight_by_season": {
            season: float(weights[seasons == season].sum()) for season in sorted(set(seasons))
        },
    }


def _describe_teams(history: History, targets: Targets, fit: GoalsFit) -> dict:
    """New teams, split into those never seen before and those returning after an absence."""
    season = targets.frame()["season"].iloc[0]
    earlier = history.matches()
    earlier = earlier[earlier["season"] < season]
    seen = set(earlier["home_team_id"]) | set(earlier["away_team_id"])
    new = set(fit.new_teams)
    return {
        "count": len(fit.teams),
        "first_appearance": sorted(new - seen),
        "returning": sorted(new & seen),
        "prior_mean_of_new_teams": -fit.parameters.delta + 0.0,
    }


def _describe_strengths(fit: GoalsFit) -> dict:
    def summary(values: tuple[float, ...]) -> dict:
        array = np.array(values)
        return {
            "smallest": float(array.min()),
            "largest": float(array.max()),
            "mean": float(array.mean()),
            "standard_deviation": float(array.std()),
        }

    return {
        "intercept": fit.intercept,
        "home_advantage": fit.home_advantage,
        "attack": dict(zip(fit.teams, fit.attack, strict=True)),
        "defence": dict(zip(fit.teams, fit.defence, strict=True)),
        "attack_summary": summary(fit.attack),
        "defence_summary": summary(fit.defence),
    }


def _describe_solver(fit: GoalsFit) -> dict:
    """The acceptance rule of D-054 with the values reached. `fit_poisson` returns only fits
    that meet it, so a stored replay always has status `converged`."""
    s = fit.solver
    limits = {
        "last_step": STEP_TOLERANCE,
        "relative_gradient": GRADIENT_TOLERANCE,
        "half_squared_decrement": DECREMENT_TOLERANCE * (1 + abs(s.objective)),
    }
    return {
        "status": "converged",
        "iterations": s.iterations,
        "largest_iterations": MAX_ITERATIONS,
        "halvings": s.halvings,
        "objective": s.objective,
        "checks": {
            name: {"value": getattr(s, name), "limit": limit} for name, limit in limits.items()
        },
    }


def _describe_rho(fit: GoalsFit) -> dict | None:
    if fit.rho is None:
        return None
    r = fit.rho
    return {
        "rho": r.rho,
        "status": r.status,
        "lower": r.lower,
        "upper": r.upper,
        "zero_likelihood_at_lower": r.zero_likelihood_at_lower,
        "zero_likelihood_at_upper": r.zero_likelihood_at_upper,
        "informative_matches": r.informative,
        "slope": r.slope,
        "iterations": r.iterations,
    }


def _omitted(rate: float) -> float:
    return tail_bound(rate, goal_cutoff(rate))


# --- Replaying -------------------------------------------------------------------------------


def _forecasts(experiments_dir: Path, run_id: str) -> ForecastTable:
    return validate_forecast_table(pd.read_parquet(experiments_dir / run_id / FORECASTS_PATH))


def _run_identity(experiments_dir: Path, run_id: str) -> dict:
    """Everything about the run that follows from its committed record."""
    stored = read_record(experiments_dir, run_id)
    evaluation, manifest = stored["evaluation"], stored["evaluation"]["manifest"]
    return {
        "run_id": run_id,
        **{k: manifest[k] for k in ("model_id", "model_version", "config_sha256")},
        **{k: manifest[k] for k in ("git_commit", "git_dirty")},
        "model_config": manifest["config"]["model"],
        "record_sha256": sha256((experiments_dir / run_id / RECORD_FILE).read_bytes()),
        "forecasts_sha256": stored["artifacts"]["forecasts"]["sha256"],
        "data_snapshot_sha256": evaluation["data_snapshot_sha256"],
        "result_access": manifest["config"]["data"],
        "scope": evaluation["scope"],
    }


def _stored_rows(table: ForecastTable, match_ids: tuple[str, ...]) -> pd.DataFrame:
    return table.frame().set_index("match_id").loc[list(match_ids)]


def replay_forecast(
    experiments_dir: Path, run_id: str, as_of: dt.date, data: DevelopmentData
) -> tuple[GoalsFit, History, Targets, ForecastTable]:
    """Refit one date of a stored run and require its stored forecasts back, bit for bit.

    The run is re-scored first (`load_run_result`), so its record, forecast file, data snapshot
    and scope have all been checked against each other.
    """
    result = load_run_result(experiments_dir, run_id, data)
    manifest = result.manifest
    if manifest.model_id not in GOALS_MODELS:
        raise RunStoreError(f"{run_id}: diagnostics exist for goals models only")
    config = manifest.config["model"]
    model = create_model(manifest.model_id, config)
    require(
        model.model_version == manifest.model_version and model.config() == config,
        f"{run_id}: made with another version or configuration of {manifest.model_id}",
    )
    fixtures = data.matches().set_index("match_id").loc[list(result.scope.match_ids)]
    match_ids = list(fixtures.index[fixtures["match_date"] == as_of])
    require(bool(match_ids), f"{run_id}: no forecasts for {as_of}")
    history, targets = history_before(data, as_of), make_targets(data, match_ids, as_of)
    try:
        stage = "fit"
        fit = fit_for(model, history, targets)
        stage = "probabilities"
        replayed = forecast_probabilities(fit)
    except (GoalsInputError, ConvergenceError, ProbabilityError) as exc:
        raise ReplayError(run_id, as_of, stage, type(exc).__name__, str(exc)) from exc
    table = _forecasts(experiments_dir, run_id)
    stored = _stored_rows(table, fit.match_ids)
    expected = stored[list(PROBABILITY_COLUMNS)].to_numpy()
    if not np.array_equal(replayed, expected):
        largest = float(np.abs(replayed - expected).max())
        rows = int((replayed != expected).any(axis=1).sum())
        raise ReplayError(
            run_id,
            as_of,
            "reproduction",
            "NotReproduced",
            f"{rows} of {len(expected)} forecasts differ, by up to {largest:.3g}; "
            "only exact equality is accepted",
        )
    return fit, history, targets, table


def build_diagnostics(
    experiments_dir: Path,
    run_id: str,
    as_of: dt.date,
    data: DevelopmentData,
    *,
    git_commit: str | None = None,
    git_dirty: bool | None = None,
    created_at_utc: str | None = None,
) -> dict:
    """The validated diagnostic record of one date of a stored run. Nothing is written."""
    fit, history, targets, table = replay_forecast(experiments_dir, run_id, as_of, data)
    fixtures = targets.frame().set_index("match_id")
    stored = _stored_rows(table, fit.match_ids)
    rows = [
        {
            "match_id": m,
            **{k: str(fixtures.loc[m, k]) for k in ("season", "home_team_id", "away_team_id")},
            **{k: float(stored.loc[m, k]) for k in PROBABILITY_COLUMNS},
            "home_rate": lam,
            "away_rate": mu,
            "omitted_probability_bound": _omitted(lam) + _omitted(mu),
        }
        for m, lam, mu in zip(fit.match_ids, fit.home_rates, fit.away_rates, strict=True)
    ]
    identity = _run_identity(experiments_dir, run_id)
    identity["forecast_content_sha256"] = forecast_content_sha256(table)
    record = {
        "record_format": DIAGNOSTICS_FORMAT,
        "run": identity,
        "forecast_date": as_of.isoformat(),
        "parameters": fit.parameters.to_dict(),
        "reproduction": {"requirement": REQUIREMENT, "equal": True, "forecasts": len(rows)},
        "targets": rows,
        "history": _describe_history(history, fit),
        "teams": _describe_teams(history, targets, fit),
        "strengths": _describe_strengths(fit),
        "solver": _describe_solver(fit),
        "rho": _describe_rho(fit),
        **creation_facts(git_commit, git_dirty, created_at_utc),
    }
    record["content_sha256"] = content_sha256(record)
    validate_diagnostics(record, run_id, as_of)
    return record


# --- Records ---------------------------------------------------------------------------------


def validate_diagnostics(record: object, run_id: str, as_of: dt.date) -> None:
    """Check the structure and what the record itself determines. The fit needs the data:
    see `recheck_diagnostics`."""
    check_run_id(run_id)
    keys(record, _KEYS, "diagnostic record")
    require(record["record_format"] == DIAGNOSTICS_FORMAT, "unknown record_format")
    run = keys(record["run"], _RUN_KEYS, "run")
    require(run["run_id"] == run_id, "run_id does not match")
    require(record["forecast_date"] == as_of.isoformat(), "forecast_date does not match")
    require(run["model_id"] in GOALS_MODELS, "not a goals model")
    for key in (
        "config_sha256",
        "record_sha256",
        "forecasts_sha256",
        "forecast_content_sha256",
        "data_snapshot_sha256",
    ):
        require(is_hex(run[key], 64), f"invalid {key}")
    check_creation(record, "diagnostics")
    targets = record["targets"]
    require(isinstance(targets, list) and bool(targets), "needs at least one target")
    require(
        record["reproduction"]
        == {"requirement": REQUIREMENT, "equal": True, "forecasts": len(targets)},
        "a diagnostic record needs an exact reproduction of every target",
    )
    attack, defence = record["strengths"]["attack"], record["strengths"]["defence"]
    require(set(attack) == set(defence), "attack and defence cover different teams")
    require(record["teams"]["count"] == len(attack), "the team count does not match")
    for row in targets:
        keys(row, _TARGET_KEYS, "target")
        numbers = [row[k] for k in _TARGET_KEYS if type(row[k]) is not str]
        require(all(is_float(v) and v > 0 for v in numbers), f"{row['match_id']}: invalid number")
        require(
            row["omitted_probability_bound"] <= 2 * MARGINAL_OMITTED,
            f"{row['match_id']}: too much probability omitted",
        )
        require(
            {row["home_team_id"], row["away_team_id"]} <= set(attack),
            f"{row['match_id']}: a team is not in the fit",
        )
    solver = record["solver"]
    require(solver["status"] == "converged", "only a converged fit can be recorded")
    require(
        set(solver["checks"]) == {"last_step", "relative_gradient", "half_squared_decrement"}
        and all(0 <= c["value"] <= c["limit"] for c in solver["checks"].values()),
        "the solver values do not meet the acceptance rule",
    )
    rho = record["rho"]
    require(
        (rho is not None) == run["model_id"].startswith("dixon-coles-2s"),
        "rho belongs to the Dixon-Coles models only",
    )
    require(rho is None or rho["lower"] <= rho["rho"] <= rho["upper"], "rho is not admissible")
    require(record["content_sha256"] == content_sha256(record), "content_sha256 does not match")


def _path(experiments_dir: Path, run_id: str, as_of: dt.date) -> Path:
    directory = experiments_dir / DIAGNOSTICS_DIR / check_run_id(run_id) / "artifacts"
    return directory / f"{as_of.isoformat()}.json"


def write_diagnostics(record: dict, experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR) -> Path:
    run_id = record["run"]["run_id"]
    as_of = dt.date.fromisoformat(record["forecast_date"])
    validate_diagnostics(record, run_id, as_of)
    final = _path(experiments_dir, run_id, as_of)
    return write_new(record, final, experiments_dir, f"diagnostic record {run_id} {as_of}")


def read_diagnostics(experiments_dir: Path, run_id: str, as_of: dt.date) -> dict:
    return read_canonical(
        _path(experiments_dir, run_id, as_of),
        f"diagnostics {run_id} {as_of}",
        lambda record: validate_diagnostics(record, run_id, as_of),
    )


def recheck_diagnostics(
    experiments_dir: Path, run_id: str, as_of: dt.date, data: DevelopmentData
) -> dict:
    """Replay the date again; return the saved record if every value is reproduced exactly."""
    record = read_diagnostics(experiments_dir, run_id, as_of)
    fresh = build_diagnostics(experiments_dir, run_id, as_of, data)
    differing = sorted(k for k in record if k not in CREATION_KEYS and record[k] != fresh[k])
    require(not differing, f"diagnostics {run_id} {as_of}: replayed values differ in {differing}")
    return record


def _check_against_run(experiments_dir: Path, record: dict, warnings: list[str]) -> None:
    run = record["run"]
    run_id = run["run_id"]
    for key, value in _run_identity(experiments_dir, run_id).items():
        require(run[key] == value, f"{key} differs from the run record")
    path = experiments_dir / run_id / FORECASTS_PATH
    if not path.is_file():
        warnings.append(f"{run_id}: forecast file not available locally")
        return
    require(sha256(path.read_bytes()) == run["forecasts_sha256"], "forecast file does not match")
    table = _forecasts(experiments_dir, run_id)
    require(
        forecast_content_sha256(table) == run["forecast_content_sha256"],
        "forecast_content_sha256 does not match the forecasts",
    )
    frame = table.frame().set_index("match_id")
    cutoff = dt.date.fromisoformat(record["forecast_date"]) - dt.timedelta(days=1)
    on_date = set(frame.index[[c == cutoff for c in frame["information_cutoff_date"]]])
    require({row["match_id"] for row in record["targets"]} == on_date, "the targets differ")
    for row in record["targets"]:
        require(
            all(row[k] == frame.loc[row["match_id"], k] for k in PROBABILITY_COLUMNS),
            f"{row['match_id']}: probabilities differ from the stored forecasts",
        )


def verify_diagnostics(experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR) -> VerifyReport:
    """Check every record against its run and forecasts, without refitting. Never raises."""
    report = VerifyReport()
    root = experiments_dir / DIAGNOSTICS_DIR
    if not root.exists():
        return report
    if not root.is_dir():
        report.errors.append(f"{DIAGNOSTICS_DIR}: must be a directory")
        return report
    for path in sorted(p for p in root.rglob("*") if not p.is_dir()):
        name = path.relative_to(experiments_dir).as_posix()
        try:
            run_id, folder, file = path.relative_to(root).parts
            as_of = dt.date.fromisoformat(path.stem)
            if folder != "artifacts" or file != f"{as_of.isoformat()}.json":
                raise ValueError(name)
        except ValueError:
            report.errors.append(f"{name}: unexpected entry")
            continue
        where = f"diagnostics {run_id} {as_of}"
        try:
            record = read_diagnostics(experiments_dir, run_id, as_of)
            _check_against_run(experiments_dir, record, report.warnings)
        except RunStoreError as exc:
            text = str(exc)
            report.errors.append(text if text.startswith(where) else f"{where}: {text}")
        except Exception as exc:  # noqa: BLE001 - report every record; never crash verify
            report.errors.append(f"{where}: unexpected error ({type(exc).__name__}: {exc})")
    return report
