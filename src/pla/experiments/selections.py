"""Elo selection records (decisions D-041, D-043, D-045).

    experiments/selections/<selection_id>.json    committed: canonical JSON, aggregates only

A record is made from the 24 stored runs of the approved Elo grid. It holds their identities and
per-season log losses, and two results that must not be confused:

- `season_ahead`: for each validation season, the configuration with the lowest mean log loss
  over the *earlier* validation seasons only. 2011-12 has no earlier evidence and uses the
  default. This schedule configures the headline `elo-season-ahead` run.
- `frozen`: the configuration with the lowest mean over all ten seasons, carried forward to M3.
  Its mean is a tuning score, not an estimate of performance.

The choices use only the per-season log losses stored in the run records. Integrity is checked at
three levels:

1. `read_selection`: structure, canonical form, content hash, and every choice, recalculated from
   the record's list of runs;
2. `verify_selections`: also the listed runs' stored records and local forecasts, and, for every
   `elo-season-ahead` run, the exact selection it names (id and content hash), that selection's
   schedule, and forecasts exactly equal to the chosen runs';
3. `build_selection` and `recheck_selection`: also every stored score, recalculated from the 24
   forecast files and the validation data by the run store's `load_run_result`. No selection can
   be made without this.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import platform
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

import pla
from pla.evaluation.data import DevelopmentData
from pla.evaluation.errors import EvaluationInputError
from pla.evaluation.forecasts import (
    ForecastTable,
    forecast_content_sha256,
    validate_forecast_table,
)
from pla.evaluation.metrics import METRICS_VERSION
from pla.evaluation.periods import VALIDATION_SEASONS
from pla.evaluation.provenance import canonical_json
from pla.experiments.comparisons import (
    _CREATION_KEYS,
    _ENVIRONMENT_KEYS,
    _check_git,
    _is_float,
    _is_hex,
    _keys,
    _require,
    _sha256,
    content_sha256,
)
from pla.experiments.store import (
    DEFAULT_EXPERIMENTS_DIR,
    FORECASTS_PATH,
    RECORD_FILE,
    SELECTIONS_DIR,
    TMP_PREFIX,
    RunStoreError,
    VerifyReport,
    check_run_id,
    load_run_result,
    read_record,
    run_ids,
)
from pla.models.base import ModelConfigError
from pla.models.elo import (
    C_GRID,
    DEFAULT,
    DELTA_GRID,
    K_GRID,
    EloForecaster,
    EloParameters,
    SeasonAheadEloForecaster,
    approved_grid,
)

SELECTION_FORMAT = "pla.selection.record/1"
RULE = {
    "metric": "log_loss",
    "score": "unweighted mean of the eligible seasons' stored mean log losses; lowest wins",
    "season_ahead_evidence": "validation seasons before the target season",
    "frozen_evidence": "all ten validation seasons",
    "first_season": "default configuration, no evidence",
    "ties": "exactly equal scores: smaller k, then smaller c, then delta nearer 0",
    "grid_edges": "reported for k, c and delta; delta is always at an edge, because its approved "
    "grid has only two values",
}
FROZEN_MEANING = "tuning score, not an estimate of performance"

_KEYS = {
    "record_format",
    "selection_id",
    "created_at_utc",
    "git_commit",
    "git_dirty",
    "environment",
    "rule",
    "runs_git_commit",
    "scope",
    "data_snapshot_sha256",
    "metrics_version",
    "runs",
    "season_ahead",
    "frozen",
    "content_sha256",
}
_RUN_KEYS = {
    "run_id",
    "parameters",
    "model_version",
    "config_sha256",
    "record_sha256",
    "forecasts_sha256",
    "forecast_content_sha256",
    "log_loss_by_season",
}


# --- The selection rule ----------------------------------------------------------------------


def eligible_seasons(season: str) -> tuple[str, ...]:
    """The validation seasons before `season`: the only evidence allowed for it."""
    return VALIDATION_SEASONS[: VALIDATION_SEASONS.index(season)]


def _edges(parameters: EloParameters) -> list[str]:
    """Which parameters lie at an end of their grid. Delta always does: it has two values."""
    grids = {"k": K_GRID, "c": C_GRID, "delta": DELTA_GRID}
    return [n for n, grid in grids.items() if getattr(parameters, n) in (grid[0], grid[-1])]


def select(
    losses: Sequence[Mapping[str, float]], seasons: Sequence[str]
) -> tuple[int, list[float], list[int]]:
    """(chosen position, all scores, positions that share the lowest score).

    `losses` holds one mapping of season to mean log loss per configuration, in the order of
    `approved_grid()`, which is the tie-breaking order. Only `seasons` are read.
    """
    if not seasons:
        raise RunStoreError("a selection needs at least one season of evidence")
    scores = [math.fsum(by_season[s] for s in seasons) / len(seasons) for by_season in losses]
    lowest = min(scores)
    tied = [i for i, score in enumerate(scores) if score == lowest]
    return tied[0], scores, tied


def _choice(runs: list[dict], seasons: Sequence[str]) -> dict:
    chosen, scores, tied = select([r["log_loss_by_season"] for r in runs], seasons)
    parameters = EloParameters(**runs[chosen]["parameters"])
    return {
        "eligible_seasons": list(seasons),
        "scores": scores,
        "lowest_score": scores[chosen],
        "tied_run_ids": [runs[i]["run_id"] for i in tied] if len(tied) > 1 else [],
        "run_id": runs[chosen]["run_id"],
        "parameters": parameters.to_dict(),
        "at_grid_edge": _edges(parameters),
    }


def _results(runs: list[dict]) -> dict:
    """Both results, from the list of runs alone."""
    default = next(r for r in runs if r["parameters"] == DEFAULT.to_dict())
    season_ahead = {}
    for season in VALIDATION_SEASONS:
        earlier = eligible_seasons(season)
        if earlier:
            season_ahead[season] = {"basis": "earlier_seasons", **_choice(runs, earlier)}
        else:
            season_ahead[season] = {
                "basis": "default",
                "eligible_seasons": [],
                "scores": [],
                "lowest_score": None,
                "tied_run_ids": [],
                "run_id": default["run_id"],
                "parameters": DEFAULT.to_dict(),
                "at_grid_edge": _edges(DEFAULT),
            }
    frozen = {**_choice(runs, VALIDATION_SEASONS), "meaning": FROZEN_MEANING}
    return {"season_ahead": season_ahead, "frozen": frozen}


def schedule_config(record: dict) -> dict:
    """The configuration of a selection's `elo-season-ahead` run: its schedule, and which
    selection that schedule came from."""
    return {
        "schedule": {s: dict(v["parameters"]) for s, v in record["season_ahead"].items()},
        "selection": {
            "selection_id": record["selection_id"],
            "content_sha256": record["content_sha256"],
        },
    }


# --- Building and writing --------------------------------------------------------------------


def _local_forecasts(experiments_dir: Path, run_id: str, sha256: str) -> ForecastTable | None:
    """The run's forecast table, or None if it is not on this computer."""
    path = experiments_dir / run_id / FORECASTS_PATH
    if not path.is_file():
        return None
    _require(_sha256(path.read_bytes()) == sha256, f"{run_id}: forecast file does not match")
    table = validate_forecast_table(pd.read_parquet(path))
    _require(table.run_id == run_id, f"{run_id}: forecast file belongs to {table.run_id!r}")
    return table


def _elo_parameters(manifest: dict) -> EloParameters:
    if manifest["model_id"] != EloForecaster.model_id:
        raise RunStoreError(f"{manifest['run_id']}: not an {EloForecaster.model_id!r} run")
    try:
        return EloForecaster.from_config(manifest["config"]["model"]).parameters
    except (ModelConfigError, KeyError) as exc:
        raise RunStoreError(f"{manifest['run_id']}: {exc}") from None


def _run_entry(experiments_dir: Path, run_id: str) -> tuple[dict, dict]:
    """The identity and evidence of one stored run, and its evaluation record."""
    stored = read_record(experiments_dir, run_id)
    evaluation, manifest = stored["evaluation"], stored["evaluation"]["manifest"]
    parameters = _elo_parameters(manifest)
    _require(evaluation["overall"]["n_log_loss_infinite"] == 0, f"{run_id}: infinite log loss")
    sha256 = stored["artifacts"]["forecasts"]["sha256"]
    return {
        "run_id": run_id,
        "parameters": parameters.to_dict(),
        "model_version": manifest["model_version"],
        "config_sha256": manifest["config_sha256"],
        "record_sha256": _sha256((experiments_dir / run_id / RECORD_FILE).read_bytes()),
        "forecasts_sha256": sha256,
        "log_loss_by_season": {s: float(v["log_loss"]) for s, v in evaluation["by_season"].items()},
    }, evaluation


def _shared(evaluation: dict) -> dict:
    """What all 24 runs must have in common (D-045: one commit, snapshot and scope)."""
    manifest = evaluation["manifest"]
    counts = {s: v["n"] for s, v in evaluation["by_season"].items()}
    return {
        "runs_git_commit": manifest["git_commit"],
        "runs_git_dirty": manifest["git_dirty"],
        "scope": {**evaluation["scope"], "matches_by_season": counts},
        "data_snapshot_sha256": evaluation["data_snapshot_sha256"],
        "metrics_version": evaluation["metrics_version"],
        "result_access": manifest["config"]["data"],
        "walk_forward": manifest["config"]["walk_forward"],
        "model_version": manifest["model_version"],
    }


def _rescore(
    experiments_dir: Path, runs: Sequence[dict], scope_sha256: str, data: DevelopmentData
) -> None:
    """Recalculate every run's scores from its forecasts and the validation results.

    `load_run_result` requires the complete recalculated evaluation to equal the stored one.
    """
    for run in runs:
        result = load_run_result(experiments_dir, run["run_id"], data)
        _require(
            result.scope.scope_sha256 == scope_sha256
            and {s: v["log_loss"] for s, v in result.by_season.items()}
            == run["log_loss_by_season"],
            f"{run['run_id']}: recalculated log losses differ",
        )


def build_selection(
    experiments_dir: Path,
    selection_id: str,
    grid_run_ids: Sequence[str],
    data: DevelopmentData,
    *,
    git_commit: str | None = None,
    git_dirty: bool | None = None,
    created_at_utc: str | None = None,
) -> dict:
    """The validated selection record for the 24 grid runs, given in any order.

    Every run is first re-scored from its forecasts and `data`; a wrong stored score is refused.
    """
    check_run_id(selection_id)
    if isinstance(grid_run_ids, str) or len(set(grid_run_ids)) != len(approved_grid()):
        raise RunStoreError(f"a selection needs exactly {len(approved_grid())} different runs")
    entries, shared = {}, None
    for run_id in grid_run_ids:
        entry, evaluation = _run_entry(experiments_dir, run_id)
        common = _shared(evaluation)
        if shared is None:
            shared = common
        for key, value in common.items():
            _require(value == shared[key], f"{run_id}: {key} differs from the other runs")
        table = _local_forecasts(experiments_dir, run_id, entry["forecasts_sha256"])
        if table is None:
            raise RunStoreError(f"{run_id}: forecast file not available locally")
        entry["forecast_content_sha256"] = forecast_content_sha256(table)
        parameters = EloParameters(**entry["parameters"])
        _require(parameters not in entries, f"{run_id}: configuration appears twice")
        entries[parameters] = entry
    _require(
        shared["runs_git_commit"] is not None and shared["runs_git_dirty"] is False,
        "the grid runs must all come from one commit with a clean working tree",
    )
    runs = [entries[parameters] for parameters in approved_grid()]
    _rescore(experiments_dir, runs, shared["scope"]["scope_sha256"], data)
    record = {
        "record_format": SELECTION_FORMAT,
        "selection_id": selection_id,
        "created_at_utc": created_at_utc or dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "environment": {
            "pla_version": pla.__version__,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
        },
        "rule": dict(RULE),
        "runs_git_commit": shared["runs_git_commit"],
        "scope": shared["scope"],
        "data_snapshot_sha256": shared["data_snapshot_sha256"],
        "metrics_version": shared["metrics_version"],
        "runs": runs,
        **_results(runs),
    }
    record["content_sha256"] = content_sha256(record)
    validate_selection(record, selection_id)
    return record


def write_selection(record: dict, experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR) -> Path:
    """Save a record in one step. An existing selection id is refused, never overwritten."""
    selection_id = check_run_id(record.get("selection_id") if isinstance(record, dict) else None)
    validate_selection(record, selection_id)
    final = experiments_dir / SELECTIONS_DIR / f"{selection_id}.json"
    if final.exists():
        raise RunStoreError(f"selection {selection_id!r} already exists; ids are never reused")
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = experiments_dir / f"{TMP_PREFIX}{selection_id}-{uuid.uuid4().hex}"
    try:
        tmp.write_bytes((canonical_json(record) + "\n").encode("utf-8"))
        os.rename(tmp, final)
    finally:
        tmp.unlink(missing_ok=True)
    return final


# --- Validation ------------------------------------------------------------------------------


def _check_runs(runs: object) -> None:
    grid = approved_grid()
    _require(isinstance(runs, list) and len(runs) == len(grid), "a selection needs 24 runs")
    for run, parameters in zip(runs, grid, strict=True):
        _keys(run, _RUN_KEYS, "run")
        check_run_id(run["run_id"])
        _require(
            canonical_json(run["parameters"]) == canonical_json(parameters.to_dict()),
            "the runs must be the approved grid, in tie-breaking order",
        )
        _require(run["model_version"] == EloForecaster.model_version, "unknown model_version")
        for key in (
            "config_sha256",
            "record_sha256",
            "forecasts_sha256",
            "forecast_content_sha256",
        ):
            _require(_is_hex(run[key], 64), f"{run['run_id']}: invalid {key}")
        losses = run["log_loss_by_season"]
        _require(
            isinstance(losses, dict)
            and sorted(losses) == list(VALIDATION_SEASONS)
            and all(_is_float(v) and v >= 0 for v in losses.values()),
            f"{run['run_id']}: needs a finite log loss for each validation season",
        )
    _require(len({r["run_id"] for r in runs}) == len(runs), "a run appears twice")


def validate_selection(record: object, selection_id: str) -> None:
    """Check the structure and recalculate every choice from the listed runs."""
    check_run_id(selection_id)
    _keys(record, _KEYS, "selection record")
    _require(record["record_format"] == SELECTION_FORMAT, "unknown record_format")
    _require(record["selection_id"] == selection_id, "selection_id does not match")
    _require(record["rule"] == RULE, "unknown selection rule")
    _require(record["metrics_version"] == METRICS_VERSION, "unknown metrics_version")
    _require(_is_hex(record["data_snapshot_sha256"], 64), "invalid data_snapshot_sha256")
    _require(_is_hex(record["runs_git_commit"], 40), "invalid runs_git_commit")
    try:
        created = dt.datetime.fromisoformat(record["created_at_utc"])
    except (TypeError, ValueError):
        raise RunStoreError("created_at_utc must be an ISO 8601 timestamp") from None
    _require(created.utcoffset() == dt.timedelta(0), "created_at_utc must be in UTC")
    _check_git(record, "selection")
    environment = _keys(record["environment"], _ENVIRONMENT_KEYS, "environment")
    _require(all(isinstance(v, str) and v for v in environment.values()), "invalid environment")
    scope = _keys(
        record["scope"], {"seasons", "n_matches", "scope_sha256", "matches_by_season"}, "scope"
    )
    _require(
        scope["seasons"] == list(VALIDATION_SEASONS)
        and isinstance(scope["matches_by_season"], dict)
        and sorted(scope["matches_by_season"]) == scope["seasons"]
        and all(type(n) is int and n > 0 for n in scope["matches_by_season"].values())
        and scope["n_matches"] == sum(scope["matches_by_season"].values())
        and _is_hex(scope["scope_sha256"], 64),
        "the scope must cover the ten validation seasons",
    )
    _check_runs(record["runs"])
    for part, expected in _results(record["runs"]).items():
        _require(
            canonical_json(record[part]) == canonical_json(expected),
            f"{part} does not follow from the runs and the selection rule",
        )
    _require(record["content_sha256"] == content_sha256(record), "content_sha256 does not match")


def selection_ids(experiments_dir: Path) -> list[str]:
    """Names of the saved selections, sorted."""
    directory = experiments_dir / SELECTIONS_DIR
    if not directory.is_dir():
        return []
    return sorted(p.stem for p in directory.iterdir() if p.suffix == ".json")


def read_selection(experiments_dir: Path, selection_id: str) -> dict:
    """Read and validate a saved selection, which must be in canonical form."""
    check_run_id(selection_id)
    path = experiments_dir / SELECTIONS_DIR / f"{selection_id}.json"
    if not path.is_file():
        raise RunStoreError(f"selection {selection_id}: record is missing")
    try:
        text = path.read_bytes().decode("utf-8")
        record = json.loads(text)
        validate_selection(record, selection_id)
        canonical = canonical_json(record) + "\n"
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RunStoreError(f"selection {selection_id}: not valid JSON ({exc})") from None
    except (RunStoreError, EvaluationInputError) as exc:
        raise RunStoreError(f"selection {selection_id}: {exc}") from None
    except (TypeError, KeyError, AttributeError, ValueError) as exc:
        raise RunStoreError(
            f"selection {selection_id}: malformed record ({type(exc).__name__}: {exc})"
        ) from None
    if text != canonical:
        raise RunStoreError(f"selection {selection_id}: record is not in canonical form")
    return record


# --- Checks against the runs -----------------------------------------------------------------


def _check_selection_runs(experiments_dir: Path, record: dict, warnings: list[str]) -> None:
    """Every listed run must agree with its stored record and, if present, its forecasts."""
    expected = {k: record[k] for k in ("scope", "data_snapshot_sha256", "metrics_version")}
    expected |= {"runs_git_commit": record["runs_git_commit"], "runs_git_dirty": False}
    for run in record["runs"]:
        entry, evaluation = _run_entry(experiments_dir, run["run_id"])
        for key, value in entry.items():
            _require(run[key] == value, f"{run['run_id']}: {key} differs from the run record")
        shared = _shared(evaluation)
        for key, value in expected.items():
            _require(shared[key] == value, f"{run['run_id']}: {key} differs from the run record")
        table = _local_forecasts(experiments_dir, run["run_id"], run["forecasts_sha256"])
        if table is None:
            warnings.append(f"{run['run_id']}: forecast file not available locally")
        else:
            _require(
                forecast_content_sha256(table) == run["forecast_content_sha256"],
                f"{run['run_id']}: forecast_content_sha256 does not match the forecasts",
            )


def check_season_ahead_run(experiments_dir: Path, record: dict, run_id: str) -> bool:
    """Check an `elo-season-ahead` run against the selection whose schedule it uses.

    The run must name this selection by id and content hash. The schedule, scope, data and
    versions must be the selection's, and each season's forecasts must equal exactly
    those of the season's chosen fixed run. Returns False if a forecast file is not on this
    computer, so that the forecasts could not be compared.
    """
    stored = read_record(experiments_dir, run_id)
    evaluation = stored["evaluation"]
    manifest = evaluation["manifest"]
    name = f"selection {record['selection_id']}"
    _require(
        manifest["model_id"] == SeasonAheadEloForecaster.model_id
        and manifest["model_version"] == SeasonAheadEloForecaster.model_version,
        f"{run_id}: not a current {SeasonAheadEloForecaster.model_id} run",
    )
    expected = SeasonAheadEloForecaster.from_config(schedule_config(record)).config()
    _require(
        manifest["config"]["model"].get("selection") == expected["selection"],
        f"{run_id}: does not name {name} with its content hash",
    )
    _require(
        manifest["config"]["model"] == expected, f"{run_id}: does not use the schedule of {name}"
    )
    shared = _shared(evaluation)
    for key in ("scope", "data_snapshot_sha256", "metrics_version"):
        _require(shared[key] == record[key], f"{run_id}: {key} differs from {name}")
    # The same driver settings and result access as the fixed runs (all 24 agree on these).
    first = _shared(read_record(experiments_dir, record["runs"][0]["run_id"])["evaluation"])
    for key in ("result_access", "walk_forward"):
        _require(shared[key] == first[key], f"{run_id}: {key} differs from the fixed runs")
    # The scores alone already show a mismatch, even without the forecast files.
    fixed = {r["run_id"]: r for r in record["runs"]}
    for season, choice in record["season_ahead"].items():
        _require(
            evaluation["by_season"][season]["log_loss"]
            == fixed[choice["run_id"]]["log_loss_by_season"][season],
            f"{run_id}: the {season} log loss differs from {choice['run_id']}",
        )
    columns = ["p_home", "p_draw", "p_away", "information_cutoff_date"]
    table = _local_forecasts(experiments_dir, run_id, stored["artifacts"]["forecasts"]["sha256"])
    if table is None:
        return False
    adaptive = table.frame().set_index("match_id")[columns]
    remaining = dict(record["scope"]["matches_by_season"])
    for chosen in sorted({c["run_id"] for c in record["season_ahead"].values()}):
        source = _local_forecasts(experiments_dir, chosen, fixed[chosen]["forecasts_sha256"])
        if source is None:
            return False
        seasons = [s for s, c in record["season_ahead"].items() if c["run_id"] == chosen]
        reference = source.frame().set_index("match_id")[columns]
        _require(set(reference.index) == set(adaptive.index), f"{run_id}: matches differ")
        # A row belongs to the season whose 1 August to 31 July window holds the match (D-022).
        for season in seasons:
            start, end = dt.date(int(season[:4]), 8, 1), dt.date(int(season[:4]) + 1, 8, 1)
            cutoffs = [c + dt.timedelta(days=1) for c in reference["information_cutoff_date"]]
            rows = reference.index[[start <= day < end for day in cutoffs]]
            _require(len(rows) == remaining.pop(season), f"{run_id}: {season} rows are missing")
            _require(
                adaptive.loc[rows].equals(reference.loc[rows]),
                f"{run_id}: {season} forecasts differ from {chosen}",
            )
    return True


def require_usable_selection(
    experiments_dir: Path, selection_id: str, data: DevelopmentData, scope_sha256: str
) -> dict:
    """The selection for a new `elo-season-ahead` run, checked before anything is run.

    The record and all 24 runs must verify, with their forecast files present, and the data and
    scope of the new run must be the selection's.
    """
    record = read_selection(experiments_dir, selection_id)
    missing: list[str] = []
    _check_selection_runs(experiments_dir, record, missing)
    _require(not missing, "; ".join(missing))
    _require(
        record["data_snapshot_sha256"] == data.snapshot_sha256
        and record["scope"]["scope_sha256"] == scope_sha256,
        f"selection {selection_id}: made for a different data snapshot or scope",
    )
    return record


def recheck_selection(experiments_dir: Path, selection_id: str, data: DevelopmentData) -> dict:
    """Rebuild a saved selection from the runs, forecasts and data; return it if it agrees.

    All 24 runs are re-scored. Only the facts of the record's creation are not recalculated.
    """
    record = read_selection(experiments_dir, selection_id)
    fresh = build_selection(
        experiments_dir, selection_id, [run["run_id"] for run in record["runs"]], data
    )
    differing = sorted(k for k in record if k not in _CREATION_KEYS and record[k] != fresh[k])
    _require(not differing, f"selection {selection_id}: recalculated values differ in {differing}")
    return record


def verify_selections(experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR) -> VerifyReport:
    """Check every selection and every season-ahead run. Never raises for store problems."""
    report = VerifyReport()
    directory = experiments_dir / SELECTIONS_DIR
    if directory.exists() and not directory.is_dir():
        report.errors.append(f"{SELECTIONS_DIR}: must be a directory")
    if directory.is_dir():
        for entry in sorted(directory.iterdir()):
            if entry.suffix != ".json" or not entry.is_file():
                report.errors.append(f"{SELECTIONS_DIR}/{entry.name}: unexpected entry")
    records = {}
    for selection_id in selection_ids(experiments_dir):
        try:
            record = read_selection(experiments_dir, selection_id)
            _check_selection_runs(experiments_dir, record, report.warnings)
            records[selection_id] = record
        except RunStoreError as exc:
            text, prefix = str(exc), f"selection {selection_id}:"
            report.errors.append(text if text.startswith(prefix) else f"{prefix} {text}")
        except Exception as exc:  # noqa: BLE001 - report every record; never crash verify
            report.errors.append(
                f"selection {selection_id}: unexpected error ({type(exc).__name__}: {exc})"
            )
    for run_id in run_ids(experiments_dir):
        try:
            manifest = read_record(experiments_dir, run_id)["evaluation"]["manifest"]
        except RunStoreError:
            continue  # reported by the run store's own `verify`
        if manifest["model_id"] != SeasonAheadEloForecaster.model_id:
            continue
        try:
            reference = manifest["config"]["model"].get("selection")
            _require(isinstance(reference, dict), f"{run_id}: names no selection record")
            named = reference["selection_id"]
            _require(
                named in records, f"{run_id}: selection {named!r} is missing or did not verify"
            )
            if not check_season_ahead_run(experiments_dir, records[named], run_id):
                report.warnings.append(f"{run_id}: forecasts not compared, files not available")
        except RunStoreError as exc:
            report.errors.append(str(exc))
        except Exception as exc:  # noqa: BLE001 - report every run; never crash verify
            report.errors.append(f"{run_id}: unexpected error ({type(exc).__name__}: {exc})")
    return report
