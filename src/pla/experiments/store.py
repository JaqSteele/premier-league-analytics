"""Run records and the run index (decisions D-031, D-035). Layout:

    experiments/<run_id>/run.json                      committed: aggregate record, canonical JSON
    experiments/<run_id>/artifacts/forecasts.parquet   git-ignored: the forecast table only
    experiments/index.csv                              committed: one row per run, rebuilt from
                                                       the run.json files (the source of truth)

Records hold aggregate metrics and identifiers only: no scores, no per-match rows. The forecast
table is kept locally so a run can be re-scored; it contains no outcomes.

Writes are atomic: a run is written into a temporary directory and renamed into place in one
step, and the index is written to a temporary file and moved into place with os.replace. A
run_id that already exists is refused. Nothing here deletes or overwrites a run.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import math
import os
import re
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from pla import paths
from pla.evaluation.alignment import align
from pla.evaluation.data import DevelopmentData, build_scope
from pla.evaluation.errors import EvaluationInputError
from pla.evaluation.evaluate import RECORD_FORMAT as EVALUATION_RECORD_FORMAT
from pla.evaluation.evaluate import EvaluationResult, evaluate
from pla.evaluation.forecasts import validate_forecast_table
from pla.evaluation.periods import VALIDATION, check_scorable, season_role
from pla.evaluation.provenance import (
    RUN_ID_PATTERN,
    RunManifest,
    canonical_json,
)
from pla.evaluation.walk_forward import BATCHING, CUTOFF_RULE, DRIVER_VERSION, WalkForwardRun

RECORD_FORMAT = "pla.experiment.run/1"
RECORD_FILE = "run.json"
FORECASTS_PATH = "artifacts/forecasts.parquet"
INDEX_FILE = "index.csv"
TMP_PREFIX = ".tmp-"
COMPARISONS_DIR = "comparisons"
SELECTIONS_DIR = "selections"
DIAGNOSTICS_DIR = "diagnostics"
CALIBRATION_DIR = "calibration"
OVER_UNDER_DIR = "over_under_2_5"
HOLDOUT_DIR = "holdout"
RESERVED_DIRS = (
    COMPARISONS_DIR,
    SELECTIONS_DIR,
    DIAGNOSTICS_DIR,
    CALIBRATION_DIR,
    OVER_UNDER_DIR,
    HOLDOUT_DIR,
)
"""Directories for the other kinds of saved record (pla.experiments); never 1X2 runs."""
DEFAULT_EXPERIMENTS_DIR = paths.REPO_ROOT / "experiments"
INDEX_COLUMNS: tuple[str, ...] = (
    "run_id",
    "created_at_utc",
    "model_id",
    "model_version",
    "config_sha256",
    "seasons",
    "n_matches",
    "scope_sha256",
    "data_snapshot_sha256",
    "git_commit",
    "git_dirty",
    "log_loss",
    "n_log_loss_infinite",
    "rps",
    "brier",
    "accuracy",
    "record_sha256",
)

_SHA256 = re.compile(r"[0-9a-f]{64}")
_RECORD_KEYS = {"record_format", "run_id", "evaluation", "walk_forward", "artifacts"}
_EVALUATION_KEYS = {
    "record_format",
    "run_id",
    "manifest",
    "scope",
    "data_snapshot_sha256",
    "metrics_version",
    "overall",
    "by_season",
    "infinite_log_loss_match_ids",
}
_SUMMARY_KEYS = {
    "n",
    "log_loss",
    "n_log_loss_infinite",
    "rps",
    "brier",
    "accuracy",
    "metrics_version",
}
_WALK_FORWARD_KEYS = {
    "driver_version",
    "cutoff_rule",
    "batching",
    "n_dates",
    "first_date",
    "last_date",
}


class RunStoreError(ValueError):
    """A run record, the index or a forecast file is missing, invalid or inconsistent."""


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- Records ---------------------------------------------------------------------------------


def build_record(run: WalkForwardRun, forecasts_sha256: str) -> dict:
    """The aggregate record of a completed walk-forward run."""
    if not isinstance(run, WalkForwardRun):
        raise TypeError("run must be a WalkForwardRun")
    return {
        "record_format": RECORD_FORMAT,
        "run_id": run.manifest.run_id,
        "evaluation": run.result.to_record(),
        "walk_forward": run.summary(),
        "artifacts": {
            "forecasts": {
                "path": FORECASTS_PATH,
                "sha256": forecasts_sha256,
                "rows": len(run.forecasts),
            }
        },
    }


def manifest_from_record(manifest: object) -> RunManifest:
    """Rebuild (and so re-validate) a RunManifest from its record form."""
    if not isinstance(manifest, dict) or "config" not in manifest:
        raise RunStoreError("record has no valid manifest")
    fields = {k: v for k, v in manifest.items() if k != "config"}
    try:
        return RunManifest(**fields, config_json=canonical_json(manifest["config"]))
    except (TypeError, EvaluationInputError) as exc:
        raise RunStoreError(f"invalid manifest in record: {exc}") from None


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RunStoreError(message)


# --- Run ids (stricter than the M2.2 rule, because run ids become directory names) -------------

_EXPERIMENT_RUN_ID = re.compile(r"[a-z0-9][a-z0-9._-]{1,62}[a-z0-9]")
_WINDOWS_RESERVED = frozenset(
    {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(10)), *(f"lpt{i}" for i in range(10))}
)


def check_run_id(run_id: object) -> str:
    """Validate a run id before it is used in any path; return it unchanged.

    On top of the M2.2 rule (3-64 lowercase ASCII letters, digits, '.', '_', '-', starting with a
    letter or digit), an experiment run id must end with a letter or digit (Windows drops trailing
    dots), must not contain '..', and must not be a Windows reserved device name such as `con`,
    `nul`, `com1` or `lpt1`, with or without an extension.
    """
    if not isinstance(run_id, str):
        raise RunStoreError(f"invalid run id {run_id!r}: must be a string")
    if not (RUN_ID_PATTERN.fullmatch(run_id) and _EXPERIMENT_RUN_ID.fullmatch(run_id)):
        raise RunStoreError(
            f"invalid run id {run_id!r}: use 3-64 lowercase ASCII letters, digits, '.', '_' or "
            "'-', starting and ending with a letter or digit"
        )
    if ".." in run_id:
        raise RunStoreError(f"invalid run id {run_id!r}: consecutive dots are not allowed")
    if run_id.split(".")[0] in _WINDOWS_RESERVED:
        raise RunStoreError(f"invalid run id {run_id!r}: reserved device name on Windows")
    if run_id in RESERVED_DIRS:
        raise RunStoreError(f"invalid run id {run_id!r}: reserved for saved {run_id}")
    return run_id


# --- Record validation -----------------------------------------------------------------------

_TOLERANCE = 1e-12


def _is_int(value: object) -> bool:
    return type(value) is int


def _is_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _is_identifier(value: object) -> bool:
    return isinstance(value, str) and value != "" and not any(c in value for c in "\t\n\r")


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and bool(_SHA256.fullmatch(value))


def _iso_date(value: object, where: str) -> dt.date:
    _require(isinstance(value, str), f"{where} must be an ISO date string")
    try:
        parsed = dt.date.fromisoformat(value)
    except ValueError:
        raise RunStoreError(f"{where} must be an ISO date string, got {value!r}") from None
    _require(parsed.isoformat() == value, f"{where} must be written as YYYY-MM-DD")
    return parsed


def _check_summary(summary: object, where: str, metrics_version: str) -> dict:
    _require(
        isinstance(summary, dict) and set(summary) == _SUMMARY_KEYS,
        f"{where}: summary must be an object with keys {sorted(_SUMMARY_KEYS)}",
    )
    n = summary["n"]
    _require(_is_int(n) and n > 0, f"{where}: n must be a positive integer")
    infinite = summary["n_log_loss_infinite"]
    _require(
        _is_int(infinite) and 0 <= infinite <= n,
        f"{where}: n_log_loss_infinite must be an integer between 0 and n",
    )
    log_loss = summary["log_loss"]
    if infinite:
        _require(log_loss == "+inf", f"{where}: log_loss must be '+inf' when losses are infinite")
    else:
        _require(_is_number(log_loss) and log_loss >= 0, f"{where}: log_loss must be a number >= 0")
    for name, upper in (("rps", 1.0), ("brier", 2.0), ("accuracy", 1.0)):
        value = summary[name]
        _require(
            _is_number(value) and -_TOLERANCE <= value <= upper + _TOLERANCE,
            f"{where}: {name} must be a number between 0 and {upper:g}",
        )
    _require(summary["metrics_version"] == metrics_version, f"{where}: metrics_version differs")
    return summary


def validate_record(record: object, run_id: str) -> None:
    """Check the structure, types, ranges and internal consistency of a run record."""
    check_run_id(run_id)
    _require(isinstance(record, dict) and set(record) == _RECORD_KEYS, "unexpected record keys")
    _require(record["record_format"] == RECORD_FORMAT, "unknown record_format")
    _require(record["run_id"] == run_id, f"record run_id {record['run_id']!r} != {run_id!r}")

    evaluation = record["evaluation"]
    _require(
        isinstance(evaluation, dict) and set(evaluation) == _EVALUATION_KEYS,
        "unexpected evaluation keys",
    )
    _require(evaluation["record_format"] == EVALUATION_RECORD_FORMAT, "unknown evaluation format")
    _require(evaluation["run_id"] == run_id, "evaluation run_id does not match")
    metrics_version = evaluation["metrics_version"]
    _require(_is_identifier(metrics_version), "metrics_version must be a non-empty string")
    _require(_is_sha256(evaluation["data_snapshot_sha256"]), "invalid data_snapshot_sha256")
    manifest = manifest_from_record(evaluation["manifest"])
    _require(manifest.run_id == run_id, "manifest run_id does not match")
    _require(
        manifest.data_snapshot_sha256 == evaluation["data_snapshot_sha256"],
        "manifest data snapshot does not match the evaluation",
    )
    _require(manifest.metrics_version == metrics_version, "metrics versions differ")

    scope = evaluation["scope"]
    _require(
        isinstance(scope, dict) and set(scope) == {"seasons", "n_matches", "scope_sha256"},
        "unexpected scope keys",
    )
    seasons = scope["seasons"]
    _require(
        isinstance(seasons, list)
        and bool(seasons)
        and all(isinstance(s, str) for s in seasons)
        and seasons == sorted(set(seasons)),
        "scope seasons must be a non-empty, sorted list of distinct strings",
    )
    _require(
        all(season_role(s) == VALIDATION for s in seasons),
        "records may only cover validation seasons",
    )
    n_matches = scope["n_matches"]
    _require(_is_int(n_matches) and n_matches > 0, "n_matches must be a positive integer")
    _require(_is_sha256(scope["scope_sha256"]), "invalid scope_sha256")

    overall = _check_summary(evaluation["overall"], "overall", metrics_version)
    _require(overall["n"] == n_matches, "overall n does not match the scope")
    by_season = evaluation["by_season"]
    _require(
        isinstance(by_season, dict) and sorted(by_season) == seasons,
        "by_season must have one entry per scope season",
    )
    for season, summary in by_season.items():
        _check_summary(summary, f"by_season {season}", metrics_version)
    _require(
        sum(s["n"] for s in by_season.values()) == n_matches,
        "per-season counts do not add up to the scope",
    )
    _require(
        sum(s["n_log_loss_infinite"] for s in by_season.values()) == overall["n_log_loss_infinite"],
        "per-season infinite counts do not add up to the overall count",
    )
    infinite_ids = evaluation["infinite_log_loss_match_ids"]
    _require(
        isinstance(infinite_ids, list)
        and all(_is_identifier(m) for m in infinite_ids)
        and infinite_ids == sorted(set(infinite_ids))
        and len(infinite_ids) == overall["n_log_loss_infinite"],
        "infinite_log_loss_match_ids must be sorted, distinct identifiers matching the count",
    )

    walk_forward = record["walk_forward"]
    _require(
        isinstance(walk_forward, dict) and set(walk_forward) == _WALK_FORWARD_KEYS,
        "unexpected walk_forward keys",
    )
    _require(walk_forward["driver_version"] == DRIVER_VERSION, "unknown driver_version")
    _require(walk_forward["cutoff_rule"] == CUTOFF_RULE, "unknown cutoff_rule")
    _require(walk_forward["batching"] == BATCHING, "unknown batching")
    n_dates = walk_forward["n_dates"]
    _require(
        _is_int(n_dates) and 1 <= n_dates <= n_matches,
        "n_dates must be an integer between 1 and n_matches",
    )
    first = _iso_date(walk_forward["first_date"], "first_date")
    last = _iso_date(walk_forward["last_date"], "last_date")
    _require(first <= last, "first_date is after last_date")

    artifacts = record["artifacts"]
    _require(
        isinstance(artifacts, dict)
        and set(artifacts) == {"forecasts"}
        and isinstance(artifacts["forecasts"], dict)
        and set(artifacts["forecasts"]) == {"path", "sha256", "rows"},
        "unexpected artifacts",
    )
    forecasts = artifacts["forecasts"]
    _require(forecasts["path"] == FORECASTS_PATH, "unexpected forecast path")
    _require(_is_sha256(forecasts["sha256"]), "invalid forecast sha256")
    _require(
        _is_int(forecasts["rows"]) and forecasts["rows"] == n_matches,
        "forecast rows do not match the scope",
    )


def read_record(experiments_dir: Path, run_id: str) -> dict:
    """Read and validate experiments/<run_id>/run.json; it must be in canonical form.

    The run id is checked before any path is built from it.
    """
    check_run_id(run_id)
    path = experiments_dir / run_id / RECORD_FILE
    if not path.is_file():
        raise RunStoreError(f"{run_id}: {RECORD_FILE} is missing")
    try:
        text = path.read_bytes().decode("utf-8")
        record = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RunStoreError(f"{run_id}: {RECORD_FILE} is not valid JSON ({exc})") from None
    try:
        validate_record(record, run_id)
        canonical = canonical_json(record) + "\n"
    except RunStoreError as exc:
        raise RunStoreError(f"{run_id}: {exc}") from None
    except EvaluationInputError as exc:
        raise RunStoreError(f"{run_id}: {exc}") from None
    except (TypeError, KeyError, AttributeError, ValueError) as exc:
        raise RunStoreError(f"{run_id}: malformed record ({type(exc).__name__}: {exc})") from None
    if text != canonical:
        raise RunStoreError(f"{run_id}: {RECORD_FILE} is not in canonical form")
    return record


def run_ids(experiments_dir: Path) -> list[str]:
    """Run directories (temporary, hidden and reserved directories excluded), sorted."""
    if not experiments_dir.is_dir():
        return []
    return sorted(
        p.name
        for p in experiments_dir.iterdir()
        if p.is_dir() and not p.name.startswith(".") and p.name not in RESERVED_DIRS
    )


# --- Index -----------------------------------------------------------------------------------


def _format(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def index_row(record: dict, record_sha256: str) -> dict[str, str]:
    evaluation = record["evaluation"]
    manifest = evaluation["manifest"]
    overall = evaluation["overall"]
    values = {
        "run_id": record["run_id"],
        "created_at_utc": manifest["created_at_utc"],
        "model_id": manifest["model_id"],
        "model_version": manifest["model_version"],
        "config_sha256": manifest["config_sha256"],
        "seasons": ";".join(evaluation["scope"]["seasons"]),
        "n_matches": evaluation["scope"]["n_matches"],
        "scope_sha256": evaluation["scope"]["scope_sha256"],
        "data_snapshot_sha256": evaluation["data_snapshot_sha256"],
        "git_commit": manifest["git_commit"],
        "git_dirty": manifest["git_dirty"],
        "log_loss": overall["log_loss"],
        "n_log_loss_infinite": overall["n_log_loss_infinite"],
        "rps": overall["rps"],
        "brier": overall["brier"],
        "accuracy": overall["accuracy"],
        "record_sha256": record_sha256,
    }
    return {key: _format(values[key]) for key in INDEX_COLUMNS}


def index_text(experiments_dir: Path) -> str:
    """The index as it should be, built from every run record. Raises if any record is invalid."""
    rows = []
    for run_id in run_ids(experiments_dir):
        record = read_record(experiments_dir, run_id)
        sha = _sha256_file(experiments_dir / run_id / RECORD_FILE)
        rows.append(index_row(record, sha))
    rows.sort(key=lambda r: (r["created_at_utc"], r["run_id"]))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(INDEX_COLUMNS), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}{TMP_PREFIX}{uuid.uuid4().hex}")
    try:
        tmp.write_bytes(text.encode("utf-8"))
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def rebuild_index(experiments_dir: Path) -> Path:
    """Rewrite experiments/index.csv from the run records (refuses if any record is invalid)."""
    path = experiments_dir / INDEX_FILE
    _atomic_write(path, index_text(experiments_dir))
    return path


def read_index(experiments_dir: Path) -> list[dict[str, str]]:
    path = experiments_dir / INDEX_FILE
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


# --- Writing runs ----------------------------------------------------------------------------


def write_run(run: WalkForwardRun, experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR) -> Path:
    """Save a completed run atomically, then rebuild the index. Returns the run directory."""
    if not isinstance(run, WalkForwardRun):
        raise TypeError("run must be a WalkForwardRun")
    run_id = check_run_id(run.manifest.run_id)  # before any path is built from it
    experiments_dir.mkdir(parents=True, exist_ok=True)
    final = experiments_dir / run_id
    if final.exists():
        raise RunStoreError(f"run {run_id!r} already exists; run ids are never reused")
    index_text(experiments_dir)  # refuse to add to a store that already has invalid records
    tmp = experiments_dir / f"{TMP_PREFIX}{run_id}-{uuid.uuid4().hex}"
    try:
        (tmp / "artifacts").mkdir(parents=True)
        forecasts_path = tmp / FORECASTS_PATH
        run.forecasts.frame().to_parquet(forecasts_path, index=False)
        record = build_record(run, _sha256_file(forecasts_path))
        validate_record(record, run_id)
        (tmp / RECORD_FILE).write_bytes((canonical_json(record) + "\n").encode("utf-8"))
        if final.exists():
            raise RunStoreError(f"run {run_id!r} already exists; run ids are never reused")
        os.rename(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    try:
        rebuild_index(experiments_dir)
    except BaseException:
        # Do not leave a run on disk that the index does not register: move it aside and
        # remove it. The previous index is untouched (it is only ever replaced atomically).
        discard = experiments_dir / f"{TMP_PREFIX}discard-{run_id}-{uuid.uuid4().hex}"
        os.rename(final, discard)
        shutil.rmtree(discard, ignore_errors=True)
        raise
    return final


# --- Verification ----------------------------------------------------------------------------


@dataclass
class VerifyReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def verify(experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR) -> VerifyReport:
    """Check every record, forecast file and the index. Never raises for store problems."""
    report = VerifyReport()
    if not experiments_dir.is_dir():
        return report
    for entry in sorted(experiments_dir.iterdir()):
        if entry.is_dir() and entry.name.startswith(TMP_PREFIX):
            report.warnings.append(f"{entry.name}: incomplete run left by an interrupted write")
        elif entry.is_file() and TMP_PREFIX in entry.name:
            report.warnings.append(f"{entry.name}: temporary file left by an interrupted write")
    for run_id in run_ids(experiments_dir):
        try:
            record = read_record(experiments_dir, run_id)
            forecasts = experiments_dir / run_id / FORECASTS_PATH
            if not forecasts.is_file():
                report.warnings.append(f"{run_id}: forecast file not available locally")
            elif _sha256_file(forecasts) != record["artifacts"]["forecasts"]["sha256"]:
                report.errors.append(f"{run_id}: forecast file does not match its recorded hash")
        except RunStoreError as exc:
            report.errors.append(str(exc))
        except Exception as exc:  # noqa: BLE001 - report every record; never crash verify
            report.errors.append(f"{run_id}: unexpected error ({type(exc).__name__}: {exc})")
    index = experiments_dir / INDEX_FILE
    if report.errors:
        report.errors.append("index not checked: fix the records first")
        return report
    try:
        expected = index_text(experiments_dir)
    except Exception as exc:  # noqa: BLE001 - verify reports problems instead of raising
        report.errors.append(f"index not checked: {type(exc).__name__}: {exc}")
        return report
    if not index.is_file():
        if run_ids(experiments_dir):
            report.errors.append(f"{INDEX_FILE} is missing")
    elif index.read_bytes().decode("utf-8", errors="replace") != expected:
        report.errors.append(f"{INDEX_FILE} does not match the run records")
    return report


# --- Re-scoring stored runs ------------------------------------------------------------------


def load_run_result(experiments_dir: Path, run_id: str, data: DevelopmentData) -> EvaluationResult:
    """Re-score a stored run from its forecast file through the M2.2 framework.

    The current data must have the recorded snapshot, the rebuilt scope must have the recorded
    hash, and the complete re-scored evaluation record (manifest, scope, overall and per-season
    summaries, infinite-log-loss match ids) must equal the recorded one.
    """
    check_run_id(run_id)
    record = read_record(experiments_dir, run_id)
    path = experiments_dir / run_id / FORECASTS_PATH
    if not path.is_file():
        raise RunStoreError(f"{run_id}: forecast file not available locally; rerun the model")
    if _sha256_file(path) != record["artifacts"]["forecasts"]["sha256"]:
        raise RunStoreError(f"{run_id}: forecast file does not match its recorded hash")
    evaluation = record["evaluation"]
    if evaluation["data_snapshot_sha256"] != data.snapshot_sha256:
        raise RunStoreError(f"{run_id}: the development data has changed since this run")
    table = validate_forecast_table(pd.read_parquet(path))
    if table.run_id != run_id:
        raise RunStoreError(f"{run_id}: forecast file belongs to run {table.run_id!r}")
    scope = build_scope(
        data, evaluation["scope"]["seasons"], match_ids=list(table.frame()["match_id"])
    )
    if scope.scope_sha256 != evaluation["scope"]["scope_sha256"]:
        raise RunStoreError(f"{run_id}: the rebuilt scope does not match the record")
    check_scorable(scope, data)
    manifest = manifest_from_record(evaluation["manifest"])
    result = evaluate(align(table, scope, data), data, manifest=manifest)
    rescored = result.to_record()
    differing = sorted(key for key in evaluation if rescored.get(key) != evaluation[key])
    if differing:
        raise RunStoreError(
            f"{run_id}: re-scored evaluation differs from the record in {differing}"
        )
    return result
