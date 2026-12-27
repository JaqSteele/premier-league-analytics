"""Saved comparisons of two stored runs, with intervals (decisions D-042, D-043, D-046).

    experiments/comparisons/<comparison_id>.json    committed: canonical JSON, aggregates only

A record names both runs with the hashes of their records and forecasts, the scope, the metric
definitions, the aggregate differences, the interval settings and results, a descriptive
autocorrelation and, for the primary comparison only, the conclusion. It contains no scores and no per-match rows.

Integrity is checked at three levels:

1. `read_comparison`: structure, canonical form, content hash, and everything that can be
   recalculated from the record itself (the t interval, the roles, the conclusion, the totals);
2. `verify_comparisons`: also that the differences follow from the committed run records;
3. `recheck_comparison`: recalculates the whole record, bootstrap included, from the runs' local
   forecast files and the validation data.

The content hash detects accidental changes. It is not a signature: someone who edits a record
can also recalculate its hash, so altered bootstrap limits or autocorrelations are found only at
level 3 or in Git.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import platform
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

import pla
from pla.evaluation.compare import METRIC_ROLES, compare
from pla.evaluation.data import DevelopmentData, build_scope
from pla.evaluation.errors import EvaluationInputError
from pla.evaluation.forecasts import forecast_content_sha256, validate_forecast_table
from pla.evaluation.metrics import METRICS_VERSION
from pla.evaluation.periods import VALIDATION_SEASONS
from pla.evaluation.provenance import canonical_json
from pla.evaluation.uncertainty import (
    CONDITION,
    LAGS,
    autocorrelation_settings,
    classify,
    comparison_autocorrelation,
    comparison_intervals,
    interval_settings,
    season_t_interval,
)
from pla.experiments.store import (
    COMPARISONS_DIR,
    DEFAULT_EXPERIMENTS_DIR,
    FORECASTS_PATH,
    RECORD_FILE,
    TMP_PREFIX,
    RunStoreError,
    VerifyReport,
    check_run_id,
    load_run_result,
    read_record,
)

COMPARISON_FORMAT = "pla.comparison.record/1"
DIFFERENCE = "run_a - run_b"
ESTIMAND = "unweighted mean of the ten validation-season mean log-loss differences"

PRIMARY = "primary"
SECONDARY = "secondary"
CONTEXT = "context"
HEADLINE_MODEL = "elo-season-ahead"  # D-045
_ROLES = {(HEADLINE_MODEL, "base-rate"): PRIMARY, (HEADLINE_MODEL, "uniform"): SECONDARY}

_KEYS = {
    "record_format",
    "comparison_id",
    "created_at_utc",
    "git_commit",
    "git_dirty",
    "environment",
    "role",
    "difference",
    "run_a",
    "run_b",
    "scope",
    "data_snapshot_sha256",
    "metrics_version",
    "metrics",
    "intervals",
    "autocorrelation",
    "conclusion",
    "content_sha256",
}
_RUN_KEYS = {
    "run_id",
    "model_id",
    "model_version",
    "config_sha256",
    "git_commit",
    "git_dirty",
    "record_sha256",
    "forecasts_sha256",
    "forecast_content_sha256",
}
_ENVIRONMENT_KEYS = {"pla_version", "python_version", "numpy_version", "pandas_version"}
# Facts about when and where a record was made; everything else can be recalculated.
_CREATION_KEYS = {"created_at_utc", "git_commit", "git_dirty", "environment", "content_sha256"}
_TOLERANCE = 1e-12


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content_sha256(record: dict) -> str:
    """SHA-256 of the record's canonical JSON without its own `content_sha256` field."""
    body = {key: value for key, value in record.items() if key != "content_sha256"}
    return _sha256(canonical_json(body).encode("utf-8"))


def comparison_role(model_a: str, model_b: str) -> str:
    """The role D-042 gives this pair of models. It is never chosen by the caller."""
    return _ROLES.get((model_a, model_b), CONTEXT)


# --- Building --------------------------------------------------------------------------------


def _run_identity(experiments_dir: Path, run_id: str) -> dict:
    record = read_record(experiments_dir, run_id)
    manifest = record["evaluation"]["manifest"]
    table = validate_forecast_table(pd.read_parquet(experiments_dir / run_id / FORECASTS_PATH))
    return {
        "run_id": run_id,
        "model_id": manifest["model_id"],
        "model_version": manifest["model_version"],
        "config_sha256": manifest["config_sha256"],
        "git_commit": manifest["git_commit"],
        "git_dirty": manifest["git_dirty"],
        "record_sha256": _sha256((experiments_dir / run_id / RECORD_FILE).read_bytes()),
        "forecasts_sha256": record["artifacts"]["forecasts"]["sha256"],
        "forecast_content_sha256": forecast_content_sha256(table),
    }


def _conclusion(
    role: str, season_t: dict | None, bootstrap: dict | None, runs: dict
) -> dict | None:
    """D-042's conclusion. The bootstrap is reported beside it and never changes it."""
    if role != PRIMARY:
        return None
    if season_t is None:
        return {
            "result": "not comparable",
            "sensitivity_result": None,
            "sensitivity_agrees": None,
            "statement": f"{runs['run_a']} and {runs['run_b']} cannot be compared on log loss: "
            "at least one has an infinite log loss",
        }
    result = classify(season_t["lower"], season_t["upper"])
    sensitivity = classify(bootstrap["lower"], bootstrap["upper"])
    comparison = f"{runs['run_a']} compared with {runs['run_b']} on log loss: {result}"
    return {
        "result": result,
        "sensitivity_result": sensitivity,
        "sensitivity_agrees": result == sensitivity,
        "statement": f"{CONDITION}, {comparison}",
    }


def _intervals(season_t: dict | None, bootstrap: dict | None) -> dict:
    settings = interval_settings()
    return {
        "metric": "log_loss",
        "estimand": ESTIMAND,
        "status": "available" if season_t is not None else "not_comparable",
        "season_t": {"settings": settings["season_t"], "result": season_t},
        "block_bootstrap": {
            "settings": settings["block_bootstrap"],
            "result": bootstrap,
        },
    }


def _derived(
    experiments_dir: Path, comparison_id: str, run_a: str, run_b: str, data: DevelopmentData
) -> dict:
    """Every part of a record that follows from the runs and the data."""
    check_run_id(comparison_id)
    result_a = load_run_result(experiments_dir, run_a, data)
    result_b = load_run_result(experiments_dir, run_b, data)
    scope = build_scope(data, list(VALIDATION_SEASONS))
    for result in (result_a, result_b):
        if result.scope.scope_sha256 != scope.scope_sha256:
            raise RunStoreError(
                f"{result.run_id}: a saved comparison must cover every match of the ten "
                "validation seasons"
            )
    comparison = compare(result_a, result_b)
    lags = comparison_autocorrelation(comparison)
    intervals = comparison_intervals(comparison)
    season_t = None if intervals is None else intervals.season_t.to_dict()
    bootstrap = None if intervals is None else intervals.block_bootstrap.to_dict()
    identity_a = _run_identity(experiments_dir, run_a)
    identity_b = _run_identity(experiments_dir, run_b)
    role = comparison_role(identity_a["model_id"], identity_b["model_id"])
    names = {"run_a": run_a, "run_b": run_b}
    return {
        "record_format": COMPARISON_FORMAT,
        "comparison_id": comparison_id,
        "role": role,
        "difference": DIFFERENCE,
        "run_a": identity_a,
        "run_b": identity_b,
        "scope": {
            "seasons": list(scope.seasons),
            "matches_by_season": {s: v["n"] for s, v in result_a.by_season.items()},
            "n_matches": len(scope.match_ids),
            "scope_sha256": scope.scope_sha256,
        },
        "data_snapshot_sha256": data.snapshot_sha256,
        "metrics_version": result_a.metrics_version,
        "metrics": {m.metric: m.to_dict() for m in comparison.metrics},
        "intervals": _intervals(season_t, bootstrap),
        "autocorrelation": {
            "settings": autocorrelation_settings(),
            "result": None if lags is None else [v.to_dict() for v in lags],
        },
        "conclusion": _conclusion(role, season_t, bootstrap, names),
    }


def build_comparison(
    experiments_dir: Path,
    comparison_id: str,
    run_a: str,
    run_b: str,
    data: DevelopmentData,
    *,
    git_commit: str | None = None,
    git_dirty: bool | None = None,
    created_at_utc: str | None = None,
) -> dict:
    """The complete, validated record of run A minus run B. Nothing is written."""
    record = _derived(experiments_dir, comparison_id, run_a, run_b, data)
    record |= {
        "created_at_utc": created_at_utc or dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "environment": {
            "pla_version": pla.__version__,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
        },
    }
    record["content_sha256"] = content_sha256(record)
    validate_comparison(record, comparison_id)
    return record


def write_comparison(record: dict, experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR) -> Path:
    """Save a record in one step. An existing comparison id is refused, never overwritten."""
    comparison_id = check_run_id(record.get("comparison_id") if isinstance(record, dict) else None)
    validate_comparison(record, comparison_id)
    directory = experiments_dir / COMPARISONS_DIR
    final = directory / f"{comparison_id}.json"
    if final.exists():
        raise RunStoreError(f"comparison {comparison_id!r} already exists; ids are never reused")
    directory.mkdir(parents=True, exist_ok=True)
    # Written beside the run directories, where interrupted writes are ignored by Git and
    # reported by `verify`, then moved into place.
    tmp = experiments_dir / f"{TMP_PREFIX}{comparison_id}-{uuid.uuid4().hex}"
    try:
        tmp.write_bytes((canonical_json(record) + "\n").encode("utf-8"))
        if final.exists():
            raise RunStoreError(
                f"comparison {comparison_id!r} already exists; ids are never reused"
            )
        os.rename(tmp, final)
    finally:
        tmp.unlink(missing_ok=True)
    return final


# --- Validation ------------------------------------------------------------------------------


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RunStoreError(message)


def _keys(value: object, keys: set[str], where: str) -> dict:
    _require(isinstance(value, dict) and set(value) == keys, f"unexpected {where} keys")
    return value


def _is_hex(value: object, length: int) -> bool:
    return (
        isinstance(value, str) and len(value) == length and not set(value) - set("0123456789abcdef")
    )


def _is_float(value: object) -> bool:
    return type(value) is float and math.isfinite(value)


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= _TOLERANCE


def _check_git(record: dict, where: str) -> None:
    commit, dirty = record["git_commit"], record["git_dirty"]
    _require(commit is None or _is_hex(commit, 40), f"{where}: invalid git_commit")
    _require(dirty is None or type(dirty) is bool, f"{where}: invalid git_dirty")


def _check_run(run: object, where: str) -> None:
    _keys(run, _RUN_KEYS, where)
    check_run_id(run["run_id"])
    for key in ("model_id", "model_version"):
        _require(isinstance(run[key], str) and run[key] != "", f"{where}: invalid {key}")
    for key in ("config_sha256", "record_sha256", "forecasts_sha256", "forecast_content_sha256"):
        _require(_is_hex(run[key], 64), f"{where}: invalid {key}")
    _check_git(run, where)


def _check_scope(scope: object) -> None:
    _keys(scope, {"seasons", "matches_by_season", "n_matches", "scope_sha256"}, "scope")
    seasons = list(VALIDATION_SEASONS)
    _require(scope["seasons"] == seasons, "a comparison must cover the ten validation seasons")
    counts = scope["matches_by_season"]
    _require(
        isinstance(counts, dict)
        and sorted(counts) == seasons
        and all(type(n) is int and n > 0 for n in counts.values()),
        "matches_by_season must have a positive count for each season",
    )
    _require(
        type(scope["n_matches"]) is int and scope["n_matches"] == sum(counts.values()),
        "matches_by_season does not add up to n_matches",
    )
    _require(_is_hex(scope["scope_sha256"], 64), "invalid scope_sha256")


def _check_metrics(metrics: object, scope: dict, runs: list[str]) -> None:
    names = [name for name, _, _ in METRIC_ROLES]
    _keys(metrics, set(names), "metrics")
    for name, role, better_when in METRIC_ROLES:
        m = metrics[name]
        _keys(
            m,
            {
                "metric",
                "role",
                "better_when",
                "status",
                "n",
                "mean_difference",
                "by_season",
                "infinite_counts",
                "infinite_match_ids",
            },
            name,
        )
        _require(
            (m["metric"], m["role"], m["better_when"], m["n"])
            == (name, role, better_when, scope["n_matches"]),
            f"{name}: definition or match count does not match",
        )
        counts, ids = m["infinite_counts"], m["infinite_match_ids"]
        if name == "log_loss":
            _require(
                isinstance(counts, dict)
                and isinstance(ids, dict)
                and set(counts) == set(ids) == set(runs)
                and all(isinstance(ids[r], list) and counts[r] == len(ids[r]) for r in runs),
                "log_loss: infinite counts and match ids must cover both runs",
            )
        else:
            _require(counts == {} and ids == {}, f"{name}: unexpected infinite scores")
        infinite = name == "log_loss" and any(counts.values())
        if infinite:
            _require(
                m["status"] == "not_comparable"
                and m["mean_difference"] is None
                and m["by_season"] == {},
                "log_loss: infinite losses must not be compared (D-029)",
            )
            continue
        _require(m["status"] == "comparable", f"{name}: unexpected status")
        by_season = m["by_season"]
        _require(
            isinstance(by_season, dict)
            and sorted(by_season) == scope["seasons"]
            and all(_is_float(v) for v in by_season.values())
            and _is_float(m["mean_difference"]),
            f"{name}: differences must be finite numbers for all ten seasons",
        )
        weighted = math.fsum(by_season[s] * scope["matches_by_season"][s] for s in scope["seasons"])
        _require(
            _close(m["mean_difference"], weighted / scope["n_matches"]),
            f"{name}: the overall difference does not follow from the season differences",
        )


def _check_intervals(record: dict) -> None:
    log_loss = record["metrics"]["log_loss"]
    if log_loss["status"] == "comparable":
        season_t = season_t_interval(log_loss["by_season"]).to_dict()
        try:
            bootstrap = record["intervals"]["block_bootstrap"]["result"]
        except (KeyError, TypeError):
            raise RunStoreError("unexpected intervals") from None
        _keys(bootstrap, {"estimate", "lower", "upper"}, "bootstrap result")
        _require(all(_is_float(v) for v in bootstrap.values()), "bootstrap: invalid number")
        _require(bootstrap["lower"] <= bootstrap["upper"], "bootstrap: limits are reversed")
        _require(
            _close(bootstrap["estimate"], season_t["estimate"]),
            "bootstrap: the estimate differs from the mean of the season differences",
        )
    else:
        season_t = bootstrap = None
    _require(
        record["intervals"] == _intervals(season_t, bootstrap),
        "intervals do not follow from the season differences and the fixed settings",
    )
    names = {side: record[side]["run_id"] for side in ("run_a", "run_b")}
    _require(
        record["conclusion"] == _conclusion(record["role"], season_t, bootstrap, names),
        "the conclusion does not follow from the role and the intervals",
    )


def _check_autocorrelation(record: dict) -> None:
    """Structure only: the values need the forecasts, and nothing else depends on them."""
    described = _keys(record["autocorrelation"], {"settings", "result"}, "autocorrelation")
    _require(described["settings"] == autocorrelation_settings(), "autocorrelation: settings")
    result = described["result"]
    if record["metrics"]["log_loss"]["status"] != "comparable":
        _require(result is None, "autocorrelation: not available without a comparison")
        return
    _require(isinstance(result, list) and len(result) == len(LAGS), "autocorrelation: lags")
    for lag, entry in zip(LAGS, result, strict=True):
        _keys(entry, {"lag", "pairs", "value"}, "autocorrelation lag")
        value, pairs = entry["value"], entry["pairs"]
        _require(entry["lag"] == lag and type(pairs) is int and pairs >= 0, f"lag {lag}: invalid")
        _require(
            value is None or (pairs > 0 and _is_float(value) and abs(value) <= 1 + _TOLERANCE),
            f"lag {lag}: the autocorrelation must be a number from -1 to 1, or null",
        )


def validate_comparison(record: object, comparison_id: str) -> None:
    """Check a record's structure and everything that can be recalculated from the record."""
    check_run_id(comparison_id)
    _keys(record, _KEYS, "comparison record")
    _require(record["record_format"] == COMPARISON_FORMAT, "unknown record_format")
    _require(record["comparison_id"] == comparison_id, "comparison_id does not match")
    _require(record["difference"] == DIFFERENCE, "unknown difference")
    _require(record["metrics_version"] == METRICS_VERSION, "unknown metrics_version")
    _require(_is_hex(record["data_snapshot_sha256"], 64), "invalid data_snapshot_sha256")
    try:
        created = dt.datetime.fromisoformat(record["created_at_utc"])
    except (TypeError, ValueError):
        raise RunStoreError("created_at_utc must be an ISO 8601 timestamp") from None
    _require(created.utcoffset() == dt.timedelta(0), "created_at_utc must be in UTC")
    _check_git(record, "comparison")
    environment = _keys(record["environment"], _ENVIRONMENT_KEYS, "environment")
    _require(all(isinstance(v, str) and v for v in environment.values()), "invalid environment")
    for side in ("run_a", "run_b"):
        _check_run(record[side], side)
    _require(record["run_a"]["run_id"] != record["run_b"]["run_id"], "the runs must differ")
    _require(
        record["role"] == comparison_role(record["run_a"]["model_id"], record["run_b"]["model_id"]),
        "the role does not match the models",
    )
    _check_scope(record["scope"])
    _check_metrics(
        record["metrics"], record["scope"], [record["run_a"]["run_id"], record["run_b"]["run_id"]]
    )
    _check_intervals(record)
    _check_autocorrelation(record)
    _require(record["content_sha256"] == content_sha256(record), "content_sha256 does not match")


def comparison_ids(experiments_dir: Path) -> list[str]:
    """Names of the saved comparisons, sorted."""
    directory = experiments_dir / COMPARISONS_DIR
    if not directory.is_dir():
        return []
    return sorted(p.stem for p in directory.iterdir() if p.suffix == ".json")


def read_comparison(experiments_dir: Path, comparison_id: str) -> dict:
    """Read and validate a saved comparison, which must be in canonical form."""
    check_run_id(comparison_id)
    path = experiments_dir / COMPARISONS_DIR / f"{comparison_id}.json"
    if not path.is_file():
        raise RunStoreError(f"comparison {comparison_id}: record is missing")
    try:
        text = path.read_bytes().decode("utf-8")
        record = json.loads(text)
        validate_comparison(record, comparison_id)
        canonical = canonical_json(record) + "\n"
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RunStoreError(f"comparison {comparison_id}: not valid JSON ({exc})") from None
    except (RunStoreError, EvaluationInputError) as exc:
        raise RunStoreError(f"comparison {comparison_id}: {exc}") from None
    except (TypeError, KeyError, AttributeError, ValueError) as exc:
        raise RunStoreError(
            f"comparison {comparison_id}: malformed record ({type(exc).__name__}: {exc})"
        ) from None
    if text != canonical:
        raise RunStoreError(f"comparison {comparison_id}: record is not in canonical form")
    return record


# --- Checks against the runs -----------------------------------------------------------------


def _check_against_runs(experiments_dir: Path, record: dict) -> None:
    """The run identities, scope and differences must follow from the committed run records."""
    runs = {}
    for side in ("run_a", "run_b"):
        named = record[side]
        stored = read_record(experiments_dir, named["run_id"])
        evaluation, manifest = stored["evaluation"], stored["evaluation"]["manifest"]
        path = experiments_dir / named["run_id"] / RECORD_FILE
        expected = {
            **{k: manifest[k] for k in ("model_id", "model_version", "config_sha256")},
            **{k: manifest[k] for k in ("git_commit", "git_dirty")},
            "record_sha256": _sha256(path.read_bytes()),
            "forecasts_sha256": stored["artifacts"]["forecasts"]["sha256"],
        }
        for key, value in expected.items():
            _require(named[key] == value, f"{side}: {key} differs from the run record")
        counts = {s: v["n"] for s, v in evaluation["by_season"].items()}
        _require(
            record["scope"] == {**evaluation["scope"], "matches_by_season": counts},
            f"{side}: the scope differs from the run record",
        )
        for key in ("data_snapshot_sha256", "metrics_version"):
            _require(evaluation[key] == record[key], f"{side}: {key} differs from the run record")
        _require(
            record["metrics"]["log_loss"]["infinite_match_ids"][named["run_id"]]
            == evaluation["infinite_log_loss_match_ids"],
            f"{side}: infinite log losses differ from the run record",
        )
        runs[side] = evaluation
    a, b = runs["run_a"], runs["run_b"]
    for name, metric in record["metrics"].items():
        if metric["status"] != "comparable":
            continue
        pairs = [(metric["mean_difference"], a["overall"][name], b["overall"][name])]
        pairs += [
            (d, a["by_season"][s][name], b["by_season"][s][name])
            for s, d in metric["by_season"].items()
        ]
        _require(
            all(_close(difference, x - y) for difference, x, y in pairs),
            f"{name}: differences do not follow from the run records",
        )


def verify_comparisons(experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR) -> VerifyReport:
    """Check every saved comparison against the run records. Never raises for store problems."""
    report = VerifyReport()
    directory = experiments_dir / COMPARISONS_DIR
    if directory.exists() and not directory.is_dir():
        report.errors.append(f"{COMPARISONS_DIR}: must be a directory")
    if not directory.is_dir():
        return report
    for entry in sorted(directory.iterdir()):
        if entry.suffix != ".json" or not entry.is_file():
            report.errors.append(f"{COMPARISONS_DIR}/{entry.name}: unexpected entry")
    for comparison_id in comparison_ids(experiments_dir):
        try:
            _check_against_runs(experiments_dir, read_comparison(experiments_dir, comparison_id))
        except RunStoreError as exc:
            text = str(exc)
            named = text.startswith(f"comparison {comparison_id}:")
            report.errors.append(text if named else f"comparison {comparison_id}: {text}")
        except Exception as exc:  # noqa: BLE001 - report every record; never crash verify
            report.errors.append(
                f"comparison {comparison_id}: unexpected error ({type(exc).__name__}: {exc})"
            )
    return report


def _differences(saved: object, fresh: object, path: str = "") -> list[str]:
    """Paths at which two JSON values differ, allowing 1e-12 between floats."""
    if type(saved) is float and type(fresh) is float:
        return [] if _close(saved, fresh) else [path]
    if isinstance(saved, dict) and isinstance(fresh, dict) and set(saved) == set(fresh):
        return [p for k in sorted(saved) for p in _differences(saved[k], fresh[k], f"{path}.{k}")]
    return [] if type(saved) is type(fresh) and saved == fresh else [path]


def recheck_comparison(experiments_dir: Path, comparison_id: str, data: DevelopmentData) -> dict:
    """Recalculate a saved comparison from the forecasts and data; return it if it agrees.

    Everything is recalculated, bootstrap included, except the facts of its creation (time, Git
    state and software versions). Numbers may differ by 1e-12, for other platforms.
    """
    record = read_comparison(experiments_dir, comparison_id)
    fresh = _derived(
        experiments_dir, comparison_id, record["run_a"]["run_id"], record["run_b"]["run_id"], data
    )
    saved = {key: value for key, value in record.items() if key not in _CREATION_KEYS}
    differing = [p.lstrip(".") for p in _differences(saved, fresh)]
    if differing:
        raise RunStoreError(
            f"comparison {comparison_id}: recalculated values differ in {differing[:5]}"
        )
    return record
