"""Run records for over/under 2.5 (decisions D-058, D-064), apart from the 1X2 runs.

    experiments/over_under_2_5/<run_id>/run.json                      committed, aggregates only
    experiments/over_under_2_5/<run_id>/artifacts/forecasts.parquet   git-ignored: both
                                                                      probabilities, no outcomes

Run ids start with `ou25-`, the format is `pla.over_under_2_5.run/1`, and the runs are not in
`experiments/index.csv`. 1X2 selection and comparison read only 1X2 run records, and the two
formats and tables reject each other. A run of a season-ahead source must name the 1X2 selection
its schedule came from. Writes are atomic, and ids are never reused.
"""

from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path

import pandas as pd

from pla.evaluation.data import DevelopmentData, build_scope
from pla.evaluation.errors import EvaluationInputError
from pla.evaluation.over_under import (
    DRIVER_VERSION,
    OVER_UNDER_METRICS_VERSION,
    PRODUCT,
    OverUnderResult,
    evaluate_over_under,
    over_under_content_sha256,
    validate_over_under_table,
)
from pla.evaluation.periods import VALIDATION, season_role
from pla.evaluation.provenance import canonical_json
from pla.experiments.records import (
    content_sha256,
    is_float,
    is_hex,
    keys,
    read_canonical,
    require,
    sha256,
)
from pla.experiments.selections import (
    SEASON_AHEAD_MODELS,
    read_selection,
    schedule_config,
    selection_family,
)
from pla.experiments.store import (
    DEFAULT_EXPERIMENTS_DIR,
    FORECASTS_PATH,
    OVER_UNDER_DIR,
    RECORD_FILE,
    TMP_PREFIX,
    RunStoreError,
    VerifyReport,
    check_run_id,
    manifest_from_record,
)
from pla.models.over_under import PREFIX, over_under_model_from_record

OVER_UNDER_FORMAT = "pla.over_under_2_5.run/1"
_KEYS = {
    "record_format",
    "product",
    "run_id",
    "manifest",
    "scope",
    "metrics_version",
    "overall",
    "by_season",
    "walk_forward",
    "artifacts",
    "content_sha256",
}
_SUMMARY_KEYS = {
    "n",
    "n_over",
    "log_loss",
    "brier",
    "accuracy",
    "mean_p_over",
    "observed_over_frequency",
    "metrics_version",
}


def check_over_under_id(run_id: object) -> str:
    check_run_id(run_id)
    if not run_id.startswith(PREFIX):
        raise RunStoreError(f"invalid over/under run id {run_id!r}: it must start with {PREFIX!r}")
    return run_id


def _directory(experiments_dir: Path, run_id: str) -> Path:
    return experiments_dir / OVER_UNDER_DIR / check_over_under_id(run_id)


# --- Records ---------------------------------------------------------------------------------


def _record(result: OverUnderResult, forecasts_sha256: str) -> dict:
    record = {
        "record_format": OVER_UNDER_FORMAT,
        "product": PRODUCT,
        "run_id": result.table.run_id,
        "manifest": result.manifest.to_dict(),
        "scope": {
            "seasons": list(result.scope.seasons),
            "n_matches": len(result.scope.match_ids),
            "scope_sha256": result.scope.scope_sha256,
        },
        "metrics_version": OVER_UNDER_METRICS_VERSION,
        "overall": result.overall,
        "by_season": result.by_season,
        "walk_forward": result.walk_forward(),
        "artifacts": {
            "forecasts": {
                "path": FORECASTS_PATH,
                "sha256": forecasts_sha256,
                "content_sha256": over_under_content_sha256(result.table),
                "rows": len(result.table),
            }
        },
    }
    record["content_sha256"] = content_sha256(record)
    return record


def _check_summary(summary: object, where: str) -> None:
    keys(summary, _SUMMARY_KEYS, where)
    n, over = summary["n"], summary["n_over"]
    require(type(n) is int and type(over) is int and 0 <= over <= n and n > 0, f"{where}: counts")
    require(
        all(is_float(summary[k]) and summary[k] >= 0 for k in ("log_loss", "brier"))
        and all(
            is_float(summary[k]) and 0 <= summary[k] <= 1
            for k in ("brier", "accuracy", "mean_p_over")
        )
        and summary["observed_over_frequency"] == over / n
        and summary["metrics_version"] == OVER_UNDER_METRICS_VERSION,
        f"{where}: invalid scores",
    )


def validate_over_under_record(record: object, run_id: str) -> None:
    check_over_under_id(run_id)
    keys(record, _KEYS, "over/under record")
    require(record["record_format"] == OVER_UNDER_FORMAT, "unknown record_format")
    require(record["product"] == PRODUCT, "not an over/under 2.5 record")
    manifest = manifest_from_record(record["manifest"])
    require(record["run_id"] == manifest.run_id == run_id, "run_id does not match")
    require(
        record["metrics_version"] == manifest.metrics_version == OVER_UNDER_METRICS_VERSION,
        "not over/under metrics",
    )
    config = keys(manifest.config, {"product", "data", "model", "walk_forward"}, "configuration")
    require(config["product"] == PRODUCT, "the configuration is for another product")
    model = over_under_model_from_record(manifest.model_id, config["model"])
    require(model.model_version == manifest.model_version, "unknown model_version")
    scope = keys(record["scope"], {"seasons", "n_matches", "scope_sha256"}, "scope")
    seasons = scope["seasons"]
    require(
        isinstance(seasons, list)
        and bool(seasons)
        and seasons == sorted(set(seasons))
        and all(season_role(s) == VALIDATION for s in seasons)
        and is_hex(scope["scope_sha256"], 64),
        "records may only cover validation seasons",
    )
    _check_summary(record["overall"], "overall")
    require(
        isinstance(record["by_season"], dict) and sorted(record["by_season"]) == seasons,
        "by_season must have one entry per scope season",
    )
    for season, summary in record["by_season"].items():
        _check_summary(summary, season)
    for key in ("n", "n_over"):
        require(
            sum(s[key] for s in record["by_season"].values()) == record["overall"][key],
            f"per-season {key} does not add up",
        )
    for key in ("log_loss", "brier", "accuracy", "mean_p_over"):
        total = sum(s["n"] * s[key] for s in record["by_season"].values())
        require(
            abs(total / scope["n_matches"] - record["overall"][key]) <= 1e-12,
            f"overall {key} does not follow from the seasons",
        )
    driver = keys(
        record["walk_forward"],
        {"driver_version", "cutoff_rule", "batching", "n_dates", "first_date", "last_date"},
        "walk_forward",
    )
    require(
        driver["driver_version"] == DRIVER_VERSION
        and config["walk_forward"].items() <= driver.items(),
        "unknown driver settings",
    )
    artifact = keys(
        keys(record["artifacts"], {"forecasts"}, "artifacts")["forecasts"],
        {"path", "sha256", "content_sha256", "rows"},
        "forecast artifact",
    )
    require(
        artifact["path"] == FORECASTS_PATH
        and is_hex(artifact["sha256"], 64)
        and is_hex(artifact["content_sha256"], 64)
        and artifact["rows"] == scope["n_matches"] == record["overall"]["n"],
        "the forecast file does not match the scope",
    )
    require(record["content_sha256"] == content_sha256(record), "content_sha256 does not match")


def read_over_under_record(experiments_dir: Path, run_id: str) -> dict:
    return read_canonical(
        _directory(experiments_dir, run_id) / RECORD_FILE,
        f"over/under {run_id}",
        lambda record: validate_over_under_record(record, run_id),
    )


def over_under_run_ids(experiments_dir: Path) -> list[str]:
    directory = experiments_dir / OVER_UNDER_DIR
    if not directory.is_dir():
        return []
    return sorted(p.name for p in directory.iterdir())


def _check_selection(experiments_dir: Path, record: dict) -> None:
    """A season-ahead source must use exactly the schedule of the 1X2 selection it names."""
    source = record["manifest"]["config"]["model"].get("source")
    if source is None or source["model_id"] not in SEASON_AHEAD_MODELS:
        return
    reference = source["config"].get("selection")
    require(isinstance(reference, dict), "names no selection record")
    selection = read_selection(experiments_dir, reference["selection_id"])
    family = selection_family(selection)
    require(
        source["model_id"] == family.adaptive.model_id
        and source["config"] == family.adaptive.from_config(schedule_config(selection)).config(),
        f"does not use the schedule and content hash of selection {reference['selection_id']}",
    )
    require(
        selection["data_snapshot_sha256"] == record["manifest"]["data_snapshot_sha256"]
        and selection["scope"]["scope_sha256"] == record["scope"]["scope_sha256"],
        "the selection was made for another scope or data snapshot",
    )


def write_over_under_run(
    result: OverUnderResult, experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR
) -> Path:
    """Save a completed run in one step. An existing id is refused."""
    if not isinstance(result, OverUnderResult):
        raise TypeError("result must be an OverUnderResult")
    run_id = result.table.run_id
    final = _directory(experiments_dir, run_id)
    if final.exists():
        raise RunStoreError(f"over/under run {run_id!r} already exists; ids are never reused")
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = experiments_dir / f"{TMP_PREFIX}{run_id}-{uuid.uuid4().hex}"
    try:
        path = tmp / FORECASTS_PATH
        path.parent.mkdir(parents=True)
        result.table.frame().to_parquet(path, index=False)
        record = _record(result, sha256(path.read_bytes()))
        validate_over_under_record(record, run_id)
        _check_selection(experiments_dir, record)
        (tmp / RECORD_FILE).write_bytes((canonical_json(record) + "\n").encode("utf-8"))
        os.rename(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return final


# --- Re-scoring and verification -------------------------------------------------------------


def _table(experiments_dir: Path, record: dict):
    run_id, artifact = record["run_id"], record["artifacts"]["forecasts"]
    path = _directory(experiments_dir, run_id) / FORECASTS_PATH
    if not path.is_file():
        return None
    require(sha256(path.read_bytes()) == artifact["sha256"], "forecast file does not match")
    table = validate_over_under_table(pd.read_parquet(path))
    require(table.run_id == run_id, f"forecast file belongs to {table.run_id!r}")
    require(
        over_under_content_sha256(table) == artifact["content_sha256"],
        "forecast content_sha256 does not match",
    )
    return table


def load_over_under_result(
    experiments_dir: Path, run_id: str, data: DevelopmentData
) -> OverUnderResult:
    """Re-score a stored run; the complete recalculated record must equal the stored one."""
    record = read_over_under_record(experiments_dir, run_id)
    table = _table(experiments_dir, record)
    require(table is not None, f"over/under {run_id}: forecast file not available locally")
    require(
        record["manifest"]["data_snapshot_sha256"] == data.snapshot_sha256,
        f"over/under {run_id}: the development data has changed since this run",
    )
    scope = build_scope(data, record["scope"]["seasons"], match_ids=list(table.frame()["match_id"]))
    manifest = manifest_from_record(record["manifest"])
    result = evaluate_over_under(table, scope, data, manifest)
    fresh = _record(result, record["artifacts"]["forecasts"]["sha256"])
    differing = sorted(k for k in record if record[k] != fresh[k] and k != "content_sha256")
    require(not differing, f"over/under {run_id}: re-scored values differ in {differing}")
    return result


def verify_over_under(experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR) -> VerifyReport:
    """Check every over/under run. Never raises for store problems."""
    report = VerifyReport()
    directory = experiments_dir / OVER_UNDER_DIR
    if directory.exists() and not directory.is_dir():
        report.errors.append(f"{OVER_UNDER_DIR}: must be a directory")
    for run_id in over_under_run_ids(experiments_dir):
        where = f"over/under {run_id}"
        try:
            record = read_over_under_record(experiments_dir, run_id)
            _check_selection(experiments_dir, record)
            if _table(experiments_dir, record) is None:
                report.warnings.append(f"{where}: forecast file not available locally")
        except (RunStoreError, EvaluationInputError) as exc:
            text = str(exc)
            report.errors.append(text if text.startswith(where) else f"{where}: {text}")
        except Exception as exc:  # noqa: BLE001 - report every record; never crash verify
            report.errors.append(f"{where}: unexpected error ({type(exc).__name__}: {exc})")
    return report
