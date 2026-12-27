"""Calibration reports of stored 1X2 runs (decisions D-058, D-065).

    experiments/calibration/<run_id>.json    committed: canonical JSON, aggregates only

One report per run, made from its stored forecasts and the validation results through the run
store's `load_run_result`, which re-scores the run first. The definitions are in
`pla.evaluation.calibration`. A report never changes a run and no selection reads one.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from pla.evaluation.calibration import (
    BIN_EDGES,
    OUTCOME_NAMES,
    binomial_range,
    calibration_settings,
    reliability,
)
from pla.evaluation.data import DevelopmentData
from pla.evaluation.forecasts import PROBABILITY_COLUMNS, validate_forecast_table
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
    CALIBRATION_DIR,
    DEFAULT_EXPERIMENTS_DIR,
    FORECASTS_PATH,
    RECORD_FILE,
    RunStoreError,
    VerifyReport,
    check_run_id,
    load_run_result,
    read_record,
)

CALIBRATION_FORMAT = "pla.calibration.report/1"
_SUMMARY = {"count", "observed_count", "mean_forecast", "observed_frequency", "bins"}
_ROW = {
    "lower",
    "upper",
    "count",
    "observed_count",
    "mean_forecast",
    "observed_frequency",
}
_RANGE = {"consistent_from", "consistent_to", "within"}
_KEYS = {
    "record_format",
    "run",
    "scope",
    "data_snapshot_sha256",
    "settings",
    "by_outcome",
    "all_outcomes",
    *CREATION_KEYS,
}


def _run_identity(experiments_dir: Path, run_id: str) -> tuple[dict, dict]:
    """The run a report describes, and the scope and data that report must have."""
    stored = read_record(experiments_dir, run_id)
    evaluation, manifest = stored["evaluation"], stored["evaluation"]["manifest"]
    return {
        "run_id": run_id,
        **{k: manifest[k] for k in ("model_id", "model_version", "config_sha256")},
        "record_sha256": sha256((experiments_dir / run_id / RECORD_FILE).read_bytes()),
        "forecasts_sha256": stored["artifacts"]["forecasts"]["sha256"],
    }, {
        "scope": evaluation["scope"],
        "data_snapshot_sha256": evaluation["data_snapshot_sha256"],
    }


def build_calibration(
    experiments_dir: Path,
    run_id: str,
    data: DevelopmentData,
    *,
    git_commit: str | None = None,
    git_dirty: bool | None = None,
    created_at_utc: str | None = None,
) -> dict:
    """The validated report for one stored run. Nothing is written."""
    result = load_run_result(experiments_dir, run_id, data)
    table = validate_forecast_table(pd.read_parquet(experiments_dir / run_id / FORECASTS_PATH))
    outcomes = result.per_match().set_index("match_id")["outcome"]
    frame = table.frame().sort_values("match_id")
    run, shared = _run_identity(experiments_dir, run_id)
    record = {
        "record_format": CALIBRATION_FORMAT,
        "run": run,
        **shared,
        "settings": calibration_settings(),
        **reliability(
            frame[list(PROBABILITY_COLUMNS)].to_numpy(),
            outcomes.loc[frame["match_id"]].to_numpy(),
        ),
        **creation_facts(git_commit, git_dirty, created_at_utc),
    }
    record["content_sha256"] = content_sha256(record)
    validate_calibration(record, run_id)
    return record


def _check_table(table: object, n: int, where: str, *, with_range: bool) -> None:
    keys(table, _SUMMARY, where)
    rows = table["bins"]
    require(isinstance(rows, list) and len(rows) == len(BIN_EDGES) - 1, f"{where}: bins")
    for row, lower, upper in zip(rows, BIN_EDGES, BIN_EDGES[1:], strict=False):
        keys(row, _ROW | (_RANGE if with_range else set()), f"{where} bin")
        count, observed, mean = row["count"], row["observed_count"], row["mean_forecast"]
        require((row["lower"], row["upper"]) == (lower, upper), f"{where}: bin boundaries")
        require(
            type(count) is int and type(observed) is int and 0 <= observed <= count,
            f"{where}: invalid counts",
        )
        if count == 0:
            values = [v for k, v in row.items() if k not in ("lower", "upper", "count")]
            require(
                observed == 0 and sum(v is not None for v in values) == 1,
                f"{where}: empty bin with values",
            )
            continue
        require(
            is_float(mean)
            and lower - 1e-12 <= mean <= upper + 1e-12
            and row["observed_frequency"] == observed / count,
            f"{where}: the bin's averages do not match its counts and boundaries",
        )
        if with_range:
            low, high = binomial_range(count, min(mean, 1.0))
            require(
                (row["consistent_from"], row["consistent_to"], row["within"])
                == (low, high, low <= observed <= high),
                f"{where}: the consistency range does not follow from the bin",
            )
    total = sum(r["count"] * r["mean_forecast"] for r in rows if r["count"])
    require(
        table["count"] == n == sum(r["count"] for r in rows)
        and table["observed_count"] == sum(r["observed_count"] for r in rows)
        and table["observed_frequency"] == table["observed_count"] / n
        and is_float(table["mean_forecast"])
        and abs(table["mean_forecast"] - total / n) <= 1e-12,
        f"{where}: the totals do not follow from the bins",
    )


def validate_calibration(record: object, run_id: str) -> None:
    """Check the structure and everything that follows from the bins."""
    check_run_id(run_id)
    keys(record, _KEYS, "calibration report")
    require(record["record_format"] == CALIBRATION_FORMAT, "unknown record_format")
    run = keys(
        record["run"],
        {
            "run_id",
            "model_id",
            "model_version",
            "config_sha256",
            "record_sha256",
            "forecasts_sha256",
        },
        "run",
    )
    require(run["run_id"] == run_id, "run_id does not match")
    for key in ("config_sha256", "record_sha256", "forecasts_sha256"):
        require(is_hex(run[key], 64), f"invalid {key}")
    require(is_hex(record["data_snapshot_sha256"], 64), "invalid data_snapshot_sha256")
    check_creation(record, "calibration")
    require(record["settings"] == calibration_settings(), "unknown calibration settings")
    n = keys(record["scope"], {"seasons", "n_matches", "scope_sha256"}, "scope")["n_matches"]
    outcomes = keys(record["by_outcome"], set(OUTCOME_NAMES.values()), "by_outcome")
    for name, table in outcomes.items():
        _check_table(table, n, name, with_range=True)
    _check_table(record["all_outcomes"], 3 * n, "all outcomes", with_range=False)
    require(
        sum(t["observed_count"] for t in outcomes.values()) == n
        and record["all_outcomes"]["observed_count"] == n
        and all(
            pooled["count"] == sum(t["bins"][i]["count"] for t in outcomes.values())
            and pooled["observed_count"]
            == sum(t["bins"][i]["observed_count"] for t in outcomes.values())
            for i, pooled in enumerate(record["all_outcomes"]["bins"])
        ),
        "the pooled table does not follow from the three outcomes",
    )
    require(record["content_sha256"] == content_sha256(record), "content_sha256 does not match")


def _path(experiments_dir: Path, run_id: str) -> Path:
    return experiments_dir / CALIBRATION_DIR / f"{check_run_id(run_id)}.json"


def write_calibration(record: dict, experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR) -> Path:
    run_id = record["run"]["run_id"]
    validate_calibration(record, run_id)
    final = _path(experiments_dir, run_id)
    return write_new(record, final, experiments_dir, f"calibration report {run_id!r}")


def read_calibration(experiments_dir: Path, run_id: str) -> dict:
    return read_canonical(
        _path(experiments_dir, run_id),
        f"calibration {run_id}",
        lambda record: validate_calibration(record, run_id),
    )


def recheck_calibration(experiments_dir: Path, run_id: str, data: DevelopmentData) -> dict:
    """Rebuild a saved report from the run's forecasts and the data; return it if it agrees."""
    record = read_calibration(experiments_dir, run_id)
    fresh = build_calibration(experiments_dir, run_id, data)
    differing = sorted(k for k in record if k not in CREATION_KEYS and record[k] != fresh[k])
    require(not differing, f"calibration {run_id}: recalculated values differ in {differing}")
    return record


def verify_calibrations(experiments_dir: Path = DEFAULT_EXPERIMENTS_DIR) -> VerifyReport:
    """Check every report against the run it names. Never raises for store problems."""
    report = VerifyReport()
    directory = experiments_dir / CALIBRATION_DIR
    if not directory.exists():
        return report
    if not directory.is_dir():
        report.errors.append(f"{CALIBRATION_DIR}: must be a directory")
        return report
    for entry in sorted(directory.iterdir()):
        if entry.suffix != ".json" or not entry.is_file():
            report.errors.append(f"{CALIBRATION_DIR}/{entry.name}: unexpected entry")
            continue
        try:
            record = read_calibration(experiments_dir, entry.stem)
            run, shared = _run_identity(experiments_dir, entry.stem)
            for key, value in {"run": run, **shared}.items():
                require(
                    record[key] == value,
                    f"calibration {entry.stem}: {key} differs from the run record",
                )
        except RunStoreError as exc:
            report.errors.append(str(exc))
        except Exception as exc:  # noqa: BLE001 - report every record; never crash verify
            report.errors.append(
                f"calibration {entry.stem}: unexpected error ({type(exc).__name__}: {exc})"
            )
    return report
