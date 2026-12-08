"""Per-season result files (decision D-036).

`pla validate` publishes, next to the combined `match_result.parquet` (kept for M2.2), one file per
season:

    data/processed/match_result_by_season/<season>.parquet   results of that season only
    data/processed/match_result_by_season/manifest.json      seasons, row counts, file hashes,
                                                             and the hash of match.parquet

so that M2.3 experiments can read the results of permitted seasons without opening any file that
holds selection-holdout or final-test results. Publishing reads every result, exactly as
`pla validate` always has: this is data preparation, not experiment access.

Publication: files are written into a temporary directory, read back and checked (complete, no
duplicates, every row in its own season's file), then moved into place. With no existing set this
is one directory rename. With an existing set it is two renames (existing directory to a backup,
then the new directory into place) and the backup is then deleted, so it is not a single atomic
replacement: between the two renames `match_result_by_season/` briefly does not exist. An
ordinary exception is rolled back (temporary directory removed, previous set restored). A process
or machine crash between the two renames is not covered and can leave no published set, with the
backup left as a hidden `.old-` directory, until `pla validate` is run again; readers then fail
safely with a missing-manifest error. This is accepted for the single-user workflow.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
from pathlib import Path

import pandas as pd

BY_SEASON_DIR = "match_result_by_season"
MANIFEST_FILE = "manifest.json"
MANIFEST_FORMAT = "pla.results-by-season/1"
_SEASON = re.compile(r"\d{4}-\d{2}")


class PartitionError(ValueError):
    """Per-season result files cannot be published or are inconsistent."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def season_file(directory: Path, season: str) -> Path:
    """The path of one season's result file (season labels are checked, never taken raw)."""
    if not isinstance(season, str) or not _SEASON.fullmatch(season):
        raise PartitionError(f"invalid season label {season!r}")
    return directory / f"{season}.parquet"


def _seasons_of(results: pd.DataFrame, matches: pd.DataFrame) -> pd.Series:
    if matches["match_id"].duplicated().any():
        raise PartitionError("duplicate match_id in the match table")
    duplicates = results.loc[results["match_id"].duplicated(), "match_id"]
    if not duplicates.empty:
        raise PartitionError(f"duplicate result rows: {sorted(set(duplicates))[:5]}")
    season_of = matches.set_index("match_id")["season"]
    orphans = sorted(set(results["match_id"]) - set(season_of.index))
    if orphans:
        raise PartitionError(f"result rows without a match: {orphans[:5]}")
    return results["match_id"].map(season_of)


def _check_written(directory: Path, results: pd.DataFrame, matches: pd.DataFrame, entries: dict):
    """Read the written files back and check they partition `results` exactly by season."""
    season_of = matches.set_index("match_id")["season"]
    seen: list[str] = []
    for season, entry in entries.items():
        part = pd.read_parquet(season_file(directory, season))
        if list(part.columns) != list(results.columns):
            raise PartitionError(f"{season}: columns differ from the combined result table")
        if len(part) != entry["rows"]:
            raise PartitionError(f"{season}: row count changed while writing")
        wrong = sorted(m for m in part["match_id"] if season_of[m] != season)
        if wrong:
            raise PartitionError(f"{season}: rows from other seasons: {wrong[:5]}")
        seen.extend(part["match_id"])
    if len(seen) != len(set(seen)) or set(seen) != set(results["match_id"]):
        raise PartitionError("per-season files do not contain every result exactly once")


def publish_results_by_season(
    results: pd.DataFrame, matches: pd.DataFrame, processed: Path
) -> Path:
    """Publish one result file per season, plus a manifest. Returns the directory.

    Exceptions are rolled back; see the module docstring for the two-rename replacement and its
    crash window.

    `matches` is the published match table; `processed/match.parquet` must already be written,
    because the manifest records its hash so that a later reader can detect a mismatch. Every
    season in `matches` gets a file, empty if it has no results.
    """
    seasons = _seasons_of(results, matches)
    match_path = processed / "match.parquet"
    if not match_path.is_file():
        raise PartitionError(f"{match_path} must be published before the per-season results")
    final = processed / BY_SEASON_DIR
    tmp = processed / f".tmp-{BY_SEASON_DIR}-{uuid.uuid4().hex}"
    old = processed / f".old-{BY_SEASON_DIR}-{uuid.uuid4().hex}"
    moved_old = False
    try:
        tmp.mkdir(parents=True)
        entries = {}
        for season in sorted(set(matches["season"])):
            path = season_file(tmp, season)
            part = results.loc[seasons == season].sort_values("match_id").reset_index(drop=True)
            part.to_parquet(path, index=False)
            entries[season] = {"file": path.name, "rows": len(part), "sha256": sha256_file(path)}
        _check_written(tmp, results, matches, entries)
        manifest = {
            "format": MANIFEST_FORMAT,
            "columns": list(results.columns),
            "match_table_sha256": sha256_file(match_path),
            "seasons": entries,
        }
        (tmp / MANIFEST_FILE).write_bytes(
            (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")
        )
        if final.exists():
            os.rename(final, old)
            moved_old = True
        os.rename(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        if moved_old and not final.exists():
            os.rename(old, final)
            moved_old = False
        raise
    if moved_old:
        shutil.rmtree(old, ignore_errors=True)
    return final


def read_manifest(directory: Path) -> dict:
    """Read and check the structure of a per-season manifest (no result file is opened)."""
    path = directory / MANIFEST_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found; per-season results have not been published (`pla validate`)"
        )
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PartitionError(f"{path} is not valid JSON ({exc})") from None
    ok = (
        isinstance(manifest, dict)
        and manifest.get("format") == MANIFEST_FORMAT
        and isinstance(manifest.get("columns"), list)
        and isinstance(manifest.get("match_table_sha256"), str)
        and isinstance(manifest.get("seasons"), dict)
        and all(
            isinstance(e, dict)
            and _SEASON.fullmatch(str(s))
            and e.get("file") == f"{s}.parquet"
            and type(e.get("rows")) is int
            and e["rows"] >= 0
            and isinstance(e.get("sha256"), str)
            for s, e in manifest["seasons"].items()
        )
    )
    if not ok:
        raise PartitionError(f"{path} does not have the expected structure")
    return manifest
