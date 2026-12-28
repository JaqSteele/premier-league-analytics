"""Data available to M2.3 experiments: burn-in and validation seasons only (decision D-036).

`load_validation_data` builds the `DevelopmentData` used by `pla run` and `pla runs compare`. It
opens exactly these files under `data/processed/`:

- `match_result_by_season/manifest.json` (season names, row counts and hashes; no results);
- `match.parquet` (fixture details only, no scores), read with a filter on the permitted
  seasons. Its bytes are hashed to check that the per-season files were published from it;
- `match_result_by_season/<season>.parquet` for the 11 permitted seasons, 2010-11 (burn-in) to
  2020-21 (validation), nothing else.

It never opens the combined `match_result.parquet`, nor any selection-holdout (2021-22, 2022-23)
or final-test (2023-24 onwards) result file, so those results are neither decoded nor loaded:
those seasons are simply absent from the returned data. Every validation forecast only uses
results dated before its match, all of which lie in 2010-11 to 2020-21 (D-022's season window
ends each season by 31 July), so nothing the experiments need is missing.

The data snapshot hash (M2.2) of the returned data therefore covers burn-in and validation data
only; the walk-forward driver records which seasons' results were loaded in the run manifest.

`read_seasons` is the shared reading code. It refuses the holdout seasons unless it is given the
verified opening (D-060), as `pla.experiments.holdout.load_holdout_data` does, and it always
refuses final-test seasons.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from pla import paths
from pla.evaluation.data import (
    MATCH_COLUMNS,
    RESULT_COLUMNS,
    DevelopmentData,
    development_data_from_frames,
    is_locked_season,
)
from pla.evaluation.errors import (
    DataContractError,
    FinalTestLockError,
    HoldoutLockError,
    with_ids,
)
from pla.evaluation.periods import BURN_IN_SEASONS, VALIDATION_SEASONS
from pla.store.partitions import BY_SEASON_DIR, read_manifest, season_file, sha256_file

EXPERIMENT_SEASONS: tuple[str, ...] = BURN_IN_SEASONS + VALIDATION_SEASONS


def load_validation_data(processed_dir: Path = paths.PROCESSED) -> DevelopmentData:
    """Burn-in and validation matches and results, read without opening protected files."""
    return read_seasons(processed_dir, EXPERIMENT_SEASONS)


def read_seasons(
    processed_dir: Path, seasons: tuple[str, ...], opening: object = None
) -> DevelopmentData:
    """The matches and results of exactly these seasons, from their own result files.

    Burn-in and validation seasons need no authorisation. Any other season needs `opening`, a
    verified `pla.experiments.holdout.OpenedHoldout`, which allows only its own data folder and
    the seasons of the holdout procedure. Final-test seasons are always refused. Every refusal
    comes before any file of the data folder is opened.
    """
    locked = [s for s in seasons if is_locked_season(s)]
    if locked:
        raise FinalTestLockError(with_ids("final-test results are never read", locked))
    protected = [s for s in seasons if s not in EXPERIMENT_SEASONS]
    if protected:
        from pla.experiments.holdout import OpenedHoldout  # imported here: it imports this module

        if type(opening) is not OpenedHoldout:
            raise HoldoutLockError(
                with_ids("seasons that need the verified holdout opening", protected)
            )
        opening.authorise_reading(processed_dir, seasons)
    by_season = processed_dir / BY_SEASON_DIR
    manifest = read_manifest(by_season)
    match_path = processed_dir / "match.parquet"
    if not match_path.is_file():
        raise FileNotFoundError(f"{match_path} not found; run `pla validate` first")
    if sha256_file(match_path) != manifest["match_table_sha256"]:
        raise DataContractError(
            "the per-season results were published from a different match table; "
            "republish them with `pla validate`"
        )
    if manifest["columns"][: len(RESULT_COLUMNS)] != list(RESULT_COLUMNS):
        raise DataContractError("per-season files do not start with the result columns")
    try:
        matches = pd.read_parquet(
            match_path,
            columns=list(MATCH_COLUMNS),
            filters=[("season", "in", list(seasons))],
        )
    except (KeyError, ValueError) as exc:
        raise DataContractError(f"cannot read the required match columns ({exc})") from None
    present = set(matches["season"])
    missing_seasons = [s for s in seasons if s not in present]
    if missing_seasons:
        raise DataContractError(
            with_ids("permitted seasons missing from match.parquet", missing_seasons)
        )

    parts = []
    for season in seasons:
        entry = manifest["seasons"].get(season)
        if entry is None:
            raise DataContractError(f"{season}: not listed in the per-season manifest")
        path = season_file(by_season, season)
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found; republish the per-season results")
        if sha256_file(path) != entry["sha256"]:
            raise DataContractError(f"{season}: result file does not match its recorded hash")
        try:
            part = pd.read_parquet(path, columns=list(RESULT_COLUMNS))
        except (KeyError, ValueError) as exc:
            raise DataContractError(f"{season}: cannot read the result columns ({exc})") from None
        if len(part) != entry["rows"]:
            raise DataContractError(f"{season}: row count does not match the manifest")
        season_ids = set(matches.loc[matches["season"] == season, "match_id"])
        misplaced = set(part["match_id"]) - season_ids
        if misplaced:
            raise DataContractError(
                with_ids(f"{season}: result rows that are not {season} matches", misplaced)
            )
        parts.append(part)

    data = development_data_from_frames(matches, pd.concat(parts, ignore_index=True))
    if data.seasons != seasons or data.locked_match_ids:
        raise DataContractError("loaded data does not cover exactly the permitted seasons")
    return data
