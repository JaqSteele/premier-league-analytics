"""M1-A spot-check sample: select matches from the ingested openfootball dataset for
checking by hand against an independent source.

Method: deterministic seeded SHA-256 ranking. Every match gets the key
SHA-256("<seed>|<match_id>") read as a 256-bit integer; within each season the matches
with the smallest keys are selected (ties, which are practically impossible, are broken
by match_id). The selection depends only on the seed and the match ids, not on row
order or on any library's random-number generator, so anyone can re-derive it.
This is a reproducible pseudo-random selection. It is not a mathematically guaranteed
random sample.

The manifest records only what OUR dataset says. Dataset values are copied unchanged,
reference columns (ref_*) start empty, and every row starts as "pending". A match counts
as independently checked only after its ref_* columns are filled from an external source.

Usage (from the repository root, after `pla ingest` and `pla validate`):
    uv run python scripts/m1a_sample.py
Writes docs/verification/m1a_spot_check_sample.csv and m1a_spot_check_metadata.json.
Existing files are never overwritten unless --force is given.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from pla import paths

SEED = 20261206  # pre-declared on 2026-12-06, before sampling
PER_SEASON = 5
SEASONS = tuple(f"{y}-{(y + 1) % 100:02d}" for y in range(2010, 2026))  # 2010-11 .. 2025-26
EXPECTED_MATCHES_PER_SEASON = 380  # M1-A dataset expectation: 16 x 380 = 6,080 matches
PROVIDER = "openfootball"
CSV_NAME = "m1a_spot_check_sample.csv"
META_NAME = "m1a_spot_check_metadata.json"

METHOD_DESCRIPTION = (
    "Deterministic seeded SHA-256 ranking: key = SHA-256('<seed>|<match_id>') read as a "
    "256-bit big-endian integer; within each season the matches with the smallest keys are "
    "selected; ties broken by match_id. A reproducible pseudo-random selection, not a "
    "mathematically guaranteed random sample."
)
COMBINED_HASH_DEFINITION = (
    "SHA-256 of the UTF-8 text formed by one line '<season>:<sha256 of raw file>\\n' per "
    "season, seasons in ascending order"
)

DATASET_COLUMNS = [
    "match_id",
    "source_record_id",
    "round",
    "match_date",
    "home_team_raw",
    "away_team_raw",
    "home_team_id",
    "away_team_id",
    "ft_home_goals",
    "ft_away_goals",
]
REFERENCE_COLUMNS = [
    "ref_match_date",
    "ref_home_team",
    "ref_away_team",
    "ref_ft_home_goals",
    "ref_ft_away_goals",
]
OUTCOME_COLUMNS = [
    "verification_status",
    "discrepancy_fields",
    "primary_source",
    "primary_source_url",
    "secondary_source",
    "secondary_source_url",
    "checked_by",
    "checked_on",
    "notes",
]
CSV_COLUMNS = [
    "sample_no",
    "selection_reason",
    "season",
    "seeded_rank_in_season",
    "rank_key_sha256",
    *DATASET_COLUMNS,
    *REFERENCE_COLUMNS,
    *OUTCOME_COLUMNS,
]
SORT_COLUMNS = ["season", "match_date", "home_team_id", "away_team_id", "match_id"]


class SamplingError(RuntimeError):
    """The inputs or the sample do not meet the protocol; nothing is written."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank_key(seed: int, match_id: str) -> str:
    """Hex SHA-256 of '<seed>|<match_id>'. Hex strings of equal length sort like the integers."""
    return hashlib.sha256(f"{seed}|{match_id}".encode()).hexdigest()


# ---------------------------------------------------------------- inputs


def raw_snapshot(raw_dir: Path, seasons: tuple[str, ...]) -> dict:
    """Check every raw file against manifest.json and return the snapshot record."""
    manifest_path = raw_dir / "manifest.json"
    if not manifest_path.exists():
        raise SamplingError(f"{manifest_path} not found; run `pla ingest {PROVIDER}` first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    missing = [s for s in seasons if s not in manifest]
    if missing:
        raise SamplingError(f"raw manifest has no entry for seasons {missing}")
    files = {}
    for season in seasons:
        entry, path = manifest[season], raw_dir / f"{season}.json"
        if not path.exists():
            raise SamplingError(f"raw file {path} is missing")
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            raise SamplingError(f"raw file {path} does not match its manifest hash")
        files[season] = {
            "sha256": actual,
            "bytes": path.stat().st_size,
            "url": entry["url"],
            "fetched_at_utc": entry["fetched_at_utc"],
        }
    combined = "".join(f"{s}:{files[s]['sha256']}\n" for s in sorted(files))
    return {
        "provider": PROVIDER,
        "manifest_sha256": sha256_file(manifest_path),
        "combined_sha256": hashlib.sha256(combined.encode("utf-8")).hexdigest(),
        "combined_sha256_definition": COMBINED_HASH_DEFINITION,
        "total_bytes": sum(f["bytes"] for f in files.values()),
        "files": files,
    }


def load_dataset(processed: Path) -> pd.DataFrame:
    """Join processed match and match_result. Values are only renamed, never changed."""
    match = pd.read_parquet(processed / "match.parquet")
    result = pd.read_parquet(processed / "match_result.parquet")
    df = match.merge(
        result[["match_id", "home_goals", "away_goals"]],
        on="match_id",
        how="left",
        validate="one_to_one",
    )
    df = df.rename(
        columns={
            "home_team_name_raw": "home_team_raw",
            "away_team_name_raw": "away_team_raw",
            "home_goals": "ft_home_goals",
            "away_goals": "ft_away_goals",
        }
    )
    df["match_date"] = df["match_date"].astype(str)
    return df


def check_inputs(
    df: pd.DataFrame,
    report: dict,
    snapshot: dict,
    seasons: tuple[str, ...],
    expected_per_season: int = EXPECTED_MATCHES_PER_SEASON,
) -> None:
    """Stop unless the data has exactly the expected matches and agrees with the
    validation report and the raw files.

    Production uses 380 matches per season (6,080 for the 16 protocol seasons). Each
    season must hold exactly that many rows, and the validation report must record that
    many found AND expected for it, so the report is checked against the protocol and not
    only against the processed table.
    """
    problems = []
    expected_total = expected_per_season * len(seasons)
    if not df["match_id"].is_unique:
        problems.append("match_id is not unique")
    found = tuple(sorted(df["season"].unique()))
    if found != tuple(sorted(seasons)):
        problems.append(f"seasons in data {found} differ from protocol seasons {seasons}")
    if len(df) != expected_total:
        problems.append(f"data has {len(df)} matches in total, expected {expected_total}")
    if report["totals"]["matches"] != expected_total:
        problems.append(
            f"validation report counts {report['totals']['matches']} matches in total, "
            f"expected {expected_total}"
        )
    by_season = {s["season"]: s for s in report["seasons"]}
    sizes = df.groupby("season").size()
    for season in seasons:
        n = int(sizes.get(season, 0))
        if n != expected_per_season:
            problems.append(f"{season}: data has {n} matches, expected {expected_per_season}")
        rep = by_season.get(season)
        if rep is None:
            problems.append(f"{season}: not in validation report")
            continue
        for key in ("matches_found", "matches_expected"):
            if rep[key] != expected_per_season:
                problems.append(
                    f"{season}: validation report {key} is {rep[key]}, "
                    f"expected {expected_per_season}"
                )
        g = df[df["season"] == season]
        hashes = set(g["raw_file_hash"])
        expected = snapshot["files"].get(season, {}).get("sha256")
        if hashes != {expected}:
            problems.append(f"{season}: processed rows do not come from the recorded raw file")
    if report["totals"].get("excluded_unresolved_rows", 0) or any(
        s["unresolved_team_names"] for s in report["seasons"]
    ):
        problems.append(
            "unresolved team names exist; their rows are excluded from processed data and "
            "cannot be sampled. Resolve the aliases and re-run `pla validate` first"
        )
    if problems:
        raise SamplingError("input checks failed: " + "; ".join(problems))


def flagged_match_ids(df: pd.DataFrame, report: dict) -> tuple[set[str], list[str]]:
    """Matches flagged individually by validation, and missing fixtures (no row to sample).

    Duplicate fixtures are reported as '<home_key> v <away_key> (xN)'; every match in such
    a pairing is flagged. Missing half-time scores and kickoff times are counts, not flags.
    """
    ids: set[str] = set()
    missing: list[str] = []
    for s in report["seasons"]:
        for item in s["duplicate_fixtures"]:
            home, away = item.rsplit(" (x", 1)[0].split(" v ", 1)
            rows = df[
                (df["season"] == s["season"])
                & (df["home_team_id"] == home)
                & (df["away_team_id"] == away)
            ]
            if rows.empty:
                raise SamplingError(f"{s['season']}: flagged duplicate {item!r} not found")
            ids.update(rows["match_id"])
        missing += [f"{s['season']}: {item}" for item in s["missing_fixtures"]]
    return ids, missing


# ---------------------------------------------------------------- sampling


def select(df: pd.DataFrame, seed: int, per_season: int, flagged: set[str]) -> pd.DataFrame:
    """Return the sample with selection metadata, ordered for output."""
    pool = df[df["ft_home_goals"].notna() & df["ft_away_goals"].notna()].copy()
    pool["rank_key_sha256"] = [rank_key(seed, m) for m in pool["match_id"]]
    pool = pool.sort_values(["season", "rank_key_sha256", "match_id"], kind="mergesort")
    for season, g in pool.groupby("season"):
        if len(g) < per_season:
            raise SamplingError(f"{season}: only {len(g)} finished matches, need {per_season}")
    pool["seeded_rank_in_season"] = pool.groupby("season").cumcount() + 1
    chosen = pool[pool["seeded_rank_in_season"] <= per_season]

    extra = df[df["match_id"].isin(flagged) & ~df["match_id"].isin(chosen["match_id"])].copy()
    if extra.empty:
        sample = chosen.reset_index(drop=True)
    else:
        extra["rank_key_sha256"] = [rank_key(seed, m) for m in extra["match_id"]]
        extra["seeded_rank_in_season"] = pd.NA
        sample = pd.concat([chosen, extra], ignore_index=True)

    seeded = sample["seeded_rank_in_season"].notna()
    is_flagged = sample["match_id"].isin(flagged)
    sample["selection_reason"] = "seeded_rank"
    sample.loc[~seeded, "selection_reason"] = "validation_flag"
    sample.loc[seeded & is_flagged, "selection_reason"] = "seeded_rank+validation_flag"

    sample = sample.sort_values(SORT_COLUMNS, kind="mergesort").reset_index(drop=True)
    sample["sample_no"] = range(1, len(sample) + 1)
    sample["seeded_rank_in_season"] = sample["seeded_rank_in_season"].astype("Int64")
    for col in REFERENCE_COLUMNS + OUTCOME_COLUMNS:
        sample[col] = ""
    sample["verification_status"] = "pending"
    return sample[CSV_COLUMNS]


def check_sample(
    sample: pd.DataFrame,
    df: pd.DataFrame,
    seasons: tuple[str, ...],
    per_season: int,
    flagged: set[str],
) -> None:
    """Stop unless the sample meets every stated sampling requirement."""
    problems = []
    seeded = sample[sample["selection_reason"].str.startswith("seeded_rank")]
    counts = seeded.groupby("season").size().to_dict()
    for season in seasons:
        if counts.get(season, 0) != per_season:
            problems.append(f"{season}: {counts.get(season, 0)} seeded matches, not {per_season}")
    if len(seeded) != per_season * len(seasons):
        problems.append(f"{len(seeded)} seeded matches, not {per_season * len(seasons)}")
    if not sample["match_id"].is_unique:
        problems.append("a match was selected more than once")
    if not flagged <= set(sample["match_id"]):
        problems.append("not every validation-flagged match is in the sample")
    source = df.set_index("match_id")
    unknown = set(sample["match_id"]) - set(source.index)
    if unknown:
        problems.append(f"sampled match ids not in the dataset: {sorted(unknown)}")
    else:
        for col in ["season", *DATASET_COLUMNS[1:]]:
            original = source.loc[sample["match_id"], col].astype(str).to_numpy()
            if (sample[col].astype(str).to_numpy() != original).any():
                problems.append(f"column {col} differs from the dataset")
    if (sample["verification_status"] != "pending").any():
        problems.append("rows must start as 'pending'")
    if (sample[REFERENCE_COLUMNS] != "").any().any():
        problems.append("reference columns must start empty")
    if problems:
        raise SamplingError("sample checks failed: " + "; ".join(problems))


# ---------------------------------------------------------------- output


def write_json(data: dict, path: Path) -> None:
    """UTF-8 with LF line endings on every platform (Path.write_text gives CRLF on Windows)."""
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(data, indent=2) + "\n")


def write_csv(sample: pd.DataFrame, path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for row in sample.itertuples(index=False):
            writer.writerow(["" if pd.isna(v) else v for v in row])


def check_written_csv(path: Path, sample: pd.DataFrame) -> None:
    """Read the file back and confirm it holds exactly the in-memory sample."""
    back = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(back.columns) != CSV_COLUMNS or len(back) != len(sample):
        raise SamplingError(f"{path}: written file does not match the sample shape")
    expected = sample.astype(object).where(sample.notna(), "").astype(str)
    if not (back.to_numpy() == expected.to_numpy()).all():
        raise SamplingError(f"{path}: written values differ from the sample")


def _git(repo: Path, *args: str) -> str | None:
    """Run a read-only git command in repo; None if git or the repository is unavailable."""
    try:
        out = subprocess.run(
            ["git", "--no-optional-locks", *args],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout


def repo_relative(path: Path, repo: Path) -> str | None:
    try:
        return path.resolve().relative_to(repo.resolve()).as_posix()
    except ValueError:
        return None


def working_tree_changes(repo: Path, exclude: set[str]) -> list[str] | None:
    """Changed, staged and untracked files as 'XY path' lines, minus the excluded paths."""
    out = _git(repo, "status", "--porcelain", "-z", "--untracked-files=all")
    if out is None:
        return None
    entries, changes, i = out.split("\0"), [], 0
    while i < len(entries):
        entry = entries[i]
        i += 1
        if not entry:
            continue
        code, path = entry[:2], entry[3:]
        if code[0] in "RC":  # a rename or copy is followed by its original path
            i += 1
        if path not in exclude:
            changes.append(f"{code} {path}")
    return sorted(changes)


def git_state_at_start(repo: Path, script: Path, outputs: list[Path]) -> dict:
    """Git state before anything is written.

    The sampler's own output files are excluded, so replacing an earlier sample with
    --force does not count as a pre-existing change. script_matches_commit compares the
    Git blob id of the running script (`git hash-object`, which applies the same
    line-ending rules as `git add`) with the blob recorded for that path in HEAD.
    """
    exclude = {p for p in (repo_relative(o, repo) for o in outputs) if p}
    head = _git(repo, "rev-parse", "HEAD")
    head = head.strip() if head else None
    changes = working_tree_changes(repo, exclude)
    rel = repo_relative(script, repo)
    running = _git(repo, "hash-object", "--", rel) if rel else None
    committed = _git(repo, "rev-parse", f"HEAD:{rel}") if rel and head else None
    running = running.strip() if running else None
    committed = committed.strip() if committed else None
    return {
        "head_commit_at_start": head,
        "working_tree_clean_at_start": None if changes is None else not changes,
        "changes_at_start": changes,
        "outputs_excluded_from_check": sorted(exclude),
        "script_path": rel,
        "script_blob_running": running,
        "script_blob_in_head": committed,
        "script_matches_commit": (
            None if head is None or running is None else running == committed
        ),
    }


def build_metadata(
    sample: pd.DataFrame,
    snapshot: dict,
    report: dict,
    processed: Path,
    missing_fixtures: list[str],
    csv_path: Path,
    git: dict,
) -> dict:
    reasons = sample["selection_reason"].value_counts().sort_index().to_dict()
    return {
        "title": "M1-A independent spot-check sample (openfootball EPL results)",
        "status": (
            "Dataset values only. No match listed here is independently verified until its "
            "ref_* columns and verification_status are filled from an external source."
        ),
        "protocol": {
            "seed": SEED,
            "seed_declared": "2026-12-06, before sampling",
            "method": METHOD_DESCRIPTION,
            "per_season": PER_SEASON,
            "seasons": list(SEASONS),
            "validation_flagged_matches": (
                "every match in a duplicated fixture is added to the seeded sample; missing "
                "fixtures have no row and are listed below for lookup instead"
            ),
            "fields_to_verify": ["match_date", "home team", "away team", "full-time score"],
            "out_of_scope": (
                "half-time scores (408 are null in the source; not validation flags), kickoff times"
            ),
            "reference_sources": {
                "primary": "official Premier League website (premierleague.com)",
                "secondary": "Wikipedia, only where the primary source cannot settle a match",
            },
            "rules": [
                "dataset values are copied unchanged; source data is never modified",
                "reference values are recorded only in ref_* columns",
                "discrepancies are recorded, never silently corrected",
                "teams are compared as clubs, not as spellings",
            ],
        },
        "dataset": {
            "raw_snapshot": snapshot,
            "processed_files_sha256": {
                name: sha256_file(processed / name)
                for name in ("match.parquet", "match_result.parquet", "validation_report.json")
            },
            "processed_files_note": (
                "processed Parquet hashes change on every re-ingest because rows carry "
                "ingested_at_utc; the raw snapshot is the reproducible reference"
            ),
            "validation_totals": report["totals"],
        },
        "sample": {
            "rows": len(sample),
            "by_selection_reason": reasons,
            "by_season": sample.groupby("season").size().to_dict(),
            "missing_fixtures_to_look_up": missing_fixtures,
            "csv_file": csv_path.name,
            "csv_sha256": sha256_file(csv_path),
        },
        "environment": {
            "generated_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "git": git,
            "script": "scripts/m1a_sample.py",
            "script_sha256": sha256_file(Path(__file__)),
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "platform": platform.platform(),
        },
    }


def run(
    data_dir: Path,
    output_dir: Path,
    force: bool,
    expected_per_season: int = EXPECTED_MATCHES_PER_SEASON,
) -> tuple[Path, Path]:
    """Production runs use the default; only tests pass a smaller synthetic count."""
    csv_path, meta_path = output_dir / CSV_NAME, output_dir / META_NAME
    if not force and (csv_path.exists() or meta_path.exists()):
        raise SamplingError(f"{output_dir} already holds a sample; use --force to replace it")
    # Recorded before any output is created or written.
    git = git_state_at_start(paths.REPO_ROOT, Path(__file__), [csv_path, meta_path])
    processed = data_dir / "processed"
    snapshot = raw_snapshot(data_dir / "raw" / PROVIDER, SEASONS)
    report = json.loads((processed / "validation_report.json").read_text(encoding="utf-8"))
    df = load_dataset(processed)
    check_inputs(df, report, snapshot, SEASONS, expected_per_season)
    flagged, missing_fixtures = flagged_match_ids(df, report)
    sample = select(df, SEED, PER_SEASON, flagged)
    check_sample(sample, df, SEASONS, PER_SEASON, flagged)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(sample, csv_path)
    check_written_csv(csv_path, sample)
    git["changes_after_csv_written"] = working_tree_changes(paths.REPO_ROOT, set())
    git["note"] = (
        "*_at_start fields were recorded before any output was written, with this sampler's "
        "own output files excluded. changes_after_csv_written was recorded after the CSV was "
        "written and before this metadata file was written; it is expected to list only "
        "this sampler's outputs."
    )
    meta = build_metadata(sample, snapshot, report, processed, missing_fixtures, csv_path, git)
    write_json(meta, meta_path)
    return csv_path, meta_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", type=Path, default=paths.DATA)
    parser.add_argument(
        "--output-dir", type=Path, default=paths.REPO_ROOT / "docs" / "verification"
    )
    parser.add_argument("--force", action="store_true", help="replace an existing sample")
    args = parser.parse_args(argv)
    try:
        csv_path, meta_path = run(args.data_dir, args.output_dir, args.force)
    except SamplingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {csv_path}\nWrote {meta_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
