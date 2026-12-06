"""Validate the M1-A verification results against the immutable spot-check sample.

Reads, never writes:
  docs/verification/m1a_spot_check_sample.csv       immutable sample (dataset values)
  docs/verification/m1a_spot_check_metadata.json    its recorded csv_sha256
  docs/verification/m1a_verification_results.csv    reference values recorded by hand
  docs/verification/m1a_reference_team_aliases.csv  reference team names -> team_id

Reports every problem found and exits 1 if there are any, 0 otherwise. See
docs/verification/m1a_verification_guide.md for the rules being checked.

Usage (from the repository root):
    uv run python scripts/validate_m1a_results.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
VERIFICATION = REPO_ROOT / "docs" / "verification"
EXPECTED_ROWS = 80

STATUSES = ("pending", "confirmed", "discrepancy", "unable_to_verify")
PRIMARY_SOURCE = "premierleague.com"
SECONDARY_SOURCE = "wikipedia"

RESULTS_COLUMNS = [
    "sample_no",
    "match_id",
    "verification_status",
    "primary_source",
    "primary_source_url",
    "secondary_source",
    "secondary_source_url",
    "ref_match_date",
    "ref_home_team",
    "ref_away_team",
    "ref_ft_home_goals",
    "ref_ft_away_goals",
    "discrepancy_fields",
    "checked_by",
    "checked_on",
    "notes",
]
# Fact name (used in discrepancy_fields) -> reference column.
FACTS = {
    "match_date": "ref_match_date",
    "home_team": "ref_home_team",
    "away_team": "ref_away_team",
    "ft_home_goals": "ref_ft_home_goals",
    "ft_away_goals": "ref_ft_away_goals",
}
REF_COLUMNS = list(FACTS.values())
SOURCE_COLUMNS = [
    "primary_source",
    "primary_source_url",
    "secondary_source",
    "secondary_source_url",
]
CHECK_COLUMNS = ["discrepancy_fields", "checked_by", "checked_on"]
# Dataset (factual) columns of the sample that must never appear in the results file.
SAMPLE_FACT_COLUMNS = [
    "season",
    "match_date",
    "home_team_raw",
    "away_team_raw",
    "home_team_id",
    "away_team_id",
    "ft_home_goals",
    "ft_away_goals",
]
ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
GOALS = re.compile(r"^\d+$")


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Rows as str -> str; a short row's missing cells read as "" and extra cells as key "_extra"."""
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, restkey="_extra", restval="")
        rows = [{k: ("" if v is None else v) for k, v in row.items()} for row in reader]
        return list(reader.fieldnames or []), rows


def normalise_team(name: str) -> str:
    """Spelling-insensitive key: case, '&'/'and', punctuation and FC/AFC suffixes ignored."""
    text = re.sub(r"[.'’]", "", name.casefold().replace("&", " and "))  # F.C. -> fc
    words = re.sub(r"[^a-z0-9 ]", " ", text).split()
    return " ".join(w for w in words if w not in {"fc", "afc"})


def load_aliases(path: Path) -> tuple[dict[str, str], list[str]]:
    """Map normalised reference name -> team_id; report conflicting entries."""
    if not path.exists():
        return {}, [f"{path.name}: alias file not found"]
    header, rows = read_csv(path)
    if header[:2] != ["reference_name", "team_id"]:
        return {}, [f"{path.name}: header must start with reference_name,team_id"]
    aliases, problems = {}, []
    for i, row in enumerate(rows, start=2):
        key, team = normalise_team(row["reference_name"]), row["team_id"].strip()
        if not key or not team:
            problems.append(f"{path.name} line {i}: reference_name and team_id are required")
        elif aliases.get(key, team) != team:
            problems.append(f"{path.name} line {i}: {row['reference_name']!r} maps to two clubs")
        else:
            aliases[key] = team
    return aliases, problems


def build_team_index(
    sample_rows: list[dict[str, str]], aliases: dict[str, str]
) -> tuple[dict[str, str], set[str], list[str]]:
    """Normalised club name -> team_id, from the sample's own club names plus the aliases.

    Team IDs themselves are never keys, so a reference field holding a team ID does not
    resolve. Any normalised name claimed by two different clubs is reported, never merged,
    and every alias must point at a club that appears in the sample.
    """
    index: dict[str, str] = {}
    problems: list[str] = []
    team_ids = {r[f"{s}_team_id"] for r in sample_rows for s in ("home", "away")}
    for r in sample_rows:
        for side in ("home", "away"):
            key, team = normalise_team(r[f"{side}_team_raw"]), r[f"{side}_team_id"]
            if index.setdefault(key, team) != team:
                problems.append(
                    f"normalised name {key!r} is shared by clubs {index[key]!r} and {team!r}"
                )
    for key, team in aliases.items():
        if team not in team_ids:
            problems.append(f"alias {key!r} maps to {team!r}, which is not a club in the sample")
        elif index.setdefault(key, team) != team:
            problems.append(
                f"alias {key!r} maps to {team!r} but the sample uses that name for {index[key]!r}"
            )
    return index, team_ids, problems


def team_differs(
    ref: str, side: str, sample: dict[str, str], index: dict[str, str], team_ids: set[str]
) -> bool | None:
    """True/False if the clubs can be compared; None if the reference name is not accepted."""
    if ref.strip() in team_ids:
        return None  # a team ID is not a name as displayed by the source
    resolved = index.get(normalise_team(ref))
    if resolved is None:
        return None
    return resolved != sample[f"{side}_team_id"]


def host_of(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


def check_row(
    row: dict[str, str], sample: dict[str, str], index: dict[str, str], team_ids: set[str]
) -> list[str]:
    """Problems with one results row (row already linked to its sample row)."""
    where = f"sample_no {row['sample_no']} ({row['match_id']})"
    status = row["verification_status"]
    out: list[str] = []
    filled = {c for c in RESULTS_COLUMNS if row.get(c, "").strip()}

    if status not in STATUSES:
        return [f"{where}: invalid verification_status {status!r}; allowed {list(STATUSES)}"]

    if status == "pending":
        extra = sorted(filled & set(REF_COLUMNS + SOURCE_COLUMNS + CHECK_COLUMNS))
        if extra:
            out.append(f"{where}: pending row has completed fields {extra}")
        return out

    # Completed rows: who checked and when.
    for col in ("checked_by", "checked_on"):
        if col not in filled:
            out.append(f"{where}: {col} is required for status {status}")
    if "checked_on" in filled and not _is_iso_date(row["checked_on"]):
        out.append(f"{where}: checked_on {row['checked_on']!r} is not YYYY-MM-DD")

    # Sources: a named source needs a URL and vice versa.
    p_name, p_url = row["primary_source"].strip(), row["primary_source_url"].strip()
    s_name, s_url = row["secondary_source"].strip(), row["secondary_source_url"].strip()
    if bool(p_name) != bool(p_url):
        out.append(f"{where}: primary_source and primary_source_url must be filled together")
    if p_name and p_name != PRIMARY_SOURCE:
        out.append(f"{where}: primary_source must be {PRIMARY_SOURCE!r}")
    if p_url and not (
        host_of(p_url) == PRIMARY_SOURCE or host_of(p_url).endswith("." + PRIMARY_SOURCE)
    ):
        out.append(f"{where}: primary_source_url is not on {PRIMARY_SOURCE}")
    if bool(s_name) != bool(s_url):
        out.append(f"{where}: secondary_source and secondary_source_url must be filled together")
    if s_name and s_name != SECONDARY_SOURCE:
        out.append(f"{where}: secondary_source must be {SECONDARY_SOURCE!r}")
    if s_url:
        if not host_of(s_url).endswith("wikipedia.org"):
            out.append(f"{where}: secondary_source_url is not on wikipedia.org")
        if "oldid" not in parse_qs(urlparse(s_url).query):
            out.append(f"{where}: secondary_source_url must be a permanent revision link (oldid=)")
    notes = "notes" in filled
    if s_url and not notes:
        out.append(f"{where}: notes must say which facts came from Wikipedia and why")
    if status in ("confirmed", "discrepancy"):
        if not p_url and not s_url:
            out.append(f"{where}: {status} needs a source URL")
        if not p_url and not notes:
            out.append(f"{where}: notes must explain why the primary source was not used")
        missing = [c for c in REF_COLUMNS if c not in filled]
        if missing:
            out.append(f"{where}: {status} requires all reference values; missing {missing}")
    if status == "unable_to_verify" and not notes:
        out.append(f"{where}: unable_to_verify requires notes explaining why")

    # Reference values: format, then comparison with the sample.
    differences, comparable = set(), True
    if "ref_match_date" in filled:
        if not _is_iso_date(row["ref_match_date"]):
            out.append(f"{where}: ref_match_date {row['ref_match_date']!r} is not YYYY-MM-DD")
            comparable = False
        elif row["ref_match_date"] != sample["match_date"]:
            differences.add("match_date")
    for side in ("home", "away"):
        col = f"ref_{side}_team"
        if col in filled:
            diff = team_differs(row[col], side, sample, index, team_ids)
            if diff is None and row[col].strip() in team_ids:
                out.append(
                    f"{where}: {col} {row[col]!r} is a team_id; record the name exactly as "
                    "the source displays it"
                )
                comparable = False
            elif diff is None:
                out.append(
                    f"{where}: {col} {row[col]!r} is not recognised; if it is a club's name "
                    "as displayed, add it to m1a_reference_team_aliases.csv with its team_id"
                )
                comparable = False
            elif diff:
                differences.add(f"{side}_team")
    for side in ("home", "away"):
        col = f"ref_ft_{side}_goals"
        if col in filled:
            if not GOALS.match(row[col].strip()):
                out.append(f"{where}: {col} {row[col]!r} is not a non-negative integer")
                comparable = False
            elif int(row[col]) != int(sample[f"ft_{side}_goals"]):
                differences.add(f"ft_{side}_goals")

    recorded = {f.strip() for f in row["discrepancy_fields"].split(";") if f.strip()}
    unknown = recorded - set(FACTS)
    if unknown:
        out.append(f"{where}: unknown discrepancy_fields {sorted(unknown)}")
    if comparable:
        if recorded != differences:
            out.append(
                f"{where}: discrepancy_fields {sorted(recorded)} do not match the actual "
                f"differences {sorted(differences)}"
            )
        if status == "confirmed" and differences:
            out.append(f"{where}: confirmed but reference values differ: {sorted(differences)}")
        if status == "discrepancy" and not differences:
            out.append(f"{where}: discrepancy but no reference value differs from the sample")
    return out


def _is_iso_date(value: str) -> bool:
    if not ISO_DATE.match(value.strip()):
        return False
    try:
        date.fromisoformat(value.strip())
    except ValueError:
        return False
    return True


def validate(
    sample_header: list[str],
    sample_rows: list[dict[str, str]],
    results_header: list[str],
    results_rows: list[dict[str, str]],
    aliases: dict[str, str],
    expected_rows: int = EXPECTED_ROWS,
) -> list[str]:
    problems: list[str] = []
    if len(sample_rows) != expected_rows:
        problems.append(f"sample has {len(sample_rows)} rows, expected {expected_rows}")
    if len(results_rows) != expected_rows:
        problems.append(f"results file has {len(results_rows)} rows, expected {expected_rows}")
    if results_header != RESULTS_COLUMNS:
        problems.append(
            f"results columns must be exactly {RESULTS_COLUMNS}; found {results_header}"
        )
        duplicated = sorted(set(results_header) & set(SAMPLE_FACT_COLUMNS))
        if duplicated:
            problems.append(f"results file duplicates sample fact columns {duplicated}")
        return problems
    missing_cols = [
        c for c in ("sample_no", "match_id", *SAMPLE_FACT_COLUMNS) if c not in sample_header
    ]
    if missing_cols:
        return problems + [f"sample is missing columns {missing_cols}"]

    index, team_ids, team_problems = build_team_index(sample_rows, aliases)
    problems += team_problems
    by_id = {r["match_id"]: r for r in sample_rows}
    counts = Counter(r["match_id"] for r in results_rows)
    for match_id, n in sorted(counts.items()):
        if n > 1:
            problems.append(f"match_id {match_id} appears {n} times in the results file")
        if match_id not in by_id:
            problems.append(f"match_id {match_id} is not in the sample")
    for match_id in sorted(set(by_id) - set(counts)):
        problems.append(f"sample match_id {match_id} is missing from the results file")

    for row in results_rows:
        if row.get("_extra"):
            problems.append(f"sample_no {row['sample_no']}: row has more cells than columns")
            continue
        sample = by_id.get(row["match_id"])
        if sample is None or counts[row["match_id"]] > 1:
            continue
        if row["sample_no"] != sample["sample_no"]:
            problems.append(
                f"match_id {row['match_id']}: sample_no {row['sample_no']} does not match the "
                f"sample ({sample['sample_no']})"
            )
            continue
        problems += check_row(row, sample, index, team_ids)
    return problems


def run(sample: Path, metadata: Path, results: Path, aliases_path: Path) -> tuple[list[str], dict]:
    problems: list[str] = []
    recorded = json.loads(metadata.read_text(encoding="utf-8"))["sample"]["csv_sha256"]
    actual = hashlib.sha256(sample.read_bytes()).hexdigest()
    if actual != recorded:
        problems.append(
            f"{sample.name} has SHA-256 {actual}, but its metadata records {recorded}: "
            "the immutable sample has changed"
        )
    sample_header, sample_rows = read_csv(sample)
    results_header, results_rows = read_csv(results)
    aliases, alias_problems = load_aliases(aliases_path)
    problems += alias_problems
    problems += validate(
        sample_header, sample_rows, results_header, results_rows, aliases, EXPECTED_ROWS
    )
    summary = dict(Counter(r.get("verification_status", "") for r in results_rows))
    return problems, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate M1-A verification results.")
    parser.add_argument("--sample", type=Path, default=VERIFICATION / "m1a_spot_check_sample.csv")
    parser.add_argument(
        "--metadata", type=Path, default=VERIFICATION / "m1a_spot_check_metadata.json"
    )
    parser.add_argument(
        "--results", type=Path, default=VERIFICATION / "m1a_verification_results.csv"
    )
    parser.add_argument(
        "--aliases", type=Path, default=VERIFICATION / "m1a_reference_team_aliases.csv"
    )
    args = parser.parse_args(argv)
    problems, summary = run(args.sample, args.metadata, args.results, args.aliases)
    print("Status counts: " + ", ".join(f"{s}={summary.get(s, 0)}" for s in STATUSES))
    if problems:
        print(f"{len(problems)} problem(s):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("OK: results file is consistent with the immutable sample.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
