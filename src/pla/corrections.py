"""Documented corrections to source data (decision D-021).

A source occasionally contains a value that is simply wrong. We never edit the raw file
or change how an adapter reads it. Instead each correction is a row in a committed
override file, with the evidence for it, and is applied after parsing:

- the match keeps its `match_id` (which is derived from the *source* date), so every
  existing reference to it stays valid;
- the source's own value is kept in `match_date_source`;
- `date_override_applied` marks the corrected rows.

Every override is bound to one exact source record. Before a date is changed, the
override's match ID, season, team names, source date and raw-file hash must all agree
with the parsed source. If the source has changed, the override is refused with the
reason, so a correction can never silently land on the wrong match or outlive the error
it was written for.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pandas as pd

from pla.paths import CONFIGS

DATE_OVERRIDE_FILE = CONFIGS / "date_overrides.csv"

DATE_OVERRIDE_COLUMNS = (
    "match_id",
    "provider",
    "season",
    "source_record_id",
    "home_team_name_raw",
    "away_team_name_raw",
    "raw_file_sha256",
    "original_date",
    "corrected_date",
    "source_url",
    "verification_note",
    "verified_on",
    "checked_by",
)

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class OverrideError(ValueError):
    """An override file is malformed, or an override no longer matches its source record."""


def _iso_date(value: str, where: str) -> date:
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise OverrideError(f"{where}: {value!r} is not a YYYY-MM-DD date") from exc
    if parsed.isoformat() != value:
        raise OverrideError(f"{where}: {value!r} is not a YYYY-MM-DD date")
    return parsed


def load_date_overrides(path: Path = DATE_OVERRIDE_FILE) -> pd.DataFrame:
    """Read and check the override file. A missing file means no overrides."""
    if not path.exists():
        return pd.DataFrame(columns=list(DATE_OVERRIDE_COLUMNS))
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if tuple(df.columns) != DATE_OVERRIDE_COLUMNS:
        raise OverrideError(
            f"{path.name}: columns must be exactly {list(DATE_OVERRIDE_COLUMNS)}, "
            f"found {list(df.columns)}"
        )
    problems = []
    for i, row in df.iterrows():
        where = f"{path.name} row {i + 2} ({row['match_id'] or 'no match_id'})"
        empty = [c for c in DATE_OVERRIDE_COLUMNS if not row[c].strip()]
        if empty:
            problems.append(f"{where}: empty {empty}")
            continue
        try:
            original = _iso_date(row["original_date"], f"{where} original_date")
            corrected = _iso_date(row["corrected_date"], f"{where} corrected_date")
            _iso_date(row["verified_on"], f"{where} verified_on")
        except OverrideError as exc:
            problems.append(str(exc))
            continue
        if original == corrected:
            problems.append(f"{where}: corrected_date equals original_date")
        if not _SHA256.match(row["raw_file_sha256"]):
            problems.append(f"{where}: raw_file_sha256 must be a full 64-character SHA-256")
        if not row["source_url"].startswith("https://"):
            problems.append(f"{where}: source_url must be an https:// URL")
    dupes = sorted(df.loc[df["match_id"].duplicated(), "match_id"])
    if dupes:
        problems.append(f"{path.name}: match_id listed more than once: {dupes}")
    if problems:
        raise OverrideError("; ".join(problems))
    return df


def apply_date_overrides(
    matches: pd.DataFrame,
    overrides: pd.DataFrame,
    *,
    provider: str,
    season: str,
    raw_sha256: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Return (matches with corrections applied, list of corrected match IDs).

    Always adds `match_date_source` and `date_override_applied`, so every parsed season has
    the same columns whether or not it has overrides. Only `match_date` is ever changed,
    and only on rows named in the override file.
    """
    out = matches.copy()
    if "match_date" in out.columns:
        out["match_date_source"] = out["match_date"]
    else:  # a season with no matches parses to an empty frame without columns
        out["match_date_source"] = pd.Series(dtype=object)
    out["date_override_applied"] = False
    relevant = overrides[(overrides["provider"] == provider) & (overrides["season"] == season)]
    applied: list[str] = []
    for _, ov in relevant.iterrows():
        mid = ov["match_id"]
        where = f"date override {mid} ({provider} {season})"
        if ov["raw_file_sha256"] != raw_sha256:
            raise OverrideError(
                f"{where}: the source file has changed since the override was verified "
                f"(override hash {ov['raw_file_sha256']}, current file {raw_sha256}). "
                "Re-check this season's overrides against the new file: the source may have "
                "fixed the date, in which case the override is obsolete and must be removed"
            )
        hit = out.index[out["match_id"] == mid]
        if len(hit) != 1:
            raise OverrideError(
                f"{where}: match_id not found in the parsed source (found {len(hit)} rows). "
                "match_id is derived from the source date, so a changed source date gives a "
                "new id; check whether the override is obsolete"
            )
        row = out.loc[hit[0]]
        for col in ("source_record_id", "home_team_name_raw", "away_team_name_raw"):
            if str(row[col]) != ov[col]:
                raise OverrideError(
                    f"{where}: {col} is {row[col]!r} in the source but {ov[col]!r} in the override"
                )
        source_date = str(row["match_date"])
        if source_date == ov["corrected_date"]:
            raise OverrideError(
                f"{where}: the source already gives the corrected date {source_date}; "
                "the override is obsolete and must be removed"
            )
        if source_date != ov["original_date"]:
            raise OverrideError(
                f"{where}: the source gives {source_date}, but the override was written for "
                f"{ov['original_date']}; re-verify before changing anything"
            )
        out.at[hit[0], "match_date"] = date.fromisoformat(ov["corrected_date"])
        out.at[hit[0], "date_override_applied"] = True
        applied.append(mid)
    return out, applied
