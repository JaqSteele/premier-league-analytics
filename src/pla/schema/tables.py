"""Internal data schema (M1 subset).

Every provider adapter must output these tables. Downstream code only ever reads
these tables, never a provider's own format, so providers can be swapped.

Design rules (see docs/schema.md and decisions D-007, D-015):
- `match` holds what is known BEFORE kick-off. Scores live in `match_result`,
  so feature code that reads `match` cannot accidentally see the result.
- Timestamps are never invented. A column the source does not supply is left
  empty (null). In particular `kickoff_utc` stays null unless the source states a
  time zone, and `result_known_at_utc` stays null until a source records when a
  result became available.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

PROVENANCE = ("source", "source_record_id", "licence_tier", "raw_file_hash", "ingested_at_utc")


@dataclass(frozen=True)
class TableSpec:
    name: str
    key: tuple[str, ...]
    required: tuple[str, ...]  # must exist and must not contain nulls
    optional: tuple[str, ...] = ()  # must exist, nulls allowed

    @property
    def columns(self) -> tuple[str, ...]:
        return self.required + self.optional


TEAM = TableSpec("team", key=("team_id",), required=("team_id", "canonical_name"))

TEAM_ALIAS = TableSpec(
    "team_alias",
    key=("provider", "provider_team_name"),
    required=("provider", "provider_team_name", "team_id"),
)

MATCH = TableSpec(
    "match",
    key=("match_id",),
    required=(
        "match_id",
        "competition",
        "season",
        "match_date",
        "home_team_id",
        "away_team_id",
        "status",
        *PROVENANCE,
    ),
    optional=(
        "round",
        "kickoff_local_time",  # as given by the source, e.g. "15:00"
        "kickoff_timezone",  # only if the source states one
        "kickoff_utc",  # only if a time zone is known; never guessed
        "home_team_name_raw",
        "away_team_name_raw",
        # Source corrections (decision D-021). `match_date` is the date used downstream;
        # `match_date_source` is the date exactly as the source gives it, and
        # `date_override_applied` is True only where a documented override changed it.
        "match_date_source",
        "date_override_applied",
    ),
)

MATCH_RESULT = TableSpec(
    "match_result",
    key=("match_id",),
    required=("match_id", "home_goals", "away_goals", *PROVENANCE),
    optional=("ht_home_goals", "ht_away_goals", "result_known_at_utc"),
)

TABLES: dict[str, TableSpec] = {t.name: t for t in (TEAM, TEAM_ALIAS, MATCH, MATCH_RESULT)}

MATCH_STATUSES = ("finished", "scheduled")


def check_columns(df: pd.DataFrame, spec: TableSpec) -> list[str]:
    """Return a list of problems (empty if the frame matches the spec)."""
    problems: list[str] = []
    missing = [c for c in spec.columns if c not in df.columns]
    if missing:
        problems.append(f"{spec.name}: missing columns {missing}")
    extra = [c for c in df.columns if c not in spec.columns]
    if extra:
        problems.append(f"{spec.name}: unexpected columns {extra}")
    for col in spec.required:
        if col in df.columns and df[col].isna().any():
            problems.append(
                f"{spec.name}: required column '{col}' has {int(df[col].isna().sum())} nulls"
            )
    if all(k in df.columns for k in spec.key) and df.duplicated(list(spec.key)).any():
        problems.append(f"{spec.name}: duplicate keys on {spec.key}")
    return problems
