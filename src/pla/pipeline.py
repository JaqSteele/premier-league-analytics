"""Ingest and validate steps, used by the command line (pla.cli) and by tests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from pla import paths
from pla.corrections import apply_date_overrides, load_date_overrides
from pla.ingest.base import Fetcher, http_fetcher
from pla.ingest.openfootball import OpenFootballAdapter
from pla.schema import TABLES, check_columns
from pla.store.partitions import publish_results_by_season
from pla.store.raw import RawStore
from pla.store.tables import read_table, write_table
from pla.teams import load_aliases, team_table
from pla.validation.report import ValidationReport, to_markdown, validate

ADAPTERS = {"openfootball": OpenFootballAdapter}


class DateIntegrityError(ValueError):
    """Validation found date errors (decision D-022); processed tables were not written."""


def load_sources(configs: Path = paths.CONFIGS) -> dict:
    return yaml.safe_load((configs / "sources.yaml").read_text(encoding="utf-8"))["sources"]


@dataclass
class IngestSummary:
    seasons: list[str]
    downloaded: list[str]
    cached: list[str]
    matches: int
    results: int
    date_overrides_applied: int = 0


def ingest(
    provider: str,
    seasons: list[str],
    *,
    fetcher: Fetcher | None = None,
    refresh: bool = False,
    data_dir: Path = paths.DATA,
    configs: Path = paths.CONFIGS,
) -> IngestSummary:
    sources = load_sources(configs)
    if provider not in ADAPTERS:
        raise ValueError(f"no adapter for {provider!r}; available: {sorted(ADAPTERS)}")
    if not sources.get(provider, {}).get("enabled"):
        raise PermissionError(
            f"source {provider!r} is disabled in configs/sources.yaml (licence gate)"
        )
    adapter = ADAPTERS[provider]()
    aliases = load_aliases(configs / "team_aliases.csv")
    overrides = load_date_overrides(configs / "date_overrides.csv")
    store = RawStore(data_dir / "raw", provider)
    fetcher = fetcher or http_fetcher()

    matches, results, downloaded, cached, corrected = [], [], [], [], []
    for season in seasons:
        raw, was_downloaded = store.get(season, adapter.url_for(season), fetcher, refresh=refresh)
        (downloaded if was_downloaded else cached).append(season)
        parsed = adapter.parse(raw, aliases)
        # Corrections come after parsing, so match_id (built from the source date) is kept.
        season_matches, applied = apply_date_overrides(
            parsed.matches, overrides, provider=provider, season=season, raw_sha256=raw.sha256
        )
        corrected += applied
        matches.append(season_matches)
        results.append(parsed.results)

    match_df = pd.concat(matches, ignore_index=True)
    result_df = pd.concat(results, ignore_index=True)
    interim = data_dir / "interim"
    write_table(match_df, interim, f"{provider}_match")
    write_table(result_df, interim, f"{provider}_match_result")
    return IngestSummary(seasons, downloaded, cached, len(match_df), len(result_df), len(corrected))


def validate_and_publish(
    provider: str, *, data_dir: Path = paths.DATA, configs: Path = paths.CONFIGS
) -> ValidationReport:
    """Validate interim tables, write the report, and write processed tables.

    Processed tables contain only rows whose teams resolved; every excluded row is
    counted in the report, so nothing disappears silently. If the date checks find an
    error (decision D-022), the report is still written but the processed tables are not,
    and DateIntegrityError is raised: chronological evaluation must not run on a calendar
    that cannot be right.
    """
    interim, processed = data_dir / "interim", data_dir / "processed"
    matches = read_table(interim, f"{provider}_match")
    results = read_table(interim, f"{provider}_match_result")
    config = yaml.safe_load((configs / "competition.yaml").read_text(encoding="utf-8"))
    report = validate(matches, results, config)

    resolved = matches["home_team_id"].notna() & matches["away_team_id"].notna()
    match_out = matches.loc[resolved, list(TABLES["match"].columns)].reset_index(drop=True)
    result_out = results[results["match_id"].isin(match_out["match_id"])][
        list(TABLES["match_result"].columns)
    ].reset_index(drop=True)
    aliases = load_aliases(configs / "team_aliases.csv")
    teams = team_table(aliases)

    problems = (
        check_columns(match_out, TABLES["match"])
        + check_columns(result_out, TABLES["match_result"])
        + check_columns(teams, TABLES["team"])
    )
    if problems:
        raise ValueError("schema check failed: " + "; ".join(problems))

    report.totals["excluded_unresolved_rows"] = int((~resolved).sum())
    processed.mkdir(parents=True, exist_ok=True)
    (processed / "validation_report.json").write_text(
        json.dumps(report.to_dict(), indent=2, default=str), encoding="utf-8"
    )
    (processed / "validation_report.md").write_text(to_markdown(report), encoding="utf-8")
    if report.totals["date_errors"]:
        raise DateIntegrityError(
            f"{report.totals['date_errors']} date errors found; processed tables were not "
            f"written. See {processed / 'validation_report.md'}"
        )

    write_table(match_out, processed, "match")
    write_table(result_out, processed, "match_result")
    # One file per season as well (decision D-036), so that experiments can read permitted
    # seasons without opening files that hold selection-holdout or final-test results.
    publish_results_by_season(result_out, match_out, processed)
    write_table(teams, processed, "team")
    write_table(aliases[list(TABLES["team_alias"].columns)], processed, "team_alias")
    return report
