"""Ingest and validate steps, used by the command line (pla.cli) and by tests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from pla import paths
from pla.ingest.base import Fetcher, http_fetcher
from pla.ingest.openfootball import OpenFootballAdapter
from pla.schema import TABLES, check_columns
from pla.store.raw import RawStore
from pla.store.tables import read_table, write_table
from pla.teams import load_aliases, team_table
from pla.validation.report import ValidationReport, to_markdown, validate

ADAPTERS = {"openfootball": OpenFootballAdapter}


def load_sources(configs: Path = paths.CONFIGS) -> dict:
    return yaml.safe_load((configs / "sources.yaml").read_text(encoding="utf-8"))["sources"]


@dataclass
class IngestSummary:
    seasons: list[str]
    downloaded: list[str]
    cached: list[str]
    matches: int
    results: int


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
    store = RawStore(data_dir / "raw", provider)
    fetcher = fetcher or http_fetcher()

    matches, results, downloaded, cached = [], [], [], []
    for season in seasons:
        raw, was_downloaded = store.get(season, adapter.url_for(season), fetcher, refresh=refresh)
        (downloaded if was_downloaded else cached).append(season)
        parsed = adapter.parse(raw, aliases)
        matches.append(parsed.matches)
        results.append(parsed.results)

    match_df = pd.concat(matches, ignore_index=True)
    result_df = pd.concat(results, ignore_index=True)
    interim = data_dir / "interim"
    write_table(match_df, interim, f"{provider}_match")
    write_table(result_df, interim, f"{provider}_match_result")
    return IngestSummary(seasons, downloaded, cached, len(match_df), len(result_df))


def validate_and_publish(
    provider: str, *, data_dir: Path = paths.DATA, configs: Path = paths.CONFIGS
) -> ValidationReport:
    """Validate interim tables, write the report, and write processed tables.

    Processed tables contain only rows whose teams resolved; every excluded row is
    counted in the report, so nothing disappears silently.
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

    write_table(match_out, processed, "match")
    write_table(result_out, processed, "match_result")
    write_table(teams, processed, "team")
    write_table(aliases[list(TABLES["team_alias"].columns)], processed, "team_alias")
    report.totals["excluded_unresolved_rows"] = int((~resolved).sum())
    (processed / "validation_report.json").write_text(
        json.dumps(report.to_dict(), indent=2, default=str), encoding="utf-8"
    )
    (processed / "validation_report.md").write_text(to_markdown(report), encoding="utf-8")
    return report
