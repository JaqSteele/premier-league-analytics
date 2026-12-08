# Internal data schema

Every provider adapter outputs the same tables; nothing downstream reads a provider's own format. Implemented in M1: `team`, `team_alias`, `match`, `match_result` (`src/pla/schema/tables.py`). Planned: `team_match_stats`, `player_match_stats`, `odds_snapshot`. Forecasts for evaluation have a fixed format (below); walk-forward runs store them as local, git-ignored Parquet files (`docs/experiments.md`).

| Table | One row per | Columns |
| --- | --- | --- |
| `team` | Club | `team_id`, `canonical_name` |
| `team_alias` | Provider name for a club | `provider`, `provider_team_name`, `team_id` (source file: `configs/team_aliases.csv`) |
| `match` | Fixture | `match_id`, `competition`, `season`, `match_date`, `home_team_id`, `away_team_id`, `status`, `round`, `kickoff_local_time`, `kickoff_timezone`, `kickoff_utc`, raw team names, `match_date_source`, `date_override_applied`, provenance |
| `match_result` | Finished match | `match_id`, `home_goals`, `away_goals`, `ht_home_goals`, `ht_away_goals`, `result_known_at_utc`, provenance |

**Provenance on every row:** `source`, `source_record_id`, `licence_tier`, `raw_file_hash`, `ingested_at_utc`.

**Scores are kept out of `match`.** Feature code reads `match` for pre-match facts; scores live in `match_result`, so a feature cannot read the result by accident.

## Time fields (decision D-015)

Three facts are kept separate and never invented:

| Fact | Column | Current source (openfootball) |
| --- | --- | --- |
| Match date | `match_date` | Provided |
| Kickoff time | `kickoff_local_time` (+ `kickoff_timezone`, `kickoff_utc` only if a zone is stated) | Local time provided, no time zone: `kickoff_timezone` and `kickoff_utc` are null |
| When the result became known | `result_known_at_utc` | Not provided: null |

Point-in-time rule until real availability times exist: a feature for a match on date D may only use results from matches on dates strictly before D.

## Source corrections (decision D-021)

A wrong source value is corrected only through a committed override file, never by editing the raw file. For dates the file is `configs/date_overrides.csv`. Corrections are applied after parsing, so `match_id` (derived from the source date) does not change. `match_date` is the date used downstream; `match_date_source` keeps the date exactly as the source gives it; `date_override_applied` is true only on corrected rows. Each override is tied to its source record and the raw file's SHA-256, and ingestion stops if it no longer matches.

## Validation (decision D-016)

Impossible data stops ingestion (negative goals, a team playing itself, an unparseable date, half-time goals above full-time goals). Impossible calendars stop publication (decision D-022): a match outside the season window (1 August to 31 July unless `configs/competition.yaml` overrides it for that season), before the season's opening fixtures (the earliest match among the three lowest-numbered rounds), or after a team's own final-round match, or a team with two matches on one date. Unusual calendars are reported as warnings: long gaps not documented in `configs/competition.yaml`, consecutive-day matches, round labels without a number (those rows are left out of the round-based checks), and, as a secondary diagnostic, fixtures dated well before their round's usual place in the calendar. Everything else is measured and reported in `data/processed/validation_report.md`: matches and teams per season against `configs/competition.yaml`, missing fixtures, duplicate fixtures, matches without results, unresolved team names, missing half-time scores and kickoff times. Rows with unresolved team names are excluded from `data/processed/`. The unresolved names themselves are listed per season in both reports; the number of excluded rows is recorded as `excluded_unresolved_rows` in `data/processed/validation_report.json` (it is not printed in the Markdown report).

## Per-season result files (decision D-036)

`pla validate` also publishes `data/processed/match_result_by_season/<season>.parquet`: the `match_result` columns, restricted to one season (an empty file for a season without results), plus `manifest.json` with each file's row count and SHA-256 and the SHA-256 of `match.parquet`. The set is checked on read-back (every result appears exactly once, in its own season's file) before it is moved into place; replacing an existing set takes two directory renames, which is not a single atomic replacement (details and the crash window in `docs/experiments.md`). The combined `match_result.parquet` is unchanged. M2.3 experiments read only the burn-in and validation files (`docs/experiments.md`).

## Forecasts for evaluation (decision D-026)

A forecast table has exactly the columns `run_id`, `match_id`, `p_home`, `p_draw`, `p_away`, `information_cutoff_date`: one run, one row per match, probabilities in the order home win, draw, away win, and the last match date whose results the model was allowed to use (strictly before the match date, D-028). Match dates, seasons and teams come from `match`, never from the forecast. Each run is described by a run manifest with canonical configuration and data hashes (D-031). Validation, alignment, scoring and comparison rules: `docs/evaluation.md`.
