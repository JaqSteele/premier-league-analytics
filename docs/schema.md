# Internal data schema

Every provider adapter outputs the same tables; nothing downstream reads a provider's own format. Implemented in M1: `team`, `team_alias`, `match`, `match_result` (`src/pla/schema/tables.py`). Planned: `team_match_stats`, `player_match_stats`, `odds_snapshot`, `prediction`.

| Table | One row per | Columns |
| --- | --- | --- |
| `team` | Club | `team_id`, `canonical_name` |
| `team_alias` | Provider name for a club | `provider`, `provider_team_name`, `team_id` (source file: `configs/team_aliases.csv`) |
| `match` | Fixture | `match_id`, `competition`, `season`, `match_date`, `home_team_id`, `away_team_id`, `status`, `round`, `kickoff_local_time`, `kickoff_timezone`, `kickoff_utc`, raw team names, provenance |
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

## Validation (decision D-016)

Impossible data stops ingestion (negative goals, a team playing itself, an unparseable date, half-time goals above full-time goals). Everything else is measured and reported in `data/processed/validation_report.md`: matches and teams per season against `configs/competition.yaml`, missing fixtures, duplicate fixtures, matches without results, unresolved team names, missing half-time scores and kickoff times. Rows with unresolved team names are excluded from `data/processed/`. The unresolved names themselves are listed per season in both reports; the number of excluded rows is recorded as `excluded_unresolved_rows` in `data/processed/validation_report.json` (it is not printed in the Markdown report).
