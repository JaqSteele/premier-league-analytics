# premier-league-analytics

A research project that estimates probabilities for English Premier League outcomes and events, and evaluates how well calibrated those probabilities are. Whether they reveal persistent differences from betting-market prices is a hypothesis to be tested later, not an assumption or an objective.

> **Status: M1 (data foundation), M2 (evaluation harness, baselines and Elo) and M3 (goals models) are complete. In M3, Davidson Elo v1 was selected as the 1X2 benchmark by a rule fixed in advance, and the official recheck passed (D-072). The final test remains locked.**
>
> **Validation, 2011/12 to 2020/21 (3,800 matches).** Models whose configuration for each season was chosen from earlier seasons only had log losses of 0.979 (Elo), 0.977 (two-stage Dixon-Coles) and 0.976 (independent Poisson), against 1.067 for the historical base rate and 1.099 for the uniform forecast, which both ignore the teams. The planned primary comparison, Dixon-Coles against Elo, is not resolved. Reports: [M2.4 Elo](results/m2.4_davidson_elo.md), [M3 goals models](results/m3_goals_models.md).
>
> **Selection holdout, 2021/22 and 2022/23 (760 matches, opened once).** Three models with fixed configurations had log losses of 0.9697 (Elo), 0.9761 (Poisson) and 0.9764 (Dixon-Coles). Elo had the highest value of the three in 2021/22 and the lowest in 2022/23, so this does not show that Elo is truly the best model. Report: [M3 selection holdout](results/m3_selection_holdout.md). How it was run and checked: [verification note](docs/verification/2026-12-29_m3_holdout_evidence.md).
>
> The validation and holdout figures come from different seasons and differently configured models, so they are not directly comparable. No final-test result has been evaluated, no betting analysis has been performed, and nothing here shows calibration or profitability.
>
> **Data checks.** All 80 M1-A spot checks confirmed (2026-12-06). A date defect affecting 66 matches in 2019/20 was found after M1-A and is corrected through documented overrides (see `docs/verification/2026-12-06_2019-20_date_defect.md`).

## Implemented

| Component | What it does | Where |
| --- | --- | --- |
| Internal schema (M1 subset) | `team`, `team_alias`, `match`, `match_result` tables with provenance and licence tier on every row | `src/pla/schema/` |
| openfootball adapter | Downloads EPL results from [openfootball/football.json](https://github.com/openfootball/football.json) (public domain), 2010/11 onward, and maps them into the schema | `src/pla/ingest/openfootball.py` |
| Raw cache | Saves untouched source files with a SHA-256 manifest; re-uses them instead of downloading again | `src/pla/store/raw.py` |
| Validation report | Measures matches and teams per season against expected counts, missing and duplicate fixtures, unresolved team names, missing half-time scores and kickoff times | `src/pla/validation/report.py` |
| Structural date checks | Checks each season's calendar: season window (overridable per season), matches before the season's opening fixtures or after a team's final-round match, same-day clashes, consecutive-day matches, long gaps, round labels without a number, and a secondary diagnostic for fixtures brought far forward. Date errors stop `pla validate` from writing processed tables; warnings are listed for review | `src/pla/validation/dates.py`, `configs/competition.yaml` |
| Date corrections | Applies documented date overrides after parsing, keeping `match_id` and the source date (`match_date_source`), and refusing any override that no longer matches its source record and raw-file hash | `src/pla/corrections.py`, `configs/date_overrides.csv` |
| M1-A spot check | 80 matches sampled reproducibly and checked against official Premier League match pages; all 80 confirmed | `scripts/m1a_sample.py`, `scripts/validate_m1a_results.py`, `docs/verification/` |
| Forecast metrics (M2.1) | 1X2 log loss (sole primary and model-selection metric), RPS, Brier score and accuracy (secondary), computed per match with strict input validation and arithmetic-mean aggregation; infinite log losses are counted, never hidden. Definitions: `docs/metrics.md` | `src/pla/evaluation/` |
| Evaluation framework (M2.2) | Validates forecast tables, matches them one-to-one with an explicit scope of development matches, enforces the final-test lock and the point-in-time cutoff, scores them with the M2.1 metrics and compares two runs match by match; canonical data and configuration hashes for provenance. No models or forecasts yet. Definitions: `docs/evaluation.md` | `src/pla/evaluation/` |
| Licence gate | A source disabled in `configs/sources.yaml` cannot be ingested | `src/pla/pipeline.py` |
| Walk-forward experiments (M2.3) | Chronological driver forecasting each match date from strictly earlier results only, with a five-field target interface; uniform and historical base-rate baselines; shared leakage checks for every model; season roles (2010/11 burn-in, 2011/12 to 2020/21 validation, 2021/22 and 2022/23 selection holdout); atomic, verified run records and index; experiments read only burn-in and validation results, from per-season files published by `pla validate`, and never open selection-holdout or final-test results. Definitions: `docs/experiments.md` | `src/pla/evaluation/walk_forward.py`, `src/pla/models/`, `src/pla/experiments/` |
| Elo (M2.4) | Davidson Elo with home advantage and draws from the historical base rates, season regression and promoted-team rules; a season-ahead version whose configuration for each season is chosen from earlier seasons only; saved, verifiable selection records. Results: `results/m2.4_davidson_elo.md`. Definitions: `docs/experiments.md` | `src/pla/models/elo.py`, `src/pla/experiments/selections.py`, `scripts/elo_benchmark.py` |
| Goals models (M3) | Time-weighted, penalised Poisson model of goals, and a simplified two-stage Dixon-Coles version (not the joint fit), with a specialised NumPy solver that stops on any numerical failure. Checked against SciPy and 50-digit reference values. Results: `results/m3_goals_models.md`. Definitions: `docs/experiments.md` | `src/pla/models/goals.py`, `src/pla/models/goals_core.py`, `src/pla/models/goals_season_ahead.py`, `scripts/goals_references.py`, `scripts/goals_benchmark.py` |
| Uncertainty intervals (M2.4) | For paired log-loss differences over the ten validation seasons: a season-level Student t interval (primary) and a match-week block bootstrap (sensitivity check), with saved, verifiable comparison records and simulated coverage checks. Definitions: `docs/evaluation.md`, `docs/experiments.md` | `src/pla/evaluation/uncertainty.py`, `src/pla/experiments/comparisons.py`, `scripts/interval_simulations.py` |
| Command line | `pla ingest openfootball`, `pla validate openfootball`, `pla run`, `pla runs list / show / verify / compare / recheck / select / diagnose / calibration`, `pla over-under run / show / recheck / compare`, `pla holdout freeze / open / forecast / score / recheck / verify / show` | `src/pla/cli.py`, `src/pla/experiments/commands.py`, `src/pla/experiments/over_under_commands.py`, `src/pla/experiments/holdout_commands.py` |
| Selection holdout (M3) | The procedure that freezes the three finalists, opens the holdout once, forecasts both seasons in date order and scores all finalists together. All three were scored jointly, once, the rule selected Davidson Elo v1, and the official recheck reproduced every forecast and score exactly. Results: `results/m3_selection_holdout.md`. Definitions: `docs/experiments.md` | `src/pla/experiments/holdout.py` |
| Goals evaluation tools (M3) | Selection records and comparison roles for the goals models; exact replay of the fit behind stored forecasts; reliability tables per outcome; a separate over/under 2.5 experiment. Results: `results/m3_goals_models.md` | `src/pla/experiments/`, `src/pla/evaluation/calibration.py`, `src/pla/evaluation/over_under.py`, `src/pla/models/over_under.py` |
| Tests | No provider data downloaded and no network requests made during tests. Match data in tests is synthetic; some tests also read the project's own configuration (`configs/team_aliases.csv`, `configs/date_overrides.csv`, `configs/competition.yaml`) and the 2019/20 date re-verification record in `docs/verification/` | `tests/` |

## Planned

| Milestone | What | Status |
| --- | --- | --- |
| M2 | Walk-forward evaluation harness; uniform and base-rate baselines (M2.3); Elo baseline and uncertainty intervals (M2.4) | Done |
| M3 | Poisson and two-stage Dixon-Coles goals models for 1X2 and Over/Under 2.5 | Done (D-072): Davidson Elo v1 selected for 1X2 on the selection holdout; official recheck passed; the final test remains locked |
| M4 | Licensed odds ingestion, de-margining, closing-line value | Not started |
| M5 | Machine-learning comparison against the best statistical model | Not started |
| M6 | Corners | Not started |
| M7 | Prospective paper tracking (no real money) | Not started |
| M8 | Player shots and shots on target | Not started |
| M9 | Dashboard | Not started |

## Setup (Windows 11, PowerShell)

> On Windows 11 (2026-12-28), all 2456 tests passed in the project's uv environment (`.venv`), and `ruff check` / `ruff format --check` passed. On 2026-12-06, `pla ingest openfootball` (from the cached raw files) and `pla validate openfootball` also ran on Windows: 66 date overrides applied, no date errors or warnings.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) (one-time):
   `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
2. In the repository folder, create the isolated Python 3.11 environment and install pinned dependencies:
   `uv sync --python 3.11`
   This creates `.venv\` inside the project. It does not touch any other Python installation or project.
3. Run the tests: `uv run pytest`
4. Build the dataset (downloads 16 small JSON files, 1,824,034 bytes in total (about 1.8 MB), from GitHub):
   `uv run pla ingest openfootball`
   `uv run pla validate openfootball`
   The report is written to `data\processed\validation_report.md`.

macOS and Linux use the same commands.

**Continuous integration.** Tests use synthetic match data and the project's own configuration files. The test suite does not download provider data or make network requests. CI runs linting, formatting checks and tests on Windows and Linux, using GitHub Actions (`.github/workflows/tests.yml`) on every push and pull request. First verified on 2026-12-06: [run 47666996464](https://github.com/JaqSteele/premier-league-analytics/actions/runs/47666996464) passed on both `ubuntu-latest` and `windows-latest` for commit `4fe7d06`, including linting, formatting checks and all 30 tests. On 2026-12-29, [run 52424776427](https://github.com/JaqSteele/premier-league-analytics/actions/runs/52424776427) passed on both systems for commit `0120cb6`, with all 2,456 tests.

## Data and licensing

Data is never committed; `data/` is git-ignored. Only public-domain data is ingested at present. Per-source permissions, and which sources are disabled and why, are in [DATA_LICENSING.md](DATA_LICENSING.md).

Known data limitations (current source):

- Kickoff times are given without a time zone, so `kickoff_utc` is left empty rather than guessed.
- The source does not record when results became available, so `result_known_at_utc` is empty. Until it is, features may only use matches on strictly earlier dates.
- Half-time scores are missing for goalless matches (the source omits them).
- The source dates 66 matches of 2019/20 a year early (Matchdays 32 to 38, July 2020 recorded as July 2019). They are corrected through `configs/date_overrides.csv`, with the official Premier League page for each; the source date is kept in `match_date_source`.

## What this project does not do

- No real-money betting and no automated bet placement.
- No raw or restricted data, credentials or API keys in this repository.
- No claim of profitability.

## Project documents

`docs/charter.md`, `docs/research_questions.md`, `docs/metrics.md`, `docs/evaluation.md`, `docs/experiments.md`, `docs/schema.md`, `docs/decisions/decision_log.md`, `docs/open_questions.md`. Research reports are in `results/`, and verification notes in `docs/verification/`.

## Licence

Code: MIT (see [LICENSE](LICENSE)). Data is **not** covered by this licence; each source keeps its own terms.
