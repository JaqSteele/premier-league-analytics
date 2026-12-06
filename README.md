# premier-league-analytics

A research project that estimates probabilities for English Premier League outcomes and events, and evaluates how well calibrated those probabilities are. Whether they reveal persistent differences from betting-market prices is a hypothesis to be tested later, not an assumption or an objective.

> **Status: milestone M1 (data foundation).** Cross-platform CI (Windows and Linux) verified on 2026-12-06. No model, feature, prediction or betting analysis exists yet.

## Implemented

| Component | What it does | Where |
| --- | --- | --- |
| Internal schema (M1 subset) | `team`, `team_alias`, `match`, `match_result` tables with provenance and licence tier on every row | `src/pla/schema/` |
| openfootball adapter | Downloads EPL results from [openfootball/football.json](https://github.com/openfootball/football.json) (public domain), 2010/11 onward, and maps them into the schema | `src/pla/ingest/openfootball.py` |
| Raw cache | Saves untouched source files with a SHA-256 manifest; re-uses them instead of downloading again | `src/pla/store/raw.py` |
| Validation report | Measures matches and teams per season against expected counts, missing and duplicate fixtures, unresolved team names, missing half-time scores and kickoff times | `src/pla/validation/report.py` |
| Licence gate | A source disabled in `configs/sources.yaml` cannot be ingested | `src/pla/pipeline.py` |
| Command line | `pla ingest openfootball`, `pla validate openfootball` | `src/pla/cli.py` |
| Tests | No provider data downloaded and no network requests made during tests. Match data in tests is synthetic; one test also reads the project's own team-alias mapping (`configs/team_aliases.csv`) | `tests/` |

## Planned

| Milestone | What | Status |
| --- | --- | --- |
| M2 | Walk-forward evaluation harness; uniform, base-rate and Elo baselines | Not started |
| M3 | Poisson and Dixon-Coles goal models for 1X2 and Over/Under 2.5 | Not started |
| M4 | Licensed odds ingestion, de-margining, closing-line value | Not started |
| M5 | Machine-learning comparison against the best statistical model | Not started |
| M6 | Corners | Not started |
| M7 | Prospective paper tracking (no real money) | Not started |
| M8 | Player shots and shots on target | Not started |
| M9 | Dashboard | Not started |

## Setup (Windows 11, PowerShell)

> On Windows 11 (2026-12-06), `uv run pytest` passed all 30 tests and `ruff check` / `ruff format --check` passed. The Windows ingestion and validation commands have not yet been run.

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

**Continuous integration.** Tests use synthetic match data and the project's own configuration files. The test suite does not download provider data or make network requests. CI runs linting, formatting checks and tests on Windows and Linux, using GitHub Actions (`.github/workflows/tests.yml`) on every push and pull request. First verified on 2026-12-06: [run 47666996464](https://github.com/JaqSteele/premier-league-analytics/actions/runs/47666996464) passed on both `ubuntu-latest` and `windows-latest` for commit `4fe7d06`, including linting, formatting checks and all 30 tests.

## Data and licensing

Data is never committed; `data/` is git-ignored. Only public-domain data is ingested at present. Per-source permissions, and which sources are disabled and why, are in [DATA_LICENSING.md](DATA_LICENSING.md).

Known data limitations (current source):

- Kickoff times are given without a time zone, so `kickoff_utc` is left empty rather than guessed.
- The source does not record when results became available, so `result_known_at_utc` is empty. Until it is, features may only use matches on strictly earlier dates.
- Half-time scores are missing for goalless matches (the source omits them).

## What this project does not do

- No real-money betting and no automated bet placement.
- No raw or restricted data, credentials or API keys in this repository.
- No claim of profitability.

## Project documents

`docs/charter.md`, `docs/research_questions.md`, `docs/schema.md`, `docs/decisions/decision_log.md`, `docs/open_questions.md`.

## Licence

Code: MIT (see [LICENSE](LICENSE)). Data is **not** covered by this licence; each source keeps its own terms.
