# Walk-forward experiments (M2.3)

How models are run chronologically, what they may see, how leakage is checked, how runs are stored and how they are inspected. Code: `src/pla/evaluation/walk_forward.py`, `periods.py`, `targets.py`; `src/pla/models/`; `src/pla/experiments/`. Decisions: D-023, D-032 to D-071. Scoring and comparison use the M2.2 framework unchanged (`docs/evaluation.md`).

M2.3 contains two baselines only. M2.4 adds Elo and uncertainty intervals. Its results on the validation seasons, and the Elo configuration frozen for M3, are in `results/m2.4_davidson_elo.md`. M3 adds two goals models with their selection, comparison, diagnostics, over/under and calibration tools. Their results on the validation seasons are in `results/m3_goals_models.md`, and those of the three finalists on the selection holdout are in `results/m3_selection_holdout.md`. Every run on real data is a separate, explicitly approved step.

## Season roles (D-032)

| Role | Seasons | Use |
| --- | --- | --- |
| Burn-in | 2010-11 | History only; never scored |
| Validation | 2011-12 to 2020-21 | All M2.3/M2.4 development, tuning and comparison |
| Selection holdout | 2021-22, 2022-23 | History like any earlier season; never scored until M3 opens it once, with a recorded opening, to choose among pre-registered finalists |
| Final test (locked) | 2023-24 onwards | Unchanged (D-014, D-024) |

The M2.3 walk-forward driver, run storage and commands score only validation seasons; they offer no route to score the burn-in season or the holdout. M2.2's general evaluation functions (`build_scope`, `align`, `evaluate`) do not apply season roles and can still score any development scope if called directly; final-test seasons remain locked by M2.2 itself. The driver has no option to score the holdout; M3 adds the formal opening procedure, after which the holdout is evaluated chronologically, with earlier holdout results available as history for later holdout dates.

## Data available to experiments (D-036)

Four things are kept apart:

- **Data preparation.** `pla validate` reads every result, as it always has, validates them and publishes the combined `match_result.parquet` (kept for M2.2) and one file per season in `data/processed/match_result_by_season/`, with a manifest (row counts, file hashes, and the hash of `match.parquet`). The per-season files are written into a temporary directory, read back and checked (complete, no duplicates, every row in its own season's file), then moved into place. If no set exists yet, that is one directory rename. If a set already exists, it takes two renames: the existing directory is renamed to a backup, then the new directory is renamed into place, and the backup is deleted. Between those two renames there is a brief window in which `match_result_by_season/` does not exist. An ordinary exception is rolled back (the temporary directory is removed and the previous set restored), but a process or machine crash between the two renames is not covered: it can leave no published set (the backup remains as a hidden `.old-` directory) until `pla validate` is run again. The experiment loader then fails safely, with a missing-manifest error. This is acceptable for the single-user workflow; it is not a single atomic replacement.
- **Experiments (M2.3).** `pla run` and `pla runs compare` load data only through `load_validation_data` (`src/pla/experiments/data_access.py`). It opens `match.parquet` (fixture details, no scores, filtered to permitted seasons; its bytes are hashed to check it matches the manifest), the manifest, and exactly the 11 result files for 2010-11 (burn-in) to 2020-21 (validation). It never opens the combined result file or any selection-holdout or final-test result file, so those results are neither decoded nor loaded; those seasons are absent from the experiment data. Season roles are checked before any data is read.
- **Selection-holdout opening (M3).** `load_holdout_data` (`src/pla/experiments/holdout.py`) is the only experiment loader that opens the two holdout result files. The shared reading code, `read_seasons`, itself refuses any season after 2020-21 before it opens a file, unless it is given the verified, published opening. The opening allows only its own data folder, seasons and frozen data. The combined file and final-test files are never opened. See "Selection holdout" below.
- **Final-test protection.** Unchanged (D-014, D-024): locked in M2.2, and never opened by the experiment loader.

Every validation forecast uses only results dated before its match, all within 2010-11 to 2020-21 (D-022's season window ends each season by 31 July), so the restricted data gives exactly the same validation histories, forecasts and scores as the full development data. What changes is the data snapshot: an experiment snapshot covers burn-in and validation data only, and the run manifest's configuration records `data.result_seasons` and `data.result_access` (`burn_in_and_validation_only`), so it cannot be confused with a snapshot of the full development data. This does not mean protected results have never been read: data preparation reads them.

## Walk-forward driver (D-023)

`run_walk_forward(forecaster, data, scope, run_id=..., git_commit=None, git_dirty=None)`:

1. checks that every season and match of the scope is a validation season (`check_scorable`);
2. groups the scope's matches by `match_date` and processes the dates in ascending order;
3. for each date D: `history_before(data, D)` (development matches dated strictly before D, and their results) and `make_targets(data, D's matches, D)`; one call `forecaster.predict(history, targets)` forecasts all of D's matches together;
4. sets `information_cutoff_date = D − 1 day` for each forecast. This is the latest date whose results were permitted, not the latest date present in the history: it is defined for an empty history and never implies that same-day results were available;
5. passes the forecasts through `validate_forecast_table`, `align` (which re-checks coverage, the final-test lock and every cutoff), a `RunManifest` and `evaluate`.

A model that raises, returns the wrong shape, non-numeric values or invalid probabilities stops the run with a `WalkForwardError` naming the model and date. There are no retries, fallback probabilities or partial results, and nothing is saved. The run configuration recorded and hashed in the manifest is `{"data": {"result_seasons": [...], "result_access": ...}, "model": <model config>, "walk_forward": {"driver_version": "1", "cutoff_rule": "match_date_minus_1_day", "batching": "match_date"}}`. `data.result_seasons` lists, in order, the seasons of the development data passed to the driver, that is, the seasons whose results were loaded. `data.result_access` is `burn_in_and_validation_only` if all of them are burn-in or validation seasons (as with `load_validation_data`), and `includes_other_seasons` otherwise (for example, development data from M2.2's `load_development_data`, which includes the selection holdout) (D-036).

## What a model sees (D-033)

A model implements `model_id`, `model_version`, `config()` and `predict(history, targets)` (`pla.models.base.Forecaster`). It receives only:

- `History`: development matches dated strictly before D (with their pre-match fields and status) and their results;
- `Targets`: for each match on D, `match_id`, `season`, `match_date`, `home_team_id`, `away_team_id`. No scores, no `status` (which shows whether a match was played), nothing else.

`match_date` is the date actually played, after any rescheduling, as everywhere in the dataset (D-021): a model knows the date the fixture took place, but nothing about its result.

Models must be stateless and deterministic (D-033, D-038): `predict` depends only on the configuration, `history` and `targets`; no file reads, global or cached state, or randomness.

## Baselines (D-034)

**Uniform** (`uniform`, version 1, no configuration): 1/3 for each outcome. A reference point; its log loss is ln 3.

**Historical base rate** (`base-rate`, version 1): with n_k the count of outcome k among all results in the history (pooled across seasons, an expanding window) and N their total,

p_k = (n_k + α/3) / (N + α), α = 3,

one pseudo-count per outcome. It keeps every probability strictly positive (so log loss cannot be infinite) and pulls estimates towards uniform when the history is small; with an empty history the forecast is exactly uniform. α is fixed by D-034 and is not a tuning parameter: any other configuration is rejected. Every match on a date gets the same probabilities. Known limitation: a pooled rate adapts slowly to changes such as the fall in home advantage in the 2020-21 season played without crowds.

## Elo (D-038 to D-041, D-044, D-045, D-049)

Code: `src/pla/models/elo.py`. Results: `results/m2.4_davidson_elo.md`.

**`elo`** (version 1) has one configuration, `{"k", "c", "delta"}`, from the approved grid: K in {10, 20, 30, 40}, c in {0.5, 0.75, 1}, Δ in {0, −75}. The default is K = 20, c = 0.75, Δ = −75. For ratings r_h and r_a:

- θ = (r_h − r_a)·ln(10)/400 + η, and P(home) : P(draw) : P(away) = e^(θ/2) : ν : e^(−θ/2);
- η = ln(p_H/p_A) and ν = p_D/√(p_H·p_A), from the smoothed base rates (D-034) of all results before the date;
- E = P(home) + P(draw)/2; the home team gains K(S − E) and the away team loses it, with S = 1, ½ or 0.

**Replay.** Every `predict` call rebuilds the ratings from the first match in the history, date by date: all of a date's forecasts first, then its updates. A match without a result changes no rating but shows that its teams belong to the season.

**New season.** On the first date of a season, a team from the previous season starts at 1500 + c·(r − m), with r its final rating and m the mean final rating of *all* that season's teams, relegated ones included. Any other team starts at 1500 + Δ, including one that returns after a season away. Starting ratings depend only on the previous season, so ratings before a date are identical, bit for bit, however much history follows. A missing season, seasons out of order, two seasons on one date or a team playing twice on one date stops the run.

**Link to the base rate.** With K = 0 and Δ = 0 the forecasts equal the base-rate baseline for any c. K = 0 is available to tests only.

**`elo-season-ahead`** (version 1) is configured by a schedule with one approved configuration for each of the ten validation seasons; 2011-12 must have the default. It uses only the entry of the target's season, for the whole replay, so its forecasts equal those of the matching `elo` run exactly. Its configuration can also name the selection record the schedule came from (id and content hash). That is provenance only and never affects a forecast.

## Goals models (D-051 to D-056)

Code: `src/pla/models/goals.py` (configuration, teams, models) and `goals_core.py` (mathematics). Where the design came from: `docs/verification/2026-12-27_m3_stage_a_design.md`. How the real runs were made: `docs/verification/2026-12-28_m3_stage_d_evidence.md`.

**`poisson`** (version 1). For home team i and away team j, log λ = b + h + a_i − d_j and log μ = b + a_j − d_i. For each date D the parameters minimise

Σ w (λ − x log λ + μ − y log μ) + (κ/2) [Σ (a_i − m_i)² + Σ (d_i − m_i)²], w = 0.5^((D − date played)/H), κ = 1/σ²

over all earlier results. b and h are not penalised. The objective is a sum, so shrinkage weakens as weighted matches accumulate. The two rates give the 1X2 probabilities of independent Poisson goals.

**`dixon-coles-2s`** (version 1) uses the same rates, then estimates ρ with those rates held fixed. ρ moves probability c = ρλμe^(−λ−μ) between 0-0, 0-1, 1-0 and 1-1: both wins gain c and the draw loses 2c. This is a simplified plug-in estimator. It is **not** the jointly fitted Dixon-Coles model, and neither consistency nor equivalence to it is claimed. ρ must keep all four factors non-negative for every ordered pair of teams in the history or the targets. If no 0-0, 0-1, 1-0 or 1-1 has been seen, ρ = 0.

**Configuration:** `{"half_life_days", "sigma", "delta"}`, with H in {180, 365, 730, 1460}, σ in {0.10, 0.15, 0.22}, δ in {0, 0.10}; default 365, 0.15, 0.10. The recorded configuration adds the fixed settings (weight reference, offset rule, solver and ρ rule versions, omitted mass, rate range).

**New teams.** m = −δ in a team's first season after an absence of at least a season, otherwise 0; nobody is new in the first season. Every team of the history stays in the fit, and a returning team's old matches keep their weights. Two accepted limitations: the offset ends abruptly when the next season starts, and a returning team among a date's targets slightly changes that date's other forecasts. The order of the targets and further fixtures between known teams change nothing.

**Failures stop the run.** There is no fallback, clipping or rescaling: no home or no away goals in the history, a gap in the seasons, a fit or ρ search that does not meet its rule (D-053, D-054), a target rate outside [1e-6, 50], or probabilities that are not finite, positive, at most 1 and summing to 1 within 1e-12.

**From rates to probabilities (D-055).**

1. *Mathematics:* sums over all scores, plus the ρ correction.
2. *Direct values:* the same sums in floating point. They are intermediate: rounding can take an almost certain win about 1e-14 above 1. They must be finite and positive and sum to 1 within 1e-12.
3. *Stable complement:* if the two smaller values total less than 1e-6, they are kept and the largest becomes 1 minus their sum. The 1e-6 is a fixed numerical constant, not a tuning parameter. None of the forecasts for the invented leagues used in the checks reaches this rule.
4. *Final validation:* every value finite, positive and at most 1, and the sum within 1e-12 of 1. Exactly 1 is allowed while the others are positive.

The upper limit is not applied in step 2, because the values above 1 there are exactly the ones step 3 replaces. Nothing is clipped or rescaled.

**Diagnostics.** `fit_goals(history, targets, parameters, estimate_rho=...)` is a pure function that returns an immutable `GoalsFit`: strengths, target rates, solver diagnostics, and ρ with its interval, status and slope. Forecasts are calculated from that object only, and the models keep nothing. A later replay command can therefore call the same function and describe exactly the fit behind a stored forecast.

**Over/under 2.5.** `under_over_25(lam, mu)` in `goals_core.py` gives both probabilities. At fixed rates ρ does not change them. Below a total rate of 1 P(over) is calculated directly and P(under) is its complement; from 1 upwards it is the other way round. For total rates below about 1e-5, P(under) is exactly 1 while P(over) stays positive. The Stage C forecast format must therefore store both probabilities, and neither may be reconstructed only as 1 minus the other (D-058).

**Reference values.** `tests/references/goals_references.json` holds 27 whole fits, 40 ρ problems and 120 probability cases, made with SciPy 1.17.1 and mpmath 1.4.1 by `scripts/goals_references.py`. `goals_extreme_references.json` adds 265 outcome and 14 over/under cases at lopsided and very small rates, from the same script. Neither library is a project dependency.

**`poisson-season-ahead`** and **`dixon-coles-2s-season-ahead`** (version 1, D-061) are configured by a schedule with one approved configuration for each of the ten validation seasons; 2011-12 must have the default. For each date they use the entry of the target's season for the whole history, through the same code as the fixed models, so their forecasts equal those of the matching fixed run exactly. The configuration can name the selection record, as provenance only.

## Selection holdout (D-060, D-068 to D-071)

The commands were tested on invented data only and accepted after an independent review (2026-12-28; archive `m3-holdout-infrastructure-review-v2.zip`, SHA-256 `e56a0bd2e2b15f6ac67859aea8a884972a0d43c76dc62752420b97cd0c8a6fbe`).

**Status (2026-12-29): all three finalists scored jointly; Davidson Elo v1 selected; official recheck passed. M3 is complete and formally closed (D-072).** Report: [`results/m3_selection_holdout.md`](../results/m3_selection_holdout.md). Evidence: [`docs/verification/2026-12-29_m3_holdout_evidence.md`](verification/2026-12-29_m3_holdout_evidence.md).

- **D-071 is complete and independently accepted.** The published code reproduced the 3,800 validation forecasts of each of the three finalists exactly, with zero probability differences.
- **The formal freeze record is published and accepted:** `experiments/holdout/freeze.json`, SHA-256 `5004356c1c9d051cdc3150511b0550f06245718f8833e324412cb43189aa7699`. The frozen source commit is `e491b1aaf9708d6e4b6d4d1b20414a031f17a4bf`.
- **The one-time opening record has been created and accepted:** `experiments/holdout/opening.json`, SHA-256 `68bd3885a7615f84a8e9df7c2a1f738ad42670ed06b6a0c58607611bdce7ff90`. It permits the controlled steps below, but each of them still needs a separate approval. There is no second opening.
- **All three finalists are forecast, and their records are accepted:** 760 forecasts each, 380 per season, 2,280 in total. For this, the authorised forecasting command read the selection-holdout results once, on 2026-12-29. The records are `experiments/holdout/forecasts/<model>/forecast.json`, with SHA-256 `7b63982d31bdc5357d08f24c995edbc436add3c5ac86e23622071ab91b20097c` (`elo`), `7854879b9fabb18b2a0761089eed8bed5f2803a4a40a953507ae564bc5dafe71` (`poisson`), `b90fafdb97badef9f00c12b74a3b037f04a9d919ce9f74e1a1e9caaf59df9519` (`dixon-coles-2s`).
- **The holdout is scored, and the result is accepted:** `experiments/holdout/result.json`, SHA-256 `1855293da57cc830353c1c0ac144b9e304d927115ee229061972ece699e9225c`. `pla holdout score` ran once, on 2026-12-29, for all three finalists together, on the 760 matches of 2021-22 and 2022-23.
- **Formal selection (D-060): Davidson Elo v1.** It had the lowest mean 1X2 log loss over all 760 matches. There was no exact tie and no infinite log loss. Its frozen configuration is K = 20, c = 1.0, delta = -75, alpha = 3, Davidson draws, initial rating 1500 and scale 400.

  | Finalist | Log loss, both seasons | 2021-22 | 2022-23 |
  |---|---|---|---|
  | Davidson Elo v1 | 0.969724073595707 | 0.960597 | 0.978852 |
  | Poisson | 0.9761448929410175 | 0.951393 | 1.000897 |
  | Dixon-Coles (two-stage) | 0.9764036635623418 | 0.951370 | 1.001437 |

  These holdout scores of fixed configurations are not directly comparable with the season-ahead scores on the validation seasons.
- **The order differed between the seasons.** Elo had the highest log loss of the three in 2021-22 and the lowest in 2022-23. Two seasons are few, and no interval or test was calculated. The selection follows the rule fixed in advance. It does not show that Elo is truly the best model, or how it will do on the final test.
- **Checks:** a separate check of the recorded aggregates passed (format, hashes, rule, seasonal means and differences). It did not score any match again.
- **Official recheck passed.** `pla holdout recheck` ran once, on 2026-12-29, at commit `0120cb6`. It forecast and scored everything again and reported every forecast and every score as reproduced exactly. It ran on the original computer and stored nothing except journal entries.
- **The final test remains locked.** No procedure to open it exists, and M3 does not authorise one.
- **Rules for a joint final evaluation are in force (D-073, Accepted 2026-12-29).** They cover the participants, the primary comparison, a readiness decision by 30 June 2027, and separation from other projects. They do not authorise an opening. Prior exposure to protected seasons outside this project is disclosed in [`docs/verification/2026-12-29_prior_exposure_statement.md`](verification/2026-12-29_prior_exposure_statement.md).

| Step | Command | Refused unless |
| --- | --- | --- |
| Freeze | `pla holdout freeze` | The source is clean and published; every stored run and selection verifies; the three finalists equal the approved plan in the code; their model and evaluation files are unchanged since their validation runs; the data are those of the validation runs; there was never a freeze before |
| Open | `pla holdout open` | The freeze is published once and unchanged; its exact file hash, the approver, the approval and a fixed confirmation phrase are given; there is no trace of an earlier opening in the files, the Git history or the local journal |
| Forecast | `pla holdout forecast` | The opening is published and its exact file hash is given; the source, lock file, data, software versions and thread setting are the frozen ones |
| Score | `pla holdout score` | All three forecast records are published once and unchanged, all files have the recorded hashes, and every forecast passes the checks of scope, coverage, probabilities and cutoff; scoring was never completed before |
| Recheck | `pla holdout recheck` | As for scoring, and `result.json` is published, unchanged and committed exactly once. It forecasts and scores again, compares every value and stores nothing |

**Approval chain.** Each command checks one approved hash at most. The other records follow from it.

| Command | Approved hash it needs | Must already be published on `main`, committed once and unchanged | Writes |
| --- | --- | --- | --- |
| `freeze` | None. The approved plan is in the published source | Source, selections and validation runs (published and unchanged; "once" is not checked) | `freeze.json` |
| `open` | SHA-256 of the file `freeze.json`, and the approver, the approval and the fixed phrase | `freeze.json` | `opening.json` |
| `forecast` | SHA-256 of the file `opening.json` | `freeze.json`, `opening.json` | The missing forecast tables and records |
| `score` | SHA-256 of the file `opening.json` | The above, and the three `forecast.json` | `result.json` |
| `recheck` | SHA-256 of the file `opening.json` | The above, and `result.json` | Nothing except the journal |
| `verify`, `show` | None. Read-only, and they also work on unpublished records | Nothing | Nothing |

The opening names the hash of its freeze, so its own hash covers the freeze too. Forecast records and the result have no approved hash: they follow by calculation from the approved opening, they can be published only once, and `recheck` recalculates them. Further approval records would add no protection.

| The commands enforce | Only the owner's approval process can ensure |
| --- | --- |
| The given hash is that of the published record | That the hash was given to the operator as an approval, after a review |
| An approver, an approval text and the phrase are present | That this person exists and really approved. The text is stored, not verified |
| A record is on `main`, unchanged and committed once | That each commit and push of a record was approved |
| The order of the steps, one opening, one completed scoring | That nobody bypasses the commands, deletes the journal or rewrites the history |
| Frozen source, data, versions and evidence are unchanged | What happens after a refusal that ends the procedure |

"Published" means that the record is in the commit that is both `HEAD` and the remote's `main`, which is asked from the remote itself. No command commits or pushes.

**Finalists and plan.** `PLAN` in `src/pla/experiments/holdout.py` names the three finalists in tie-breaking order, with their parameters and the hashes of their selection and validation run. The commands have no option for another model, season, folder or a dirty tree.

**Forecasts.** Each finalist forecasts both seasons date by date through `forecast_by_date`, the same step as in `run_walk_forward`, from 2010-11 onwards. Earlier holdout results are history for later dates. A forecast record holds identities and hashes, and no score.

**Rule.** The lowest mean log loss over both seasons together is chosen, without rounding. Exact ties go to Elo, then Poisson, then Dixon-Coles. A finalist with an infinite log loss cannot be chosen; if every finalist has one, no model is chosen. The result shows both seasons and all three paired differences, without intervals and without a claim that the chosen model is truly best.

**Interruption.** A forecast is stored in one step or not at all. Running `forecast` again checks complete forecasts and makes only the missing ones. A lost forecast file is restored only if the new one is identical. Any other difference stops the procedure, and the decision goes to the owner. The holdout still counts as opened.

**Scoring states.** The complete result is first saved in `artifacts/`, then its hash is written to the journal, and then the file becomes `result.json`.

| State | Meaning | `score` | `recheck` |
| --- | --- | --- | --- |
| Interrupted | An attempt ended before its result was ready | Runs again. If the earlier attempt left scores behind, the new ones must be identical | Refused |
| Result ready | The journal has the hash and the saved result still has it, but the file was not yet moved | Moves exactly this file. Nothing is scored again | Refused |
| Scored | `result.json` exists and has the hash in the journal | Refused | Allowed after publication |
| Evidence missing | Scoring was completed, but the result is gone or changed | Refused, and so is `forecast`. The owner decides. The exact original file may be restored | Refused |

If the journal has no finished forecast run, `score` refuses, because an earlier scoring cannot be ruled out. Running `forecast` checks the stored forecasts and adds that entry. The journal is a local file: someone who deletes the unpublished result and the journal, and then runs `forecast` and `score`, can score again. The commands cannot detect that. Publishing the result directly after scoring closes this gap.

**Files** in `experiments/holdout/`: `freeze.json`, `opening.json`, `forecasts/<model>/forecast.json` and `result.json` are committed. The forecast tables, the journal of all attempts and the lock file stay in git-ignored `artifacts/` folders. `pla runs verify` also checks these records.

**Limits.** This is a procedural safeguard, not an irreversible security boundary. It cannot stop a person with the files from reading them, calling other code (M2.2's `load_development_data` can read holdout results), changing the safeguards or rewriting the history. The freeze pins the whole `src` folder, so a correction of any source file after the freeze ends the procedure.

## Leakage: structure and checks

**Enforced by structure** (the code makes these impossible through the public interfaces): final-test results never enter `DevelopmentData`; `History` holds only matches dated before D; `Targets` has exactly the five pre-match fields; the driver chooses the dates, history, targets and cutoff; `align` re-checks every cutoff. Season roles are enforced by the M2.3 driver, run storage and commands, not by M2.2's general `evaluate`.

**Detected by tests** (`tests/leakage_checks.py`, run for every registered model by `tests/test_model_leakage.py`, on synthetic data through the real driver, with fixed teams and with promotion, relegation and returning teams):

| Check | Detects |
| --- | --- |
| `check_no_same_day_results` | Forecasts for date X changing when results dated exactly X are changed |
| `check_no_future_results` | Forecasts up to date X changing when results dated after X are changed or removed |
| `check_no_target_outcome_access` | A forecast changing when only its own match's result changes |
| `check_no_locked_results` | Final-test results accepted, or forecasts depending on the presence or content of final-test results |
| `check_inputs_are_restricted` | Targets with other fields; history containing same-day, later, target or final-test matches |
| `check_no_future_membership` | Forecasts on a season's first date depending on which teams appear later in it |
| `check_no_future_calendar` | Forecasts up to date X changing when every later match, played or scheduled, is removed (D-059) |
| `check_no_file_access` | Attempts to read files through the common routes patched during `predict` (not a complete sandbox; see below) |
| `check_deterministic` | Different forecasts from repeated runs or a reused instance |
| `check_stateless_across_dates` | Forecasts depending on the order of earlier calls |
| `check_cutoffs` | A cutoff other than the day before the match |

`check_no_same_day_results` and `check_no_future_results` are separate, so the two leaks are told apart; `check_no_future_calendar` is the only check that detects a model using just the dates or number of later matches, for example weights measured from a later date; `check_no_locked_results` checks both the presence and the content of final-test results; `check_no_file_access` blocks common file-reading routes (`open`, `pathlib`, pandas/pyarrow/NumPy readers, `load_development_data`, the M2.3 loader `load_validation_data`, the holdout loader `load_holdout_data`, the per-season manifest reader, `pla.store.tables.read_table`) during `predict`. It is not a sandbox: names bound before the call, other readers, native code, subprocesses, network and environment access are not covered. The perturbation checks change only in-memory tables, so they cannot detect real file reads. Negative-control models that leak on purpose are caught by the corresponding checks. `tests/test_holdout_leakage.py` repeats every check for the three finalists, and most negative controls, on the forecasting step of the holdout procedure. The checks are tests, not proofs: they detect leakage only through the routes they change. A model can pass them and still leak, for example through built-in knowledge of real results; code review remains necessary.

## Run records (D-035)

```
experiments/<run_id>/run.json                     committed: aggregate record, canonical JSON
experiments/<run_id>/artifacts/forecasts.parquet  git-ignored: the six-column forecast table
experiments/index.csv                             committed: one row per run
```

`run.json` (format `pla.experiment.run/1`) holds the evaluation record (`EvaluationResult.to_record()`: manifest with model identity, configuration and hash, git commit and dirty flag, creation time, software versions, metrics version and data snapshot hash; scope seasons, size and hash; overall and per-season metrics; infinite-log-loss match_ids), the walk-forward settings and dates, and the forecast file's path, SHA-256 and row count. It contains aggregate metrics and identifiers only: no scores and no per-match rows. The forecast file contains no outcomes; it is kept locally (`.gitignore`, consistent with `DATA_LICENSING.md` rule 1) so a run can be re-scored.

`index.csv` is rebuilt from all `run.json` files (the source of truth), sorted by creation time and run_id, with the record's SHA-256 in each row. `.gitattributes` stores `experiments/` byte-for-byte, so line-ending conversion cannot break canonical form or the hashes.

Integrity: a run is written into a temporary directory and renamed into place in one step; the index is written to a temporary file and moved into place. An existing run_id is refused, and nothing deletes or overwrites a run. A store with an invalid record refuses new runs and index rebuilds until it is fixed. Failed runs write nothing.

### What hashes, re-scoring and replay establish

- **File hash.** A forecast file that was changed without updating its recorded hash is detected.
- **Re-scoring** (`load_run_result`) shows that the stored evaluation summaries agree with metrics recalculated from the stored forecasts. It does not show that every individual forecast is the original one. Some changes keep the metrics: exchanging P(home) and P(away) of a drawn match changes neither log loss, RPS, Brier score nor accuracy, apart from rounding. Re-scoring cannot be relied on to find such a change.
- **Selection** uses log loss, so a change that keeps the relevant log losses can also pass the re-scoring of the 24 grid runs. Such a change does not alter which configuration is chosen.
- **Exact replay** (goals models, D-063) compares individual probabilities, but only for the date that is replayed. It says nothing about the run's other dates.
- **Limit.** Hashes tie files and records together. They do not authenticate them: someone able to alter forecasts and recalculate the recorded hashes can evade some of the structural and metric checks. Protection against deliberate, coordinated alteration is not claimed.

## Comparison records (D-043)

```
experiments/comparisons/<comparison_id>.json      committed: one saved comparison, canonical JSON
```

A record (format `pla.comparison.record/1`) holds aggregates only, for run A minus run B on every match of the ten validation seasons:

| Field | Contents |
| --- | --- |
| `record_format`, `comparison_id`, `created_at_utc`, `git_commit`, `git_dirty`, `environment` | Identity, and when and with what it was made |
| `role` | `primary` (`elo-season-ahead` minus `base-rate`), `secondary` (`elo-season-ahead` minus `uniform`) or `context` (anything else); set from the models, never chosen |
| `difference`, `run_a`, `run_b` | Direction, and for each run: id, model and version, configuration hash, git state, `record_sha256` (of `run.json`), `forecasts_sha256` (of the file) and `forecast_content_sha256` (of the forecasts without the run id, D-045) |
| `scope`, `data_snapshot_sha256`, `metrics_version` | Seasons, matches per season, total, scope hash; data; metric definitions |
| `metrics` | For each metric: role, better direction, status, mean difference overall and per season, and any infinite log losses |
| `intervals` | Estimand, status, and for each method its fixed settings, the variation it covers, its assumptions and its result |
| `autocorrelation` | Descriptive only (D-048): its definition, and for each lag the number of pairs and the value. Nothing else in the record depends on it |
| `conclusion` | Primary comparison only: result, sensitivity result, whether they agree, and the statement with D-046's condition. Otherwise null |
| `content_sha256` | Hash of the rest of the record |

Integrity is checked at three levels. Reading a record recalculates everything that follows from the record itself, including the t interval and the conclusion. `pla runs verify` also checks that the differences and hashes follow from the committed run records. `pla runs recheck` recalculates everything, bootstrap included, from the local forecast files and validation data. The content hash detects accidental changes; it is not a signature, so a deliberate change to the bootstrap limits or the autocorrelation is found only by `recheck` or in Git. Comparison ids follow the run-id rules and are never reused. Runs and comparisons have separate id lists, so one of each may share a name; `comparisons` is a reserved name that no run can use.

### Version 2 (M3, D-062)

Used whenever a goals model takes part; every other pair stays in version 1. The fields are the same, plus `role_meaning` and, for each run, `parameters` (fixed runs) and `selection` (season-ahead runs). The role follows from the ordered pair and cannot be supplied:

| A minus B | Role | Conclusion |
| --- | --- | --- |
| `dixon-coles-2s-season-ahead` − `elo-season-ahead` | `primary` | yes, worded as in D-046 |
| `poisson-season-ahead` − `elo-season-ahead` | `secondary` | no |
| `dixon-coles-2s-season-ahead` − `poisson-season-ahead` | `context`: mixes ρ with tuning when the configurations differ | no |
| `dixon-coles-2s` − `poisson`, same H, σ and δ | `same_configuration`: the effect of ρ alone | no |
| any other pair, reversed pairs included | `unplanned` | no |

A planned role (the first three) is refused unless both runs verify against the selections they name, with the forecasts of the chosen runs present. The same-configuration comparison reads two stored forecast files; no model is fitted.

## Selection records (D-041, D-045, D-050)

```
experiments/selections/<selection_id>.json        committed: one selection, canonical JSON
```

A record (format `pla.selection.record/1`) is made from exactly 24 stored `elo` runs, one per approved configuration, all from one clean commit with the same scope, data snapshot and metric version:

| Field | Contents |
| --- | --- |
| `record_format`, `selection_id`, `created_at_utc`, `git_commit`, `git_dirty`, `environment` | Identity, and when and with what it was made |
| `rule` | The selection rule in words, fixed |
| `runs_git_commit`, `scope`, `data_snapshot_sha256`, `metrics_version` | What the 24 runs have in common |
| `runs` | In tie-breaking order, for each run: id, parameters, model version, configuration, record, forecast-file and forecast-content hashes, and the log loss of each validation season |
| `season_ahead` | For each validation season: the eligible earlier seasons, all 24 scores, the lowest, any tied runs, the chosen run and parameters, and which of K, c and Δ are at an edge of the grid. 2011-12 has basis `default` and no evidence |
| `frozen` | The same for all ten seasons together: the configuration for M3. Marked as a tuning score, not an estimate of performance |
| `content_sha256` | Hash of the rest of the record |

A score is the unweighted mean of the eligible seasons' log losses stored in the run records. Exactly equal scores go to the smaller K, then the smaller c, then the Δ nearer 0. Δ is always reported at an edge: its approved grid has only two values, so this says nothing about whether the grid is wide enough. For K and c it might.

**Provenance of the season-ahead run.** `pla run` accepts `elo-season-ahead` only with `--selection ID`. The run's recorded configuration then names that selection by id and content hash. Before anything is run, the selection and all 24 runs must verify, with their forecast files present, and the data snapshot and scope must be the selection's. Two selections with the same schedule but different evidence are therefore never confused.

**Checks.**

1. Reading a record recalculates every choice from its list of runs.
2. `pla runs verify` also checks each listed run's hashes, parameters, losses, scope, snapshot and commit against the stored runs and local forecasts. For every `elo-season-ahead` run it checks that the exact selection it names exists, matches the named hash and verifies; that the schedule, scope, snapshot, metrics version, driver settings and result access agree; and, if the files are available, that the forecasts equal the chosen runs' exactly.
3. `pla runs select` and `pla runs recheck ID --selection` also recalculate the scores of all 24 runs from their forecasts and the validation data (`load_run_result`), and require the complete evaluation to equal the stored one. A selection cannot be made from stored scores that disagree with the stored forecasts. This does not prove that every forecast is unaltered (see "What hashes, re-scoring and replay establish"). Level 2 alone would not notice a run record whose scores were altered consistently.

As with comparisons, the content hash is not a signature. `selections` is a reserved name, and ids are never reused.

### Version 2 (goals families, D-061)

`pla runs select ID RUN... --model poisson` (or `dixon-coles-2s`) writes format `pla.selection.record/2`. The three checks above apply, and re-scoring all 24 runs is also required before a season-ahead run. Differences from version 1:

| Field | Contents |
| --- | --- |
| `family` | The fixed and season-ahead model ids and versions. Runs of another family are refused |
| `result_access`, `walk_forward` | What the 24 runs have in common; access must be `burn_in_and_validation_only` |
| `scores` | Each score with its run id |
| `grid_position` | For each parameter, whether the choice is the `lowest`, `inside` or the `highest` of its grid. δ has two values, so it is always at an end |

Exactly equal scores go to the smaller σ, then the longer half-life, then δ = 0. Elo selections are still written in version 1. The published Elo selection is unchanged, and a test compares its bytes with a fixed hash.

## Diagnostics replay (D-063)

```
experiments/diagnostics/<run_id>/artifacts/<date>.json    git-ignored: one replayed forecast date
```

`pla runs diagnose RUN_ID DATE` re-scores the stored run, rebuilds the history and targets of that date, fits them with the function behind the models' own `predict`, and compares the probabilities with the stored ones. They must be equal as 64-bit floating-point numbers. If they are not, or the fit fails, the command stops with the stage (`fit`, `probabilities` or `reproduction`), the reason and the size of the largest difference, and saves nothing. A successful replay covers that date only.

A saved record (format `pla.goals.diagnostics/1`) holds the identity of the run (record, forecast, configuration, data and scope hashes); the targets with stored probabilities, rates and the bound on omitted probability; the history's counts, weights and effective size; the teams, first appearances and returns apart; strengths, intercept and home advantage; the solver's iterations, objective and each acceptance value beside its limit; and ρ with its status and interval (null for Poisson).

`pla runs verify` compares a record with its run and forecasts. It cannot check fitted values, which need the data: `pla runs diagnose RUN_ID DATE --recheck` does. Exact equality was tested on one machine; another processor or library version may differ in the last digits, and the replay then refuses.

## Calibration reports (D-065)

```
experiments/calibration/<run_id>.json             committed: aggregates only
```

`pla runs calibration RUN_ID` prints reliability tables for home wins, draws and away wins separately; `--save` stores them (format `pla.calibration.report/1`) and `--recheck` recalculates them. There are twenty bins of width 0.05, fixed in advance: a forecast is in [lower, upper), and the last bin includes 1. Each bin gives its count, mean forecast, observed frequency, and the central 95% range of a binomial count at the mean forecast.

The range is an aid to reading, not a test: it assumes independent matches and equal forecasts within a bin, and some bins fall outside by chance. The record also has a pooled table over all outcomes, without a range. Errors can cancel in it, so it never appears without the other three. Nothing is recalibrated, and no selection reads a report.

## Over/under 2.5 goals (D-058, D-064)

A separate, experimental product. Code: `src/pla/models/over_under.py`, `src/pla/evaluation/over_under.py`, `src/pla/experiments/over_under.py`.

```
experiments/over_under_2_5/<run_id>/run.json                      committed: aggregates only
experiments/over_under_2_5/<run_id>/artifacts/forecasts.parquet   git-ignored: both probabilities
```

**Models.** `ou25-base-rate` gives P(under) = (n_u + 1)/(N + 2) and P(over) = (n_o + 1)/(N + 2) from all earlier results. `ou25-poisson`, `ou25-dixon-coles-2s` and their season-ahead versions pass a 1X2 goals model's fitted rates to `under_over_25`. ρ does not matter at equal rates, so with one configuration both families give the same forecasts.

**Forecasts** hold both probabilities, each finite, above 0 and at most 1, with a sum within 1e-12 of 1. **Scores** are the binary log loss and the one-sided Brier score (P(over) − o)², which is on another scale than the 1X2 Brier score. Accuracy, mean P(over) and the observed share of overs are description only.

**Kept apart from 1X2.** Run ids start with `ou25-`, and `pla run` refuses such ids. Table columns, metrics version (`ou25-1`), record format (`pla.over_under_2_5.run/1`) and folder differ, and each side refuses the other's files. The runs are not in `index.csv`, and no selection can use them. A season-ahead source must name a verified 1X2 selection. The driver follows the same chronology as the 1X2 driver and scores validation seasons only.

**Evidence to keep in Stage D.** `pla over-under compare` prints rounded differences and saves nothing. For every over/under comparison, keep the full output, the commands, the identities of the underlying runs, and their record and forecast hashes. Also keep the underlying numbers at full precision, so that a rounded printed summary is never the only evidence for a reported difference. This is a requirement to keep evidence, not a new comparison-record format. The Stage D evidence is kept locally and listed in `docs/verification/2026-12-28_m3_stage_d_evidence.md`.


**Procedure for the real tuning runs.** Used for the M2.4 results; any repeat needs separate approval and new ids. Stop at the first failure.

1. From one clean commit, run the 24 approved `elo` configurations, then `pla runs verify`.
2. `pla runs select SELECTION_ID` with the 24 run ids. This re-scores every run before anything is saved.
3. `pla runs recheck SELECTION_ID --selection`, as a separate process: it re-scores the 24 runs again and rebuilds the record. The runs and the selection may be committed here or, as for M2.4, together with the later records, so that all name one source commit.
4. `pla run --model elo-season-ahead --selection SELECTION_ID`, then `pla runs verify`, which must report no errors and no missing forecast files.
5. `pla runs compare HEADLINE BASE --save COMPARISON_ID` and `pla runs recheck COMPARISON_ID`.

## Command line

```
pla run --model {uniform,base-rate,elo,elo-season-ahead,poisson,dixon-coles-2s} --run-id ID
        [--seasons 2011-12:2020-21]
        [--config FILE | --selection SELECTION_ID] [--allow-dirty]
pla runs list
pla runs show RUN_ID
pla runs verify
pla runs compare RUN_A RUN_B [--save COMPARISON_ID]
pla runs recheck COMPARISON_ID
pla runs recheck SELECTION_ID --selection
pla runs select SELECTION_ID RUN_ID... [--model FAMILY]   the 24 runs of one family, in any order; default elo
pla runs diagnose RUN_ID YYYY-MM-DD [--save | --recheck]
pla runs calibration RUN_ID [--save | --recheck]
pla over-under run --model MODEL --run-id ID [--seasons A:B] [--config FILE | --selection ID] [--allow-dirty]
pla over-under show [RUN_ID]
pla over-under recheck RUN_ID
pla over-under compare RUN_A RUN_B                paired differences, description only
pla holdout freeze
pla holdout open --freeze-sha256 HASH --approved-by NAME --approval TEXT --confirm PHRASE
pla holdout forecast | score | recheck --opening-sha256 HASH
pla holdout verify | show
```

- `pla run` and `pla runs compare` load burn-in and validation data only (`load_validation_data`, D-036); the per-season result files must have been published by `pla validate`.
- `pla run` refuses existing run ids, non-validation seasons (burn-in, holdout, final test; checked before any data is read) and a working tree with uncommitted source changes unless `--allow-dirty` is given; the dirty state (or unknown git state) is recorded. Changes under `experiments/` are not counted as dirty.
- `pla runs verify` checks every record (structure, canonical form, manifest hashes), every local forecast file against its recorded hash, leftover temporary files, that the index matches the records, and every saved comparison, selection, diagnostic record, calibration report, over/under run and holdout record against the run records. It exits 1 on any error; a missing local forecast file is a warning.
- `pla runs compare` re-scores both runs from their forecast files through the M2.2 framework (the current data must have the recorded snapshot, the rebuilt scope the recorded hash, and the re-scored summary must equal the record) and prints paired differences A − B, overall and per season. Log loss is `not_comparable` if either run has infinite values (D-029); RPS, Brier and accuracy are diagnostics. If both runs cover all ten validation seasons, it also prints the log-loss intervals (D-042) and the descriptive autocorrelation (D-048). `--save` stores the comparison; it needs a clean working tree, as `pla run` does, with no override.
- `pla runs select` re-scores the 24 grid runs and records the selection. It also needs a clean working tree.
- `pla runs recheck` recalculates a saved comparison, or a saved selection with `--selection`. For a comparison it fails if any value differs by more than 1e-12.

`--processed-dir` and `--experiments-dir` default to `data/processed/` and `experiments/`.

## Deferred

The final-test opening procedure; bookmaker comparison (M4).
