# Forecast evaluation framework (M2.2)

How 1X2 forecasts are checked, matched to matches and results, scored with the M2.1 metrics (`docs/metrics.md`) and compared. Code: `src/pla/evaluation/`. Decisions: D-001, D-002, D-014, D-015, D-024, D-026 to D-031.

M2.2 itself contains no models and no forecasts. M2.3 adds the walk-forward driver, the baselines, the shared leakage checks, run storage and the `pla run` / `pla runs` commands (`docs/experiments.md`); uncertainty intervals were added in M2.4 (below).

## Workflow

```
data     = load_development_data()                 # final-test results never loaded
scope    = build_scope(data, ["2021-22"])           # explicit, development seasons only
table    = validate_forecast_table(df)              # forecast format (D-026)
aligned  = align(table, scope, data)                # coverage, lock and cutoff checks
result   = evaluate(aligned, data, manifest=m)      # M2.1 metrics, per match and summaries
diff     = compare(result_a, result_b)              # paired differences (D-029)
history  = history_before(data, as_of)              # the only training-data interface
```

**Error contract.** Invalid data, forecasts, scopes, provenance or comparisons raise a subclass of `EvaluationInputError` (a `ValueError`): `DataContractError`, `FinalTestLockError`, `ScopeError`, `ForecastSchemaError`, `AlignmentError`, `TemporalIntegrityError`, `ComparisonError`, `ProvenanceError`. Where rows are involved, the message names the rule, how many items failed and the first five identifiers. Two cases deliberately raise other exceptions: passing the wrong kind of object (for example a raw DataFrame where a `ForecastTable` is expected), or trying to construct or `dataclasses.replace` a validated object outside its factory function, raises `TypeError`; a missing processed table raises `FileNotFoundError`. Errors from libraries on unreadable files (for example a corrupt Parquet file) are not converted. No row is dropped silently: final-test results are excluded by design (below), and anything else that does not fit is an error.

## Development data and the final-test boundary

Seasons from the first final-test season onwards are **locked**: the final-test seasons 2023/24, 2024/25 and 2025/26 (`FINAL_TEST_SEASONS`, D-014) and any later season, which is not development data either. Development seasons are the earlier ones.

Final-test **match metadata** (identifiers only, `locked_match_ids`) is kept, so forecasts for those matches can be recognised and refused. Final-test **results** are never returned:

- `load_development_data(processed_dir)` reads `match.parquet` (which holds no scores) and works out the development match_ids. It then reads only the `match_id` column of `match_result.parquet` (no goals) and rejects result rows whose match_id is not in the match table. Finally it reads `match_result.parquet` with only the columns `match_id, home_goals, away_goals` and a pyarrow filter on those match_ids. The processed results file is a single row group, so pyarrow decodes it in full, final-test rows included, in its own buffers before the filter removes them. Final-test results therefore never become pandas or Python objects and never leave the function, but they are, briefly, decoded in Arrow memory. With one combined file nothing stronger is possible for this general-purpose loader. The M2.3 experiment commands do not use it: they load burn-in and validation data from per-season result files and never open the combined file or protected seasons' files (D-036, `docs/experiments.md`).
- `development_data_from_frames(matches, results)` refuses results for locked matches (`FinalTestLockError`) instead of dropping them.

`DevelopmentData` keeps its tables private and returns copies (`matches()`); it has no public results accessor. Validated objects (`DevelopmentData`, `EvaluationScope`, `ForecastTable`, `AlignedForecasts`, `History`, `EvaluationResult`, `Comparison`) can be created only by their factory functions: direct construction and `dataclasses.replace` raise `TypeError`, and cheap consistency checks (for example the scope hash against its match_ids, `run_id` format, exact coverage of the scope) run again whenever one is created. Results are read only by the evaluation layer and by `history_before`. Forecasting models (M2.3) receive only the `History` returned by `history_before` and a restricted `Targets` with five pre-match fields (D-033), never the `DevelopmentData`. These are practical architectural safeguards, not a security guarantee: Python cannot stop code that deliberately reaches into private state or reads files itself.

### Data contract

Checked for every match row (all seasons) and every development result row (`DataContractError`), following `docs/schema.md`:

- match columns `match_id, season, match_date, status, home_team_id, away_team_id`, no nulls; results exactly `match_id, home_goals, away_goals`;
- identifiers (`match_id`, `season`, `status`, team ids) are non-empty strings without TAB, LF or CR; `match_id` is unique;
- `season` has the project's format (`2023-24`: consecutive years);
- `match_date` is a `datetime.date`, not a `datetime`;
- `status` is one of `finished`, `scheduled` (`MATCH_STATUSES`);
- a team cannot play itself;
- result rows are unique and belong to a development match (in the loader: every result row belongs to a known match, and results of locked matches are excluded); home and away goals are both present (a match without a result has no result row; one goal without the other is an error), whole numbers, ≥ 0 and within the int64 range;
- results exist only for finished matches, and every finished development match has one.

## Evaluation scope

`build_scope(data, seasons, *, match_ids=None)` declares exactly which matches are evaluated (D-027). Seasons must be development seasons; a locked season raises `FinalTestLockError`. With `match_ids=None` the scope is every match of those seasons, and the seasons must contain only finished matches (otherwise `ScopeError` lists them; list `match_ids` explicitly instead). Explicit `match_ids` must be unique, finished and in the requested seasons. The scope records its sorted match_ids, seasons, the data snapshot hash and its own hash.

## Forecast format

Exactly the columns `run_id, match_id, p_home, p_draw, p_away, information_cutoff_date` (D-026); extra columns (for example scores) are rejected.

- one `run_id` per table, matching `[a-z0-9][a-z0-9._-]{2,63}`;
- `match_id` non-empty, without TAB, LF or CR, unique;
- probabilities follow the M2.1 rules, checked with M2.1's `validate_forecasts` (with a placeholder outcome array, since outcomes are not known at this point);
- `information_cutoff_date`: a `datetime.date`, the last match date whose results the model was allowed to use.

Match dates, seasons and teams always come from the processed `match` table, never from the forecast.

## Alignment

`align(forecasts, scope, data)` checks, in this order, and raises on the first failure:

1. a forecast for a locked (final-test) match, even outside the scope: `FinalTestLockError`;
2. the scope was built from different data (snapshot hashes differ): `AlignmentError`;
3. a forecast for an unknown match: `AlignmentError`;
4. a forecast for a development match outside the scope: `AlignmentError`;
5. a match in the scope without a forecast: `AlignmentError`;
6. `information_cutoff_date >= match_date`: `TemporalIntegrityError`.

## Temporal safeguards and their limits

The point-in-time rule (D-015, D-028): a forecast for a match on date D may use only results of matches dated strictly before D. Other matches on the same date are excluded because kickoff times are unknown.

- `history_before(data, as_of)` returns development matches with `match_date < as_of` and their results, as copies sorted by date and match_id. Final-test results cannot appear. It is the sanctioned way to obtain training data.
- `align` checks each forecast's **declared** cutoff. It cannot see what a model actually used.

These safeguards limit what data a model is given and check what forecasts declare. They do not prove that leakage is impossible. The shared leakage checks of M2.3 (`docs/experiments.md`), which perturb future, same-day and target results and check that forecasts do not change, detect leakage only through the routes they perturb.

## Scoring

`evaluate(aligned, data, manifest=None)` joins outcomes from development results by `match_id` (only here), converts goals with `outcome_index`, and scores with the M2.1 per-match functions. `EvaluationResult` provides:

- `per_match()`: `match_id, season, match_date, outcome, log_loss, rps, brier, accuracy`, sorted by date then match_id;
- `overall` and `by_season`: `score_summary` for the whole scope and for each season;
- `infinite_log_loss_match_ids`;
- `to_record()`: the summary record below.

If a manifest is given, its `run_id`, `data_snapshot_sha256` and `metrics_version` must match the evaluation (`ProvenanceError`).

## Paired comparison

`compare(a, b)` requires two evaluation results with different run_ids, the same metrics version, the same data snapshot and exactly the same matches. Per-match rows are joined explicitly by `match_id` (never by row position), after checking that each run has unique match_ids covering its scope one-to-one and that paired rows agree on season, date and outcome.

For each metric m: d_i = L_A,i − L_B,i; the mean difference is `mean_score(d)`, and per-season means are reported too. Negative differences favour run A for log loss, RPS and Brier score; positive ones for accuracy (`better_when`).

**Infinite log loss (D-029).** If either run has any infinite per-match log loss in the scope, the log-loss comparison has status `not_comparable`: the counts and match_ids for both runs are reported, and no per-match, per-season or overall difference is calculated, so no infinity is ever subtracted. A run with infinite log loss cannot be selected on log loss.

Log loss is the only selection metric (D-001). RPS, Brier score and accuracy differences are always finite and are reported as diagnostics only. Nothing in `compare` ranks the runs or names a winner; the only conclusion is D-042's, for the primary M2.4 comparison (below).

## Uncertainty (M2.4, D-042 and D-046)

No confidence intervals or bootstrap in M2.2. Resampling individual matches assumes they are independent, but matches in the same date batch share a model state and the same form shocks, team strength drifts within a season, and rescheduled fixtures cluster; such a bootstrap would tend to give intervals that are too narrow. Resampling whole seasons would leave too few blocks for a bootstrap. D-042 therefore uses a Student t interval on the ten validation-season mean differences, whose wider limits allow for the small number of seasons, with a block bootstrap within seasons as a sensitivity check. The interval assumes approximately independent seasons, which ten seasons are too few to check; if they are positively dependent it is too narrow (D-046). The method was fixed before any Elo result on real data, instead of being chosen from observed differences as D-030 had planned.

`comparison_intervals(comparison)` (`src/pla/evaluation/uncertainty.py`) returns both intervals for the log-loss difference. They need all ten validation seasons and no others. If log loss is `not_comparable` (D-029) there are no intervals. RPS, Brier score and accuracy have none: they are diagnostics.

| | Season t interval (primary) | Block bootstrap (sensitivity) |
| --- | --- | --- |
| Calculation | m ∓ t·s/√10, with m and s the mean and sample standard deviation (divisor 9) of the ten season mean differences and t = 2.262157 | 10,000 resamples of blocks of 4 consecutive match weeks within each season; 2.5% and 97.5% percentiles |
| Uncertainty covered | All variation between seasons, including match noise | Variation between match weeks, with the ten seasons taken as fixed |
| Left out | Dependence between seasons | Variation between seasons, dependence between seasons, and dependence longer than about a block |

Both estimate the unweighted mean of the ten season means. With 380 matches in every season this equals the overall mean difference. The two answer different questions, so they can disagree; the t interval decides the conclusion (`classify`), and a disagreement is reported. If all ten season means are equal the t interval is a single point, which is a consequence of the formula and not a sign of certainty.

**Autocorrelation (descriptive only, D-048).** `week_autocorrelation` describes how similar neighbouring match weeks' differences are. No interval, conclusion or selection reads it.

- Order: the mean difference of each match week, by date, within each season (the same weeks as the bootstrap).
- Centring: each season's own unweighted mean of its week values is removed.
- Lag k (1 to 8, twice the block length): pairs a match week with the k-th next one of the same season, however long the gap. Pairs never cross seasons or wrap.
- Value: the sum of the products of those pairs over the ten seasons, divided by the sum of squares of all the centred values, so it lies between −1 and 1. It is undefined (null) if a lag has no pairs or if no season varies beyond rounding error (about 1e-12 of its size).

Its limits: removing season means pulls it slightly below zero (by about 1 / number of weeks) even for independent weeks; weeks count equally however many matches they have; it says nothing about dependence between seasons; and small values do not show independence.

**Limits of the intervals.** 95% is nominal. In simulations the t interval's coverage falls to about 90% if neighbouring seasons are correlated at 0.2 and to about 76% at 0.5, and ten seasons are too few to detect this. Simulation results and their status: `docs/verification/2026-12-26_m2.4_interval_simulations.md`. Saved comparison records: `docs/experiments.md`.

## Canonical hashes (scheme `pla-canonical-v1`)

Every hash is the lowercase hexadecimal SHA-256 of UTF-8 bytes, without a byte-order mark.

**Data snapshot.** Covers all development matches and their results; never final-test results or final-test metadata. Text:

1. the line `pla.evaluation.snapshot/1`;
2. the column names `match_id, season, match_date, status, home_team_id, away_team_id, home_goals, away_goals`, in that order;
3. one line per development match, sorted by `match_id` in Python string order (Unicode code points).

Fields are separated by one TAB and every line, including the last, ends with one LF; no quoting or padding. Strings are written as stored (non-empty, no TAB, LF or CR); dates as `YYYY-MM-DD`; goals as base-10 integers (whole-valued floats are written as integers); a match without a result has both goal fields empty. Row order does not affect the hash; any change to an included field does.

Reference: matches `m_a, 2021-22, 2021-08-14, finished, alpha, beta` (result 2–1) and `m_b, 2021-22, 2021-08-21, scheduled, beta, alpha` (no result) hash to `f5d6c7a6adb4b6014254755d34e547c88785dbf80680454cedb80aff984bea02`.

**Configuration.** `json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)`. The configuration must be a dict; only dict (string keys), list, str, int, finite float, bool and None are accepted, by exact type (tuples, sets, dates and NumPy scalars are rejected, not converted). `1` and `1.0` hash differently. Reference: `{"b": [1, 2.5, None], "a": "x", "c": {"z": True, "y": "é"}}` → `{"a":"x","b":[1,2.5,null],"c":{"y":"é","z":true}}` → `d998a9d948915b008f83946ba327344349015174f475798eee341697e885cf46`.

**Scope.** The sorted, unique match_ids, each followed by LF. Reference: `{m_b, m_a}` → `5941dd3df83f23c4eb726d67338fc5c86b8431e8977820d4bfaf143b2e08b79a`.

## Run manifest and record (D-031)

`RunManifest.create(run_id, model_id, model_version, config, data_snapshot_sha256, git_commit=None, git_dirty=None, created_at_utc=None)` records the run identifiers, the configuration (stored as its canonical JSON text, so it cannot change after hashing) and `config_sha256`, the creation time in UTC (provenance only), the git commit and dirty flag (filled in by M2.3), the pla, Python, NumPy and pandas versions, `metrics_version`, `data_snapshot_sha256` and `hash_scheme`. Every field is validated; `config_sha256` must equal the hash of the canonical configuration.

`EvaluationResult.to_record()` returns:

```json
{"record_format": "pla.evaluation.record/1", "run_id": "...", "manifest": {...} or null,
 "scope": {"seasons": [...], "n_matches": 0, "scope_sha256": "..."},
 "data_snapshot_sha256": "...", "metrics_version": "1",
 "overall": {...}, "by_season": {...}, "infinite_log_loss_match_ids": [...]}
```

An infinite mean log loss is written as the string `"+inf"`; NaN and −∞ are rejected. Per-match rows are not part of the record. Run records in `experiments/` and the run index are described in `docs/experiments.md` (M2.3).

## Deferred

Recalibration and tests of calibration (descriptive reports exist, see `docs/experiments.md`); the final-test opening procedure. The selection-holdout procedure was built and completed in M3 (`docs/experiments.md`, D-060 and D-068 to D-071). The walk-forward driver, baselines, leakage checks, run storage and Q15 were completed in M2.3 (`docs/experiments.md`, D-032).
