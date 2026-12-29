# M3: selection holdout results for Davidson Elo, Poisson and Dixon-Coles

## Summary

Three football forecasting models were fixed in advance and then compared, once, on 760 Premier League matches that had not been used to develop them (seasons 2021-22 and 2022-23).

- **Selection.** A rule fixed before any goals model was fitted selected **Davidson Elo v1**. It had the lowest mean log loss on home win, draw and away win (1X2): 0.9697, against 0.9761 for independent Poisson and 0.9764 for two-stage Dixon-Coles.
- **Size.** Elo's margin over Poisson was 0.006421 per match, about 0.7% of Poisson's log loss.
- **The seasons disagree.** Elo had the highest (worst) log loss of the three in 2021-22 and the lowest in 2022-23.
- **What it means.** Elo is the project's 1X2 benchmark for later work. Two seasons that point in opposite directions do not show that Elo is truly the best model.
- **What was not studied.** Bookmaker prices, profit and the final-test seasons. **The final test remains locked.**
- **Reproducibility.** An official recheck repeated all 2,280 forecasts and all scores and found them exactly equal. It used the same code, data and computer.

The records in `experiments/holdout/` are the source of truth. Figures here are rounded from them. The earlier [validation report](m3_goals_models.md) is kept unchanged as the evidence available before the holdout was opened, so its statements that the holdout is closed describe that time.

## Question and design

**Question (RQ1, RQ6).** Which of three fixed models gives the best 1X2 probabilities on two seasons that played no part in developing them?

**Fixed in advance** (decisions D-060 and D-068 in the [decision log](../docs/decisions/decision_log.md)):

| Element | Rule |
|---|---|
| Finalists | One configuration for each of three model families, no others |
| Forecasts | Date by date. Every forecast uses only results from earlier dates |
| Metric | Mean 1X2 log loss over all 760 matches of both seasons together |
| Choice | The lowest value, compared without rounding |
| Exact tie | Elo first, then Poisson, then Dixon-Coles |
| Infinite log loss | A model with one cannot be chosen; if all three have one, no model is chosen |
| Other metrics | RPS, Brier score and accuracy are reported, but have no part in the choice |
| Reporting | Both seasons and all three pairwise differences, whatever the outcome, without intervals |

**Log loss** is the average of −ln(p), where p is the probability that the model gave to the result that occurred. Lower is better, and confident wrong forecasts are punished heavily. All metrics are defined in [docs/metrics.md](../docs/metrics.md).

## Chronology

![Season roles and the seven steps of the holdout procedure](figures/m3_holdout_chronology.svg)

*Figure 1. The role of each season, and the order of the steps from the published code to the recheck.*

| Seasons | Role | Matches scored | Use |
|---|---|---|---|
| 2010-11 | Burn-in | None | History only |
| 2011-12 to 2020-21 | Validation | 3,800 | Development, tuning and comparison |
| 2021-22 and 2022-23 | Selection holdout | 760 | One choice between the three finalists |
| 2023-24 to 2025-26 | Final test | None | Locked |

## The three finalists

| | Davidson Elo v1 | Independent Poisson v1 | Two-stage Dixon-Coles v1 |
|---|---|---|---|
| Idea | One strength rating for each team, updated after every match | Attack and defence strengths give expected goals, and these give 1X2 probabilities | As Poisson, plus a correction ρ for four low scores |
| Frozen settings | K = 20, c = 1.0, Δ = −75 | Half-life 730 days, σ = 0.22, δ = 0.10 | Half-life 730 days, σ = 0.22, δ = 0.10 |
| Other fixed settings | Davidson draws, α = 3, initial rating 1500, scale 400 | First-season offset rule | First-season offset rule, ρ by the plug-in rule |
| Position in tie order | 1 | 2 | 3 |
| Selection record | `elo-selection-v1` | `poisson-selection-v1` | `dixon-coles-2s-selection-v1` |
| Holdout run | `elo-frozen-v1-holdout` | `poisson-frozen-v1-holdout` | `dixon-coles-2s-frozen-v1-holdout` |

- **Elo:** K sets how fast ratings move. c is the share of a team's distance from the average that is carried into the next season; 1.0 means no pull towards the average. Δ is the starting offset of a team that was not in the league the season before. α is the smoothing count of the base rates.
- **Goals models:** a match loses half its weight every 730 days. A smaller σ pulls teams more strongly towards the average. δ lowers the prior mean of a team in its first season after an absence.
- **Dixon-Coles** here is a simplified two-stage version, **not** the joint model of Dixon and Coles (1997).

Formulas are in the [Elo report](m2.4_davidson_elo.md) and the [validation report](m3_goals_models.md). The configuration hashes are in `experiments/holdout/freeze.json`.

## How the configurations were chosen

Each family had a grid of 24 configurations, fixed before that family was run on real data. All 24 were run on the ten validation seasons, and the scores were used in two different ways.

| | Season-ahead (adaptive) forecasts | Fixed finalist |
|---|---|---|
| Purpose | Estimate performance during development | Provide one configuration to freeze |
| Configuration | Chosen again for each season, from **earlier** seasons only | One, chosen from **all ten** validation seasons |
| Validation score is | A score on seasons that did not choose the configuration | A **tuning score**: the same seasons chose it |
| Used on the holdout | No | Yes, unchanged for both seasons |

"Fixed" refers to the configuration. Ratings, scoring rates and ρ were still updated from each earlier match date, also within the holdout.

| Log loss on the validation seasons | Season-ahead | Fixed finalist (tuning score) |
|---|---|---|
| Elo | 0.979463 | 0.977958 |
| Poisson | 0.976222 | 0.974785 |
| Dixon-Coles | 0.976952 | 0.974988 |

**These values must not be set against the holdout scores as if this were one controlled experiment.** The seasons differ, the season-ahead forecasts change configuration from season to season while the finalists do not, and tuning scores are optimistic by construction. A lower or higher value on the holdout therefore says nothing by itself about improvement or decline.

## What validation had left open

The planned primary comparison, season-ahead Dixon-Coles minus season-ahead Elo, was **not resolved**. The mean difference was −0.002510 per match in favour of Dixon-Coles, with a nominal 95% season t interval from −0.009273 to +0.004252. The secondary comparison, Poisson minus Elo, was −0.003241 (−0.008933 to +0.002452) and has no formal conclusion.

Elo thus had the highest log loss of the three in validation, by small margins that ten seasons could not resolve. No finalist was dropped because of this.

## Procedure

Each step needed its own approval by the project owner after a review of the step before it.

| Step | What happened | Evidence |
|---|---|---|
| 1. Code | The holdout procedure was tested on invented data, reviewed and published | Commit `e491b1a` |
| 2. Reproduction (D-071) | The published code reproduced the 3,800 validation forecasts of each finalist exactly | Review archive; no new record |
| 3. Freeze | Finalists, rule, source code, dependencies, data and software versions were fixed | `freeze.json`, commit `53645cc` |
| 4. Opening | The one-time opening was published before the experiment commands read any holdout result | `opening.json`, commit `72e04ef` |
| 5. Forecasts | Each finalist made 760 forecasts, 2,280 in total. Their hashes were published before anything was scored | Three `forecast.json`, commit `7cc6356` |
| 6. Joint scoring | All three were scored together, once, and the rule was applied | `result.json`, commit `0120cb6` |
| 7. Recheck | `pla holdout recheck` forecast and scored everything again and found every value exactly equal | Local journal; no new record |

The 2,280 forecasts cover **the same 760 matches** three times, so their number is not a sample size. Full hashes and checks are in the [verification note](../docs/verification/2026-12-29_m3_holdout_evidence.md).

## Results

### Log loss and the formal selection

![Log loss of the three finalists, overall and by season](figures/m3_holdout_log_loss.svg)

*Figure 2. Mean log loss per match. The rule used only the first group. The axis does not start at zero.*

| Model | Both seasons (760) | 2021-22 (380) | 2022-23 (380) |
|---|---|---|---|
| **Davidson Elo v1** | **0.969724** | 0.960597 | **0.978852** |
| Independent Poisson v1 | 0.976145 | 0.951393 | 1.000897 |
| Two-stage Dixon-Coles v1 | 0.976404 | **0.951370** | 1.001437 |

*Bold marks the lowest value in each column.*

**Formal selection: Davidson Elo v1.** There was no exact tie and no infinite log loss, so neither special rule was needed. The unrounded values are 0.969724073595707 (Elo), 0.9761448929410175 (Poisson) and 0.9764036635623418 (Dixon-Coles). The recorded paired difference between Elo and the runner-up, Poisson, is **−0.006420819345310477** per match.

In plainer terms, the typical (geometric mean) probability given to the result that occurred was 37.9% for Elo and 37.7% for each goals model.

### Pairwise differences

![Paired log-loss differences, overall and by season](figures/m3_holdout_differences.svg)

*Figure 3. First model minus second. The sign of both comparisons with Elo changes between the seasons.*

| First − second | Period | Log loss | RPS | Brier | Accuracy |
|---|---|---|---|---|---|
| Elo − Poisson | Both | −0.006421 | −0.002764 | −0.004240 | +0.023684 |
| | 2021-22 | +0.009204 | +0.002725 | +0.007124 | +0.010526 |
| | 2022-23 | −0.022045 | −0.008254 | −0.015603 | +0.036842 |
| Elo − Dixon-Coles | Both | −0.006680 | −0.002789 | −0.004388 | +0.023684 |
| | 2021-22 | +0.009227 | +0.002713 | +0.007051 | +0.010526 |
| | 2022-23 | −0.022586 | −0.008291 | −0.015827 | +0.036842 |
| Poisson − Dixon-Coles | Both | −0.000259 | −0.000025 | −0.000148 | 0.000000 |
| | 2021-22 | +0.000023 | −0.000012 | −0.000073 | 0.000000 |
| | 2022-23 | −0.000540 | −0.000037 | −0.000224 | 0.000000 |

For log loss, RPS and Brier score a negative value favours the first model. For accuracy a positive value does.

### The seasonal reversal

- **2021-22:** both goals models had a lower log loss than Elo, by about 0.0092.
- **2022-23:** Elo had the lower log loss, by about 0.022.
- **Both together:** each season has 380 matches, so the overall difference is the plain average of the two. Elo leads overall because its advantage in the second season was larger than its deficit in the first.
- **Season against model:** the log loss of each goals model rose by about 0.050 from the first season to the second, and Elo's by 0.018. The largest overall gap between two models is 0.0067.

These records do not show why the order changed. No explanation was tested, and none is offered here.

### Secondary metrics

![RPS, Brier score and accuracy in separate panels](figures/m3_holdout_secondary_metrics.svg)

*Figure 4. Diagnostic metrics, each on its own axis. They played no part in the selection.*

| Model | Period | RPS | Brier | Accuracy | Correct |
|---|---|---|---|---|---|
| Elo | Both | 0.199881 | 0.575881 | 0.552632 | 420 of 760 |
| Poisson | Both | 0.202646 | 0.580121 | 0.528947 | 402 of 760 |
| Dixon-Coles | Both | 0.202670 | 0.580269 | 0.528947 | 402 of 760 |
| Elo | 2021-22 | 0.196824 | 0.569671 | 0.555263 | 211 of 380 |
| Poisson | 2021-22 | 0.194099 | 0.562547 | 0.544737 | 207 of 380 |
| Dixon-Coles | 2021-22 | 0.194111 | 0.562620 | 0.544737 | 207 of 380 |
| Elo | 2022-23 | 0.202939 | 0.582091 | 0.550000 | 209 of 380 |
| Poisson | 2022-23 | 0.211192 | 0.597694 | 0.513158 | 195 of 380 |
| Dixon-Coles | 2022-23 | 0.211230 | 0.597918 | 0.513158 | 195 of 380 |

- **RPS and Brier score** favour Elo overall and show the same reversal between the seasons as log loss.
- **Accuracy** favours Elo in both seasons, including 2021-22, where its probabilities scored worst. Accuracy looks only at the most likely outcome, so it can disagree with scores that judge the whole probability.
- **Poisson and Dixon-Coles** had equal accuracy in both seasons and almost equal scores.
- The metrics are calculated from the same forecasts and matches, so they are not independent confirmations of each other.

## What the selection means

- **Davidson Elo v1 is the selected M3 benchmark for 1X2.** Later 1X2 models have a fixed, documented reference to be compared with.
- **The goals models stay in the project as evaluated research.** They describe goals, which this Elo model does not, and their validation results for over/under 2.5 goals are unaffected.
- **The ρ correction** made almost no difference between the two goals models here: 0.000259 in log loss, and it is not known whether the sign would repeat.

The selection does **not** establish:

- **General superiority.** The rule had to name a model and would have done so for any margin. The two seasons disagree, and in validation Elo had the highest log loss of the three.
- **Final-test performance.** The result covers two past seasons. The selected model's holdout score may also look better than its true level, because it was picked as the lowest of three.
- **Calibration.** No calibration analysis was made on the holdout.
- **Profitability.** No odds were used. Better log loss than another model says nothing about beating bookmaker prices.

## Limitations

- **Two seasons.** Two seasonal values are too few to judge how much such differences vary. By design, no interval or significance test was calculated.
- **Three finalists.** The result compares these exact configurations, not the model families in general. Several frozen settings lie at the edge of their grids, so better values outside cannot be ruled out.
- **No reference forecast.** The historical base rate and the uniform forecast were not finalists and were not scored on the holdout.
- **Public past results.** The matches were played long before this study and their results are public. The procedure controls what the experiment commands read, not what anyone already knew. The data preparation step had also read all seasons earlier.
- **Prior exposure outside this project** (added 2026-12-29). A separate forecasting project has used results from both holdout seasons. The owner declares that none of its findings were knowingly transferred into this project. No influence has been demonstrated, but indirect influence cannot be independently excluded. Statements here that the seasons were not used in development describe this project's own work. All results and the selection are unchanged. See the [disclosure](../docs/verification/2026-12-29_prior_exposure_statement.md).
- **One data source,** openfootball, with the known limitations listed in the [README](../README.md).
- **Safeguards, not barriers.** The one-time opening is enforced by the project's own commands and by published history. Someone with the files could bypass it.

## Reproducibility and review

- **Recheck.** `pla holdout recheck` reported on 2026-12-29: "OK, every forecast and every score is reproduced exactly." It requires exact equality, prints no recalculated value and stores none. The finding is therefore the command's own.
- **Separate arithmetic check.** Other code confirmed from the published aggregates that the overall values are the averages of the seasons, that all differences agree with the metrics and that the rule selects Elo. It did not score any match.
- **Review.** Each stage was accepted by the owner after a review of an evidence archive, separate from the implementation work (roles: [charter](../docs/charter.md)). This was not an outside replication.
- **Same computer.** All real-data runs used one Windows computer with Python 3.11.9, NumPy 2.4.6 and pandas 3.1.2. Exact equality on other systems was not tested. The 2,456 tests, which use invented match data, also pass on Linux.
- **Not published.** Forecasts for single matches stay local (D-067). Someone with the public data and the frozen code can recalculate them and compare the published hashes.

Exact reproduction shows that the calculation is repeatable. It does not show that the method is right.

## Status of the final test

The seasons 2023-24 to 2025-26 remain locked. No forecast or score exists for them, and the experiment commands have not opened their result files. This report does not authorise an evaluation: opening the final test needs its own design, review and decision. One access-time event on a combined file that also holds final-test results is described in the [verification note](../docs/verification/2026-12-29_m3_holdout_evidence.md#access-time-of-the-combined-results-file); no result was decoded or shown.

## Records

| Item | Location |
|---|---|
| Freeze, opening and result | `experiments/holdout/freeze.json`, `opening.json`, `result.json` |
| Forecast records | `experiments/holdout/forecasts/<model>/forecast.json` |
| Rules and commands | [docs/experiments.md](../docs/experiments.md#selection-holdout-d-060-d-068-to-d-071) |
| Hashes, commits, checks and limits | [Verification note](../docs/verification/2026-12-29_m3_holdout_evidence.md) |
| Earlier evidence | [Validation report](m3_goals_models.md), [Elo report](m2.4_davidson_elo.md) |
