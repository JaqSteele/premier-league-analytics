# M3: Poisson and two-stage Dixon-Coles goals models on the validation seasons

**Conclusion.** On the ten validation seasons, and assuming approximately independent season differences, `dixon-coles-2s-season-ahead-v1-val` compared with `elo-season-ahead-v1-val` on log loss: **not resolved**.

The mean difference is −0.002510 per match in favour of Dixon-Coles, with a nominal 95% interval of −0.009273 to +0.004252. This does not show that the models are equal, and it does not show that either is better.

This is validation evidence only. The selection-holdout and final-test seasons have not been evaluated. The records under `experiments/` are the source of truth; figures here are rounded from them.

## Questions

- Does modelling goals forecast home wins, draws and away wins better than a rating of team strength (RQ1, RQ6)?
- Does the Dixon-Coles adjustment for low scores improve on independent Poisson goals (RQ6)?
- How well do the same models forecast more than 2.5 goals (RQ2), and how close are the probabilities to observed frequencies (RQ7, description only)?

Log loss on 1X2 is the only metric used for selection and for the conclusion (D-001). The comparisons and their roles were fixed before any goals model was fitted to real data (D-057).

## Models

**Independent Poisson.** Home team i scores x goals and away team j scores y, independently, with rates

log λ = b + h + a_i − d_j and log μ = b + a_j − d_i,

where a is attack, d is defence, h is home advantage and b is a common level. For each forecast date D, the parameters minimise

Σ w (λ − x log λ + μ − y log μ) + (κ/2) [Σ (a_i − m_i)² + Σ (d_i − m_i)²].

- **History:** w = 0.5^(age in days / H), so a match loses half its weight every H days.
- **Regularisation:** κ = 1/σ². A smaller σ pulls teams more strongly towards their prior mean m. b and h are not penalised.
- **Promotion:** m = −δ in a team's first season after an absence of at least a season, and 0 otherwise. Older matches of a returning team keep their weight.

**Two-stage Dixon-Coles.** The same rates, plus a parameter ρ that multiplies the probabilities of four low scores: 0-0 by 1 − λμρ, 0-1 by 1 + λρ, 1-0 by 1 + μρ and 1-1 by 1 − ρ. A negative ρ makes draws more likely. ρ is estimated after the Poisson fit: with the rates held fixed, it maximises Σ w log τ, where τ is the factor of each past match. It is limited to

max(−1/λ, −1/μ) ≤ ρ ≤ min(1/(λμ), 1)

for every ordered pair of teams in the history or on the forecast date, so that no factor is negative. This is a simplified plug-in estimator, **not** the joint model of Dixon and Coles (1997), and no equivalence is claimed.

**Over/under 2.5.** With total rate s = λ + μ, P(under) = e^(−s) (1 + s + s²/2). ρ moves probability only between scores with at most two goals, so it does not change this.

Full rules: `docs/experiments.md` (D-051 to D-058).

## Data and chronology

- Match results from openfootball: 2010-11 as history only, then 3,800 scored matches on 1,065 dates, 2011-12 to 2020-21.
- Every forecast uses only results from earlier dates, and the model is refitted for every date.
- The experiment loader never opens selection-holdout (2021-22, 2022-23) or final-test (2023-24 onwards) result files (D-036).
- The study made 54 new runs with 205,200 forecast rows: 48 fixed 1X2 runs, two season-ahead 1X2 runs and four over/under runs. They all forecast **the same 3,800 matches**, so the number of rows is not a sample size.

## Choosing the configuration

The grid was fixed in advance for each family: H in {180, 365, 730, 1460} days, σ in {0.10, 0.15, 0.22} and δ in {0, 0.10}, 24 configurations, with default 365, 0.15, 0.10 (D-056).

The headline runs use, for each season, the configuration with the lowest mean log loss over the **earlier** validation seasons only. Scores are tuning scores. There were no ties.

| Season | Evidence | Poisson: H, σ, δ | Lowest | Next lowest | Dixon-Coles: H, σ, δ | Lowest | Next lowest |
|---|---|---|---|---|---|---|---|
| 2011-12 | none (default) | 365, 0.15, 0.10 | – | – | 365, 0.15, 0.10 | – | – |
| 2012-13 | 2011-12 | 1460, 0.22, 0.10 | 0.988759 | 0.989471 | 1460, 0.22, 0.10 | 0.990141 | 0.990885 |
| 2013-14 | 2011-12 to 2012-13 | 1460, 0.22, 0.10 | 0.984784 | 0.985919 | 1460, 0.22, 0.10 | 0.982084 | 0.983287 |
| 2014-15 | 2011-12 to 2013-14 | 1460, 0.22, 0.10 | 0.973498 | 0.974080 | 1460, 0.22, 0.10 | 0.972979 | 0.973369 |
| 2015-16 | 2011-12 to 2014-15 | 1460, 0.22, 0.10 | 0.975286 | 0.976003 | 1460, 0.22, 0.10 | 0.974816 | 0.975406 |
| 2016-17 | 2011-12 to 2015-16 | 730, 0.22, 0.10 | 0.989193 | 0.989245 | 730, 0.22, 0.10 | 0.988678 | 0.988711 |
| 2017-18 | 2011-12 to 2016-17 | 1460, 0.22, 0.10 | 0.980890 | 0.981061 | 1460, 0.22, 0.10 | 0.980558 | 0.980735 |
| 2018-19 | 2011-12 to 2017-18 | 730, 0.22, 0.10 | 0.978572 | 0.978593 | 1460, 0.22, 0.10 | 0.978164 | 0.978174 |
| 2019-20 | 2011-12 to 2018-19 | 730, 0.22, 0.10 | 0.969551 | 0.970270 | 730, 0.22, 0.10 | 0.969577 | 0.970235 |
| 2020-21 | 2011-12 to 2019-20 | 730, 0.22, 0.10 | 0.970019 | 0.970941 | 730, 0.22, 0.10 | 0.970043 | 0.971117 |

Every choice based on evidence has σ = 0.22 and δ = 0.10, both at the upper end of their grids. The families differ only in 2018-19.

## Results

| Model | Log loss | RPS | Brier | Accuracy |
|---|---|---|---|---|
| Season-ahead Poisson | 0.976222 | 0.200150 | 0.579613 | 0.532105 |
| Season-ahead Dixon-Coles | 0.976952 | 0.200364 | 0.580269 | 0.531579 |
| Season-ahead Elo | 0.979463 | 0.200831 | 0.580949 | 0.533947 |
| Default Poisson | 0.984231 | 0.202612 | 0.585040 | 0.528684 |
| Default Dixon-Coles | 0.984669 | 0.202699 | 0.585567 | 0.528684 |
| Historical base rate | 1.067460 | 0.231601 | 0.645433 | 0.447895 |
| Uniform | 1.098612 | 0.237953 | 0.666667 | 0.333333 |

RPS, Brier score and accuracy are diagnostics and played no part in selection.

![Overall log loss of seven forecasts](figures/m3_overall_log_loss.svg)

*Figure 1. Mean 1X2 log loss per match on the validation seasons. The three season-ahead models lie within 0.0032 of each other. The axis does not start at zero.*

**Comparisons.** Each difference is the first model minus the second. For log loss, RPS and Brier score a negative value favours the first model; for accuracy a positive one does. Only the primary comparison has a conclusion.

| | Dixon-Coles − Elo | Poisson − Elo | Dixon-Coles − Poisson |
|---|---|---|---|
| Role | Primary | Secondary | Context |
| Mean log-loss difference | −0.002510 | −0.003241 | +0.000730 |
| Season t interval, nominal 95% | −0.009273 to +0.004252 | −0.008933 to +0.002452 | −0.002018 to +0.003478 |
| Match-week bootstrap | −0.006876 to +0.001958 | −0.007528 to +0.001135 | −0.000496 to +0.001997 |
| Seasons favouring first / second model | 6 / 4 | 5 / 5 | 4 / 6 |
| RPS difference (diagnostic) | −0.000467 | −0.000681 | +0.000214 |
| Brier difference (diagnostic) | −0.000680 | −0.001336 | +0.000656 |
| Accuracy difference (diagnostic) | −0.002368 | −0.001842 | −0.000526 |

![Three differences with their intervals](figures/m3_main_differences.svg)

*Figure 2. Season-ahead log-loss differences per match, with the season t interval (primary method) and the match-week bootstrap (sensitivity check). All intervals include zero.*

- **Size.** The primary difference is 0.26% of Elo's log loss. Elo's own advantage over the historical base rate, 0.087998, is about 35 times as large.
- **Metrics disagree slightly.** Elo has the highest accuracy of the three.
- **The context comparison mixes two effects.** In 2018-19 the families used different half-lives. That season's difference (+0.008328) is larger than the ten seasons' sum.

### Season by season

| Season | Dixon-Coles | Poisson | Elo | Dixon-Coles − Elo | Poisson − Elo | Dixon-Coles − Poisson |
|---|---|---|---|---|---|---|
| 2011-12 | 1.003289 | 1.001694 | 1.006441 | −0.003152 | −0.004747 | +0.001595 |
| 2012-13 | 0.974026 | 0.980808 | 0.985449 | −0.011424 | −0.004641 | −0.006783 |
| 2013-14 | 0.954770 | 0.950926 | 0.944691 | +0.010079 | +0.006235 | +0.003844 |
| 2014-15 | 0.980327 | 0.980648 | 0.995729 | −0.015402 | −0.015081 | −0.000321 |
| 2015-16 | 1.044288 | 1.045081 | 1.042534 | +0.001754 | +0.002548 | −0.000793 |
| 2016-17 | 0.941020 | 0.940404 | 0.934622 | +0.006399 | +0.005782 | +0.000616 |
| 2017-18 | 0.963802 | 0.964815 | 0.964774 | −0.000972 | +0.000041 | −0.001014 |
| 2018-19 | 0.914730 | 0.906402 | 0.905938 | +0.008792 | +0.000464 | +0.008328 |
| 2019-20 | 0.973774 | 0.973768 | 0.979811 | −0.006037 | −0.006042 | +0.000005 |
| 2020-21 | 1.019496 | 1.017670 | 1.034638 | −0.015141 | −0.016967 | +0.001826 |

![Season-level differences](figures/m3_season_differences.svg)

*Figure 3. Log-loss differences by season, 380 matches each. The sign changes from season to season.*

**Autocorrelation of match-week differences (description only).** It influenced no interval or conclusion.

| Comparison | Lag 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Primary | −0.033 | +0.070 | −0.047 | −0.044 | −0.086 | −0.137 | −0.024 | −0.121 |
| Secondary | −0.042 | +0.078 | −0.050 | −0.044 | −0.090 | −0.120 | −0.030 | −0.099 |
| Context | −0.003 | +0.016 | −0.075 | −0.050 | −0.053 | −0.073 | −0.007 | −0.054 |

Values of about −0.03 are expected from the calculation itself. They say nothing about dependence between seasons.

## The effect of ρ at the same configuration

Here both models have the same rates, so only ρ differs. The scores are tuning scores over the ten seasons.

| H, σ, δ | Poisson | Dixon-Coles | Log loss | RPS | Brier | Accuracy | Seasons favouring Dixon-Coles / Poisson | Season t interval |
|---|---|---|---|---|---|---|---|---|
| 180, 0.10, 0.00 | 1.021737 | 1.022853 | +0.001116 | +0.000146 | +0.000879 | +0.000000 | 1 / 9 | −0.000569 to +0.002800 |
| 180, 0.10, 0.10 | 1.014747 | 1.015793 | +0.001045 | +0.000142 | +0.000853 | +0.000000 | 1 / 9 | −0.000669 to +0.002760 |
| 180, 0.15, 0.00 | 0.999671 | 1.000631 | +0.000960 | +0.000143 | +0.000855 | +0.000000 | 1 / 9 | −0.000875 to +0.002796 |
| 180, 0.15, 0.10 | 0.994723 | 0.995625 | +0.000902 | +0.000137 | +0.000820 | +0.000000 | 1 / 9 | −0.000959 to +0.002763 |
| 180, 0.22, 0.00 | 0.983865 | 0.984758 | +0.000893 | +0.000130 | +0.000783 | −0.000263 | 2 / 8 | −0.001054 to +0.002841 |
| 180, 0.22, 0.10 | 0.980837 | 0.981691 | +0.000854 | +0.000124 | +0.000745 | −0.000263 | 2 / 8 | −0.001111 to +0.002820 |
| 365, 0.10, 0.00 | 1.006718 | 1.007387 | +0.000668 | +0.000111 | +0.000664 | +0.000000 | 2 / 8 | −0.001046 to +0.002383 |
| 365, 0.10, 0.10 | 1.000969 | 1.001552 | +0.000583 | +0.000103 | +0.000616 | +0.000000 | 2 / 8 | −0.001158 to +0.002324 |
| 365, 0.15, 0.00 | 0.987848 | 0.988347 | +0.000500 | +0.000097 | +0.000580 | +0.000000 | 2 / 8 | −0.001345 to +0.002344 |
| 365, 0.15, 0.10 | 0.984231 | 0.984669 | +0.000438 | +0.000088 | +0.000527 | +0.000000 | 2 / 8 | −0.001427 to +0.002303 |
| 365, 0.22, 0.00 | 0.977260 | 0.977709 | +0.000449 | +0.000079 | +0.000477 | +0.000000 | 2 / 8 | −0.001473 to +0.002371 |
| 365, 0.22, 0.10 | 0.975273 | 0.975686 | +0.000413 | +0.000072 | +0.000430 | +0.000000 | 2 / 8 | −0.001525 to +0.002350 |
| 730, 0.10, 0.00 | 0.996982 | 0.997383 | +0.000401 | +0.000089 | +0.000534 | +0.000000 | 4 / 6 | −0.001410 to +0.002212 |
| 730, 0.10, 0.10 | 0.992566 | 0.992879 | +0.000312 | +0.000078 | +0.000470 | +0.000000 | 4 / 6 | −0.001520 to +0.002144 |
| 730, 0.15, 0.00 | 0.982860 | 0.983117 | +0.000258 | +0.000070 | +0.000419 | +0.000000 | 4 / 6 | −0.001655 to +0.002171 |
| 730, 0.15, 0.10 | 0.980352 | 0.980553 | +0.000201 | +0.000060 | +0.000359 | +0.000000 | 5 / 5 | −0.001730 to +0.002132 |
| 730, 0.22, 0.00 | 0.976084 | 0.976318 | +0.000235 | +0.000053 | +0.000316 | +0.000263 | 4 / 6 | −0.001737 to +0.002207 |
| 730, 0.22, 0.10 | 0.974785 | 0.974988 | +0.000204 | +0.000045 | +0.000268 | +0.000263 | 4 / 6 | −0.001783 to +0.002191 |
| 1460, 0.10, 0.00 | 0.992651 | 0.992956 | +0.000305 | +0.000082 | +0.000490 | +0.000000 | 5 / 5 | −0.001621 to +0.002232 |
| 1460, 0.10, 0.10 | 0.989147 | 0.989365 | +0.000218 | +0.000070 | +0.000419 | +0.000000 | 5 / 5 | −0.001725 to +0.002161 |
| 1460, 0.15, 0.00 | 0.981948 | 0.982140 | +0.000191 | +0.000061 | +0.000367 | +0.000000 | 5 / 5 | −0.001819 to +0.002202 |
| 1460, 0.15, 0.10 | 0.980018 | 0.980156 | +0.000138 | +0.000051 | +0.000304 | +0.000000 | 5 / 5 | −0.001888 to +0.002163 |
| 1460, 0.22, 0.00 | 0.977206 | 0.977395 | +0.000188 | +0.000046 | +0.000274 | +0.000000 | 5 / 5 | −0.001873 to +0.002250 |
| 1460, 0.22, 0.10 | 0.976181 | 0.976340 | +0.000159 | +0.000037 | +0.000225 | +0.000000 | 5 / 5 | −0.001916 to +0.002234 |

![Differences at the 24 configurations](figures/m3_matched_configurations.svg)

*Figure 4. Dixon-Coles minus Poisson at each configuration, with nominal 95% season t intervals.*

- **Direction:** Dixon-Coles scored worse on log loss, RPS and Brier score in all 24 configurations.
- **Size:** +0.000138 to +0.001116 in log loss, median +0.000407. The mean is +0.000962 at H = 180 and +0.000200 at H = 1460.
- **Uncertainty:** all 24 season t intervals and all 24 bootstrap intervals include zero.

These are **correlated descriptions, not 24 independent experiments**: they use the same matches and nearly the same fits. The ρ adjustment did not improve the scores here, and the small losses are not resolved.

## Season-ahead tuning against the default

| Season-ahead − own default | Log loss | RPS | Brier | Accuracy | Seasons lower / higher / equal | Season t interval | Bootstrap |
|---|---|---|---|---|---|---|---|
| Poisson | −0.008009 | −0.002461 | −0.005427 | +0.003421 | 8 / 1 / 1 | −0.013282 to −0.002737 | −0.010504 to −0.005561 |
| Dixon-Coles | −0.007717 | −0.002335 | −0.005298 | +0.002895 | 8 / 1 / 1 | −0.012541 to −0.002893 | −0.010389 to −0.005112 |

Tuning lowered the log loss in eight of nine seasons. 2011-12 is equal by construction. Both intervals lie below zero, but the comparisons were planned as description only and have no conclusion. The records show the role `unplanned`, because the software has no role for this pair; the comparisons were named in the protocol before any result.

## Over/under 2.5 goals (experimental, description only)

| Forecast | Log loss | Brier (one-sided) | Accuracy | Mean P(over) | Observed overs |
|---|---|---|---|---|---|
| Baseline | 0.692425 | 0.249638 | 0.523421 | 0.532551 | 0.523421 |
| Poisson, default | 0.685438 | 0.246170 | 0.551316 | 0.512829 | 0.523421 |
| Poisson, season-ahead | 0.686004 | 0.246441 | 0.550526 | 0.507768 | 0.523421 |
| Dixon-Coles, season-ahead | 0.685940 | 0.246409 | 0.550789 | 0.507798 | 0.523421 |

| Difference | Log loss | Brier | Accuracy | Seasons lower / higher / equal |
|---|---|---|---|---|
| Dixon-Coles, season-ahead − baseline | −0.006485 | −0.003229 | +0.027368 | 6 / 4 / 0 |
| Poisson, season-ahead − baseline | −0.006421 | −0.003197 | +0.027105 | 6 / 4 / 0 |
| Poisson, default − baseline | −0.006987 | −0.003468 | +0.027895 | 7 / 3 / 0 |
| Dixon-Coles, season-ahead − Poisson, season-ahead | −0.000064 | −0.000031 | +0.000263 | 1 / 0 / 9 |
| Poisson, season-ahead − Poisson, default | +0.000566 | +0.000270 | −0.000789 | 3 / 6 / 1 |
| Dixon-Coles, season-ahead − Poisson, default | +0.000502 | +0.000239 | −0.000526 | 3 / 6 / 1 |

- All three goals forecasts had a lower log loss than the baseline, though not in every season.
- Configurations tuned on 1X2 did slightly worse here than the default. Nothing was tuned on over/under.
- At equal rates ρ does not change these probabilities, so the two season-ahead forecasts differ only in 2018-19.
- No uncertainty method is approved for this product, so none is given (D-064).

## Calibration (description only)

| Model | Outcome | Mean forecast | Observed | Difference | Bins outside the reference range |
|---|---|---|---|---|---|
| Elo | Home | 0.4545 | 0.4479 | +0.0066 | 0 of 19 |
| Poisson | Home | 0.4548 | 0.4479 | +0.0069 | 3 of 17 |
| Dixon-Coles | Home | 0.4475 | 0.4479 | −0.0004 | 2 of 17 |
| Elo | Draw | 0.2365 | 0.2389 | −0.0025 | 2 of 6 |
| Poisson | Draw | 0.2400 | 0.2389 | +0.0010 | 1 of 6 |
| Dixon-Coles | Draw | 0.2546 | 0.2389 | +0.0157 | 1 of 6 |
| Elo | Away | 0.3090 | 0.3132 | −0.0042 | 1 of 17 |
| Poisson | Away | 0.3052 | 0.3132 | −0.0079 | 2 of 16 |
| Dixon-Coles | Away | 0.2978 | 0.3132 | −0.0153 | 2 of 15 |

![Reliability diagrams](figures/m3_reliability.svg)

*Figure 5. Observed frequency against forecast probability in fixed bins of width 0.05, with 3,800 matches in each panel. Grey bars are central 95% binomial ranges: a guide to reading, not a test or a confidence band. Hollow points are bins with fewer than 50 matches.*

- **Draws:** Dixon-Coles forecast draws about 0.016 too often on average. Poisson and Elo were within 0.003.
- **Spread:** in both goals models, unlikely home and away wins happened less often than forecast and likely ones more often. The forecasts look underconfident. Elo shows no such clear pattern.
- Some bins fall outside the range by chance even for perfect forecasts. Nothing was recalibrated, and calibration is **not** established.

## Diagnostic replay

The fits behind 30 dates in each family were repeated: the first, middle and last match date of every season, chosen before any result.

- **Reproduction:** all 372 stored forecasts (186 matches for each family) were reproduced exactly. That is 4.9% of the matches, not a complete replay.
- **Solver:** all 60 fits converged in 5 or 6 iterations, with no step reduction.
- **ρ:** negative on all 30 dates, from −0.150 to −0.021. Every estimate lies inside its allowed interval; no bound or flat case occurred.

![Sampled values of rho](figures/m3_sampled_rho.svg)

*Figure 6. Fitted ρ on the 30 sampled dates. The history and the configuration both change over time, so the trend has no single explanation.*

## Possible explanations (hypotheses, not findings)

- **Dependence:** a negative ρ adds draws. If these seasons had fewer low-scoring draws than the weighted history suggested, ρ would hurt. But Dixon-Coles beat Poisson in 2012-13, when ρ was strongly negative.
- **Estimation noise:** with a short half-life fewer matches inform ρ, which could explain the larger losses at H = 180. The replay sample has no such fit, so it cannot show this.
- **Regularisation and weighting:** pulling teams towards the average could make forecasts underconfident. That every choice took the weakest penalty in the grid points the same way, but it does not prove it.

## Numerical checks and leakage prevention

- The solver and probabilities were checked against SciPy and 50-digit reference values before any real data were used. A fit must reach a last step of at most 1e-10 and a relative gradient of at most 1e-12 within 50 iterations. If it does not, the run stops; nothing is clipped, retried or replaced (D-054, D-055).
- Every model passes the shared leakage checks on invented data, including controls that leak on purpose (D-033, D-059). These checks detect specific routes; they do not prove that no leakage exists.
- Both season-ahead runs equal the chosen fixed runs exactly on every match.
- No forecast had an infinite log loss.

## Frozen candidates for the holdout

Each is the configuration with the lowest mean log loss over all ten validation seasons. These are **tuning scores, not performance estimates**.

| Tie order | Model | Configuration | Tuning score | Selection record |
|---|---|---|---|---|
| 1 | Davidson Elo | K = 20, c = 1.0, Δ = −75 | 0.9779583613831724 | `elo-selection-v1` |
| 2 | Independent Poisson | H = 730, σ = 0.22, δ = 0.10 | 0.9747845294951546 | `poisson-selection-v1` |
| 3 | Two-stage Dixon-Coles | H = 730, σ = 0.22, δ = 0.10 | 0.9749882524936417 | `dixon-coles-2s-selection-v1` |

- **Grid edges:** σ and δ are at the upper end of their grids for both goals families, and c and Δ are at grid edges for Elo. Better values outside the grids cannot be ruled out. The grids were not extended.
- **Rule (D-060):** the lowest mean log loss on 2021-22 and 2022-23 together; exact ties go to the order above. A model with an infinite log loss cannot be selected, and if all three have one, none is chosen (D-068). No finalist was dropped because of the results in this report.
- **Status:** the holdout is closed. The commands to open it do not exist yet, and no freeze or opening record has been published.

## Limitations

- **No unseen seasons.** The validation seasons were used throughout development, and Elo's results were known before the goals models were run.
- **Ten seasons.** The intervals assume approximately independent season differences, which ten seasons are too few to check. Both intervals would be too narrow if seasons are positively dependent. The bootstrap also leaves out variation between seasons. The two methods use the same data, so their agreement is not independent confirmation (D-046).
- **Small effects.** Differences of this size may be too small to resolve with ten seasons.
- **Simplified Dixon-Coles.** The results say nothing about the joint model.
- **One burn-in season,** so early fits rest on little history.
- **No market comparison.** Nothing here concerns bookmaker prices or profit.

## Future directions (not started)

- Open the holdout once for the three frozen candidates, after its commands are built and reviewed.
- Study, on invented data first, a wider range for σ, joint estimation of ρ, and separate treatment of draws. Any use on real data needs a new design fixed in advance.
- Decide on an uncertainty method for over/under forecasts before making claims about them.

## Reproducing and checking

| Item | Value |
|---|---|
| Source commit of all goals runs, selections, comparisons and reports | `dc9c74a7106e4c42c702c0df5213ff2dbfed48e2` |
| Data snapshot | `b7cc67c08be1c2c291307df74169e52ad320abf37138f50db5f2a1e85b221720` |
| Scope | `7b00dc9c859eb725ea34f0d2ff1edd54d1eafa4f4d56d494921cfbf74eb400f2` |
| Headline runs | `experiments/dixon-coles-2s-season-ahead-v1-val/run.json`, `experiments/poisson-season-ahead-v1-val/run.json` |
| Selections | `experiments/selections/` (`poisson-selection-v1.json`, `dixon-coles-2s-selection-v1.json`) |
| Comparisons | `experiments/comparisons/` (29 new files) |
| Over/under runs and calibration reports | `experiments/over_under_2_5/`, `experiments/calibration/` |
| How the runs were made, checked and kept | `docs/verification/2026-12-28_m3_stage_d_evidence.md` |

`pla runs verify` checks the records. With the data and the local forecast files, `pla runs recheck`, `pla over-under recheck` and `pla runs calibration RUN_ID --recheck` recalculate them. Forecast files and diagnostic records hold values for single matches, so they are not published; the diagnostic section and Figure 6 rest on those local records.

## Review

An independent review accepted every stage. It reproduced:

- all 22 selection decisions from the run records;
- all 29 season t intervals, and the over/under differences from the stored totals;
- the calibration ranges, and the goals models' bin counts and mean forecasts;
- the probabilities of the 372 replayed forecasts from their recorded rates.

It did **not** reproduce the match results, the model fits, the path of the solver or the physical backup, and the bootstrap intervals are not among the items it lists. Those rest on the project's own checks and local evidence.
