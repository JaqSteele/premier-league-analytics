# 1X2 forecast metrics

Metric definitions version **1** (`METRICS_VERSION = "1"` in `src/pla/evaluation/metrics.py`). Any change to a definition, tolerance or validation rule increases the version. `score_summary()` includes the version in its output (`metrics_version`); the per-match score arrays do not carry it, so anything that stores per-match scores must record the version separately. Decision: D-001.

## Role of each metric

| Metric | Role | Range | Better |
| --- | --- | --- | --- |
| Log loss (natural log) | **Sole primary metric; the only metric used to select models and hyperparameters** | 0 to +∞ | Lower |
| Ranked probability score (RPS) | Secondary; never used for selection | 0 to 1 | Lower |
| Brier score | Secondary; never used for selection | 0 to 2 | Lower |
| Accuracy | Secondary diagnostic; never used for selection | 0 to 1 | Higher |

These definitions cover 1X2 forecasts only. Binary goal-line metrics (RQ2) are defined separately when that work starts.

## Conventions

- **Outcome order** is fixed: home win (H, index 0), draw (D, index 1), away win (A, index 2). Probability columns follow the same order. `OUTCOMES = ("H", "D", "A")`, `HOME = 0`, `DRAW = 1`, `AWAY = 2`.
- **Outcomes** come from full-time goals: home goals greater than away goals is H, equal is D, fewer is A (`outcome_index(home_goals, away_goals)`).
- **Forecasts** for *n* matches are an `(n, 3)` array `p`; outcomes are an `(n,)` array `o` of indices.
- Forecast probabilities are converted to a float64 copy before any metric is calculated, and every per-match metric array is float64. `outcome_index()` compares goals in their accepted integer or float type (exact for whole numbers) and returns int64 outcome indices. Inputs are never modified.

## Definitions (per match *i*)

**Log loss:** `LL_i = -ln(p[i, o_i])`.
- If the observed outcome had probability 0, `LL_i = +∞`. Probabilities are not clipped, and no warning is issued.
- If the observed outcome had probability 1, `LL_i = +0.0` (never `-0.0`).
- Zero probabilities on outcomes that did not happen are allowed.

**RPS:** with cumulative forecasts `F1 = p_H` and `F2 = p_H + p_D`, and cumulative outcomes `O1 = 1 if H else 0` and `O2 = 1 if H or D else 0`:

`RPS_i = ((F1 - O1)^2 + (F2 - O2)^2) / 2`

`F2` is computed as `p_H + p_D`, not `1 - p_A`: rows may differ from 1 by up to the row-sum tolerance, and the definition uses the row's own values. RPS depends on the outcome order; the draw must be in the middle.

**Brier score:** `B_i = sum over k in {H, D, A} of (p[i, k] - [o_i = k])^2`. This is the sum form (range 0 to 2), not the mean over outcomes.

**Accuracy:** let `m` be the number of outcomes whose probability equals the row maximum *exactly*. The match scores `1/m` if its observed outcome is one of them, otherwise 0. There is no floating-point tie tolerance: values one representable step apart are not tied. A uniform forecast scores 1/3 whatever the outcome.

## Aggregation

Every aggregate is the arithmetic mean of per-match scores: `mean_score(values) = math.fsum(values) / n`, in float64.

- The input must be 1-D and non-empty, with the same type rules as probabilities. NaN and -∞ are rejected.
- +∞ propagates: if any per-match log loss is +∞, the mean log loss is +∞.
- If `math.fsum` encounters an overflow while aggregating finite values, `mean_score` raises `EvaluationInputError` and the mean is not computed; no value is clipped, discarded or altered. The overflow can occur at an intermediate step of the summation, even when cancellation would make the mathematical sum of the inputs finite. This check applies even when +∞ is also present. It cannot arise from the metrics themselves: the largest finite per-match log loss is about 744.44, and RPS, Brier score and accuracy are at most 2.
- `math.fsum` rounds the sum of the values it receives correctly. The per-match values themselves come from NumPy arithmetic and `log`, which can differ in the last bits between platforms or NumPy builds, so results are **not** guaranteed to be bitwise identical across machines. Tests compare with tolerances (about 1e-12 for values, 1e-15 for order-sensitive checks).

`score_summary(probs, outcomes)` returns `n`, `log_loss`, `n_log_loss_infinite`, `rps`, `brier`, `accuracy` and `metrics_version`, each mean computed with `mean_score` from the per-match scores.

## Infinite log loss

A forecast that gives probability 0 to the outcome that happened has infinite log loss, and so does any mean that includes it. This is reported, never hidden: `n_log_loss_infinite` (the number of matches with infinite log loss) must be shown with every aggregate log-loss result.

**Future consideration (M2.2 design, not decided here):** per-match log-loss differences between two models are undefined (`∞ − ∞ = NaN`) when both give probability 0 to the same observed outcome, and infinite when only one does. How paired comparisons and bootstrap intervals treat such models must be decided before any model comparison.

## Validation

Every public function validates its inputs; failures raise `EvaluationInputError` (a `ValueError`), naming the input, the rule broken and, where rows are involved, how many rows failed and the first five failing row indices (0-based).

**Probabilities (`probs`):**
- Numeric array-like inputs with an integer or float type are accepted: NumPy arrays, nested lists or tuples of plain numbers, and other objects that NumPy converts to such an array. They are converted to a float64 copy.
- Rejected: booleans, strings, bytes-like inputs (`bytes`, `bytearray`, `memoryview`), NumPy masked arrays (even with nothing masked, because conversion would silently discard the mask), complex values, `None` and other non-numeric elements, and object-dtype arrays. Bytes-like objects and masked arrays are also rejected when nested inside lists or tuples. Lists and tuples are checked element by element before conversion, because NumPy would silently turn `True` into 1.
- Shape exactly `(n, 3)` with `n ≥ 1`.
- Every value finite and within [0, 1], with no tolerance at either end.
- Every row sum within an absolute 1e-9 of 1 (`SUM_TOL`).
- Never clipped or renormalised.

**Outcomes (`outcomes`):**
- Integer or float values accepted only if finite, whole-valued and in {0, 1, 2}; converted to a new int64 array (`as_outcome_index`). So `1.0` is accepted.
- Booleans (including any `bool` inside a list and NumPy boolean arrays), strings and labels such as `"H"`, bytes-like inputs, masked arrays, fractional values, NaN, ±∞ and out-of-range numbers are rejected.
- 1-D, non-empty, and the same length as `probs`.

**Goals (`outcome_index`):** finite whole numbers ≥ 0 (integer or float types), 1-D, non-empty, home and away of equal length; the same type rules as outcomes.

## Public API (`pla.evaluation`)

| Name | Purpose |
| --- | --- |
| `OUTCOMES`, `HOME`, `DRAW`, `AWAY` | Fixed outcome order and indices |
| `as_outcome_index(values)` | Validate outcome indices; returns int64 |
| `outcome_index(home_goals, away_goals)` | Goals to outcome indices |
| `validate_forecasts(probs, outcomes)` | Validated float64 `(n, 3)` and int64 `(n,)` copies |
| `log_loss_per_match`, `rps_per_match`, `brier_per_match`, `accuracy_per_match` | Per-match scores, float64 `(n,)` |
| `mean_score(per_match)` | Arithmetic mean as above |
| `score_summary(probs, outcomes)` | All means plus `n`, `n_log_loss_infinite`, `metrics_version` |
| `METRICS_VERSION`, `SUM_TOL` | Definition version and row-sum tolerance |
| `EvaluationInputError` | Raised for every validation failure |

The metric code converts its inputs to NumPy arrays; it does not load files or use pandas. Calibration diagnostics and DataFrame helpers are deferred to later stages.

Validating forecast tables, matching them to matches and results, and comparing runs with these metrics: `docs/evaluation.md`.
