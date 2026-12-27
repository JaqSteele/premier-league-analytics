# M3 Stage A: provenance of the goals-model design

The design in D-051 to D-060 was worked out before any code was written, on invented data only. No Premier League result was fitted, and no selection-holdout or final-test result was read. The evidence is kept outside the repository, in an archive.

| | |
| --- | --- |
| Accepted archive | `m3-stage-a-review-v2.zip` (52 files, 95,853 bytes) |
| SHA-256 | `6b4ad0be7fdd49d45b1d1f09bb2bff90add9dd28311c89ed67da2a981a24c14b` |
| Accepted | 2026-12-27, by Jaq, after an independent review of the archive (51 manifest entries verified) |
| Superseded archive | `m3-stage-a-review.zip`, SHA-256 `1a58c82aa23bcb51dffaba22796b2d9e54a41cf20eac21c4a47c8ec0c24db112`. Its errors are listed in the accepted archive's `CHANGES_AND_AUDIT.md`; do not use its results |
| Repository at the time | `a72fa1411e1e299bd15f948984135bdd100251e6` |
| Software | Python 3.11, NumPy 2.4.6; SciPy 1.17.1 and mpmath 1.4.1 for reference values only |

## What the simulations showed

KL divergence from the true probabilities, times 1,000; lower is better. Standard errors in brackets. The leagues were generated from the fitted model's own family, with strengths, drift and promotion effects chosen by hand, so they test the mathematics and not real football.

- **Two-stage against joint Dixon-Coles:** differences from −0.133 (0.022) to +0.008 (0.012) over six settings and 2,400 leagues. Practically indistinguishable in these settings; no general equivalence or consistency is claimed.
- **rho can hurt:** two-stage was worse than independent Poisson with one season of data (+0.683 (0.070)) and when the true rho was 0 (+0.200 (0.016)).
- **New-team offset −0.10:** 9.68 against 11.77 without it when promoted teams were weaker, but 10.66 against 9.60 when they were not. Hence delta is tuned.
- **Season-ahead tuning is not free:** against the fixed default, −1.51 (0.32) when strengths changed slowly, **+0.93 (0.14)** at a medium rate and +0.15 (0.22) when they changed fast. The longest and the shortest half-life were each chosen under slow and fast change.
- **Against Elo:** two-stage was better by 0.001 to 0.003 in log loss in three invented leagues. Eight of nine pairwise comparisons were unresolved and the ninth was only just resolved. An unresolved result on real data is quite likely.

## Accepted limitations

- The first-season offset ends abruptly: a team's attack estimate then moves by about 0.06 without a new result.
- A returning team among a date's targets changes that date's other forecasts, by up to 0.0007.
- The grid is a judgement informed by these simulations, not an established optimum, and choices at its edges are likely.
- The simulations are engineering evidence, partly informed by earlier results. They are not pre-registered validation.

## Repository reference values

`tests/references/goals_references.json` was made anew for the repository by `scripts/goals_references.py`, from its own invented league. It is not a copy of the archive's reference file.
