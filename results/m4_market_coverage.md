# M4: can historical market prices be obtained for the benchmark?

## Summary

Before any price is bought, this check asked whether one provider, [The Odds API](https://the-odds-api.com/historical-odds-data/), listed Premier League match-result (1X2) markets when the project would need them. It used free metadata only: which bookmakers had a listing, and when it was last read. **No price or result was requested or seen.**

- **Same cutoff (midnight before the match).** All 90 sampled final-test fixtures had fresh listings from at least three bookmakers in the panel selected by the prespecified coverage rule. The rule set beforehand gives **Go**: buying prices is worth considering.
- **Near closing (10 minutes before kickoff).** 89 of 90. The other fixture was not checked because of a kickoff conflict. This figure hides a weakness: two of the ten panel bookmakers were often absent.
- **Development data is thinner.** In 2020-21, coverage was 27 of 30 at the cutoff, and listings had been read less recently.
- **What it does not show.** A listing is not a price. Nothing here shows that prices are complete, accurate or available to bet at, that bookmakers are independent, or that any model could beat them.

The final test remains locked, and no benchmark has been declared eligible.

## Method

All rules were fixed before the first request.

| Element | Rule |
|---|---|
| Seasons | 2020-21 (development) and 2023-24, 2024-25, 2025-26 (final test). The completed holdout, 2021-22 and 2022-23, was excluded |
| Sample | Each season split by date into six blocks; five fixtures per block chosen by a hash of the fixture ID. 120 in total |
| Sample size | 72 fixtures if a listing request cost 2 credits, 120 if a two-fixture pilot showed that it cost 1. It cost 1 |
| Same cutoff | 00:00 UK time on match day, matching the project's rule that forecasts use results up to the day before |
| Near closing | 10 minutes before the provider's kickoff time |
| Fresh | Last read no more than 15 minutes before the requested time |
| Panel | Bookmakers, not exchanges, listed for at least 90% of the final-test sample and 80% in each season. Up to ten, one per brand, ranked by same-cutoff coverage |
| Covered | At least three panel bookmakers with a fresh listing |
| Go | At least 87 of 90 covered, and 27 of 30 in every final-test season |

The run used 341 of 500 free credits in 341 requests, with no errors or repeats.

## Results

### Coverage

| Season | Role | Same cutoff | Near closing | Median bookmakers per fixture, same cutoff |
|---|---|---|---|---|
| 2020-21 | Development | 27/30 | 30/30 | 16 |
| 2023-24 | Final test | 30/30 | 29/30 | 28.5 |
| 2024-25 | Final test | 30/30 | 30/30 | 30 |
| 2025-26 | Final test | 30/30 | 30/30 | 36 |

Every block of every final-test season had 5 of 5 covered at the same cutoff. The three misses in 2020-21 were in blocks 2 (one) and 5 (two); each had two fresh panel bookmakers instead of three.

If fixtures were independent, 90 of 90 would give a one-sided 95% lower bound of 96.7% for true coverage. They are not fully independent, so the real uncertainty is larger.

### Freshness

| Season, same cutoff | Listings | Fresh | Request to snapshot, median | Snapshot to last read, median | Request to last read, median (max) |
|---|---|---|---|---|---|
| 2020-21 | 542 | 78.6% | 5.0 min | 8.1 min | 13.1 min (23.9) |
| 2023-24 | 934 | 99.9% | 4.3 min | 1.2 min | 5.6 min (15.5) |
| 2024-25 | 1,019 | 99.9% | 4.4 min | 0.9 min | 5.3 min (16.6) |
| 2025-26 | 1,189 | 100% | 4.4 min | 0.7 min | 5.1 min (14.7) |

![Share of listings read within a given time of the cutoff, by season](figures/m4_listing_age.svg)

The provider took snapshots every 10 minutes until September 2022 and every 5 minutes afterwards. In 2020-21 many listings fell just outside the limit: 94% had been read within 16 minutes. The limit was not changed. Near closing, 99.3% of 2020-21 listings were fresh.

"Last read" is when the provider last saw the market, not when the bookmaker last changed the price.

### The panel, and its weakness near closing

The rule selected BetOnline.ag, BoyleSports, Casumo, Coral, 1xBet, Paddy Power, Pinnacle, William Hill, Betway and Marathon Bet. Twenty-three bookmakers met the coverage rule. The last places were decided by a single fixture: Coolbet and Ladbrokes, listed for 89 of 90, just missed.

![Panel listings near closing](figures/m4_near_closing_panel.svg)

Near closing, BoyleSports was listed for only 10 of 89 fixtures and BetOnline.ag for 69. Coverage stayed high because only three of ten were needed. **A panel chosen at the cutoff should not be assumed to work near closing.**

Three panel members (BoyleSports, Casumo and Coral) had no same-cutoff listings in the 2020–21 sample, so the complete panel cannot be tested at that cutoff on these development observations.

### Exchanges and other named sources

Fixtures with a same-cutoff listing, out of 30 per season:

| Source | 2020-21 | 2023-24 | 2024-25 | 2025-26 |
|---|---|---|---|---|
| Pinnacle | 30 (22 fresh) | 30 | 30 | 30 |
| Betfair Exchange | 30 (23 fresh)* | 30 | 30 | 30 |
| Matchbook | 30 (20 fresh) | 30 | 30 | 30 |
| Smarkets | 0 | 0 | 22 | 30 |
| Bet365 | Not offered for this league | | | |

\* In 2020-21 these listings use an older key, `betfair`, always with a lay market. The collection script looked only for the current keys, so its own report shows 0. The separate recalculation found this. It affects neither the panel nor the verdict.

### The kickoff conflict

For one 2023-24 fixture the provider's kickoff at the cutoff was 30 minutes earlier than the project's record. The rule allows 15 minutes, so no near-closing request was made, and the fixture counts as not covered near closing. Its same-cutoff listing was covered. This would fit a delay announced on match day, but the stored data cannot confirm the cause. A second fixture (2025-26) differed by exactly 15 minutes, which the rule allows; its near-closing request was therefore 25 minutes before the project's recorded kickoff. Both classifications stand as made.

## Limits

- **Listings, not prices.** Whether home, draw and away prices are all present and plausible can be checked only in paid data.
- **Not liquidity.** Neither a bookmaker listing nor an exchange listing shows how much could be bet, or at what price.
- **Not independence.** Bookmakers can share an owner or a price supplier. Ten names may hold fewer than ten opinions.
- **Not eligibility.** Go was an exploratory rule about whether to consider buying. The benchmark rules in decision D-073 must still be written and published first.
- **Not profitability.** No model, price or result was compared.
- **Selection effect.** The panel was chosen on the same 90 fixtures used to report its coverage, so that figure is likely to be slightly high. As a rough check made afterwards, panels chosen on any two final-test seasons covered all 30 sampled fixtures in the third.
- **Shared times.** The 120 fixtures fall on 102 dates, and 33 share a date with another. An outage could affect several at once.
- **Small blocks.** Five fixtures per block can reveal a large gap in part of a season, not measure a small one.
- **Limited development data.** Provider history starts in June 2020. With the holdout excluded, 2020-21 is the only full development season. The provider's dates also allow the 92 matches played after the restart of 2019-20, which were not checked.

## Reproducibility

A separate program, sharing no code with the collection script, rebuilt the sample, request sequence, matching, ages, panel, coverage, verdict and credits from the stored metadata. See the [verification record](../docs/verification/2026-12-30_m4_coverage_verification.md). The provider's terms do not allow its data to be redistributed as a data product, so only aggregates are published here.
