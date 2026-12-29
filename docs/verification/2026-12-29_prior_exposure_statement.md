# Prior exposure to protected seasons: disclosure and owner's declaration

Date: 2026-12-29. This statement supports D-073 (Accepted 2026-12-29) and the dated clarification of D-041 in the [decision log](../decisions/decision_log.md).

It records what is known about earlier use, outside this project, of seasons that this project protects. It changes no calculation, record, decision or result.

## Summary

- A separate football forecasting project has used Premier League results from 2020-21 to 2025-26. These include both seasons of the selection holdout and all three final-test seasons.
- The owner declares that the projects were developed separately and that no findings were knowingly transferred into this one.
- **No influence on this project has been demonstrated. Indirect influence cannot be independently excluded.**
- M3 stands as published. The final test stays locked.

## Sources of this statement

| Information | Source | Checked from this repository? |
| --- | --- | --- |
| Use of historical results by the other project | Independent cross-project review, as reported to this project by the owner | No. The other repository was not opened for this statement |
| Separate development, no knowing transfer | Owner's declaration | No. It is a declaration, not a test result |
| What this project's experiments read and recorded | Published records and the [holdout evidence note](2026-12-29_m3_holdout_evidence.md) | Yes |

## Reported external use

| Reported finding | Seasons | Relation to this project |
| --- | --- | --- |
| Results used to reconstruct current team strengths and support later fixture forecasts | 2020-21 to 2025-26 | One validation season, both holdout seasons and all final-test seasons |
| Diagnostic of how sensitive ratings are to their starting values | Involves those seasons | Similar in kind to the `c` and `Delta` settings of D-040 and D-041 |
| Historical comparisons of forecasts | Earlier seasons | Within this project's development period, so not a protected-season exposure |
| Elo with equivalent Davidson probability mathematics and effective outcome smoothing | Not applicable | Shared mathematics. Season transition, starting ratings and historical policies differ |
| Separately developed feature-based Poisson regression | Not reported | Not used here. Any reuse needs a provenance review (D-073) |

An external Elo robustness assessment was committed on 16 December 2026, before D-041 was accepted on 26 December 2026. This establishes the order of those recorded events. It does not establish when the design choices were first conceived, what anyone knew at the time or whether external findings influenced those choices. No external performance figure or parameter value is recorded in this statement.

## Owner's declaration

Jaq Steele declares, on 2026-12-29:

- The two projects were developed separately.
- External model performance findings, tuned parameters, protected-season results and recommendations derived from those results were not knowingly transferred into this project's model design, tuning grid or finalist selection.

The owner also accepts that prior exposure must be disclosed and that indirect influence cannot be independently excluded.

## Exposure and influence

**Exposure** means that a person, tool or reviewer had contact with results or findings from a protected season. **Influence** means that such contact changed a choice made here.

- Exposure is reported and is disclosed here.
- Influence has not been demonstrated. Similar mathematics is not evidence of it.
- This repository can show which files its experiments read and when decisions were published. It cannot show what a person already knew. The owner's declaration establishes their account of separate development and no knowing transfer. Indirect influence cannot be independently excluded.

## Effect on existing evidence

| Item | Position |
| --- | --- |
| M3 calculations, records and decisions | Unchanged |
| Selection of Davidson Elo v1 (D-072) | Unchanged |
| D-041 | Text unchanged. Its statement about Elo results on real data describes this project, and a dated clarification has been added |
| Holdout seasons 2021-22 and 2022-23 | Held out from development in this project's experiments. They were not free of prior exposure outside it |
| Final-test seasons 2023-24 to 2025-26 | Locked in this project. A future evaluation is controlled historical research, not a blind test |

## Limitations to carry forward

- The size and direction of any indirect influence cannot be measured.
- The development seasons have been studied more than this project's own number of runs shows.
- Under D-073, the final-test seasons do not count towards any claim that needs genuinely untouched prospective seasons.
- Later choices, such as challenger features, market rules and the final uncertainty method, are more exposed than the frozen Elo model. D-073 sets rules for them.

## Earlier known contact

Contact already on record is unchanged: the manual check of 15 individual final-test results in M1-A (D-024), the reading of all seasons during data preparation, and the access-time event described in the [holdout evidence note](2026-12-29_m3_holdout_evidence.md#access-time-of-the-combined-results-file).

## Updates

Under D-073 this disclosure is reviewed before challenger development, updated at the final freeze and published with the final results. Later information is added with its date; this text is not rewritten.
