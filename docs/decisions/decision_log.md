# Decision log

Accepted entries were decided by Jaq on 2026-12-06 after review with ChatGPT. Proposed entries drew no objection but have not been explicitly accepted. Reviewers (ChatGPT, DeepSeek) may challenge any entry; challenges are investigated and recorded here.

| ID | Date | Decision | Reason | Status |
| --- | --- | --- | --- | --- |
| D-001 | 2026-12-06 | Lead metric is log loss, with RPS for 1X2; accuracy and macro-F1 secondary | Goal is calibrated probabilities, not picks | Proposed |
| D-002 | 2026-12-06 | Chronological walk-forward evaluation; final test seasons opened once | Prevents leakage and overfitting | Proposed |
| D-003 | 2026-12-06 | Market order: 1X2, O/U 2.5, corners, player shots | Data abundance and licensing clarity | Proposed |
| D-004 | 2026-12-06 | Football-Data.co.uk disabled as a model-training source until its position is clearer | Its line between academic research and AI data training is ambiguous; we do not assume our modelling falls outside the restriction | Accepted |
| D-005 | 2026-12-06 | StatsBomb Open Data research-only | Agreement bars commercial use of data and derived analysis | Proposed |
| D-006 | 2026-12-06 | openfootball is the first ingested source | Only source cleared for every tier | Proposed |
| D-007 | 2026-12-06 | Provider-neutral long-format schema with licence_tier per row | Provider independence, licence enforcement | Proposed |
| D-008 | 2026-12-06 | Parquet storage, no database server; DuckDB added only when queries need it | Simple on Windows; migrates to PostgreSQL later | Proposed |
| D-009 | 2026-12-06 | uv with Python 3.11 for an isolated environment and lock file | Isolation and reproducibility | Accepted |
| D-010 | 2026-12-06 | No scraping without explicit licence | Terms bar it or no licence exists | Proposed |
| D-011 | 2026-12-06 | Headline backtests use average / single-bookmaker prices, not best-of-market | Maximum prices overstate achievable returns | Proposed |
| D-012 | 2026-12-06 | MIT licence for code; data excluded | Standard; data rights stay with providers | Proposed |
| D-013 | 2026-12-06 | Public repository from the outset, holding only appropriately licensed code and documentation: no restricted datasets, credentials or API keys | Owner's decision | Accepted |
| D-014 | 2026-12-06 | Final test set: 2023/24, 2024/25, 2025/26. Paper tracking on live 2026/27 | Reconciles the three-held-out-seasons objective with Q9 | Accepted |
| D-015 | 2026-12-06 | Timestamps never manufactured. Match date, kickoff time and result availability are separate; missing ones stay null. Point-in-time rule uses strictly earlier match dates | Invented times give false confidence in leakage control | Accepted |
| D-016 | 2026-12-06 | Season counts validated, not assumed; missing fixtures, duplicates and unresolved team names reported | A target is a check, not a fact | Accepted |
| D-017 | 2026-12-06 | Research objective is forecast quality and calibration; profitability is a hypothesis, never a target | Prevents forcing results to fit a hoped-for edge | Accepted |
| D-018 | 2026-12-06 | M1 scope: skeleton plus openfootball results only; no models, paid subscriptions or extra data sources | Owner's instruction | Accepted |
| D-019 | 2026-12-06 | M1 uses openfootball's football.json export (EPL from 2010/11) rather than parsing the text files (2000/01 onward) | JSON is unambiguous to parse; 16 completed seasons meet the 15-season objective. Text parsing is optional M1b (Q12) | Proposed |
| D-020 | 2026-12-06 | Tests use synthetic data only, and CI runs them on Windows and Linux | Public CI never needs restricted data; verifies the Windows setup | Proposed |
