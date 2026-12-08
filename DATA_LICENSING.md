# Data licensing

Terms checked on 2026-12-06 from live provider pages. Reported by Jaq on 2026-12-08, at the start of M2.3: the openfootball/england repository was re-checked and its data is described as public domain (CC0-1.0). This check was reported by Jaq and has not been independently verified by Claude; it is not an independent legal or licensing assessment. It concerns openfootball/england, from which the data in use is taken; the table below lists the openfootball/football.json export, whose terms were last checked on 2026-12-06. The other sources are not used and were not re-checked. This is a reading of published terms, not legal advice. Where terms are silent, this file says "silent", never "permitted". This file is the project's licensing reference. Each source name links to that provider's own terms, which are the authoritative text and should be read before relying on a source; the summary below may become out of date if a provider changes its terms.

| Source | Private experimentation | Non-commercial research / modelling | Academic publication | Public GitHub (code that fetches) | Redistribute data | Commercial product | Status here |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [openfootball/football.json](https://github.com/openfootball/football.json) | Yes | Yes | Yes | Yes | Yes (public domain) | Yes for the data | Enabled (M1) |
| [The Odds API](https://the-odds-api.com/terms-and-conditions.html) | Yes | Yes ("train statistical and machine learning models" permitted) | Yes (derived values) | Yes, key secret | No (no resale as standalone product) | Yes for display / derived values | Planned M4, paid |
| [Football-Data.co.uk](https://football-data.co.uk/contact.php) | Yes | Unclear: "academic research" allowed, "AI data training" excluded | Unclear | Light, max twice/week automated | No | No | Disabled (decision D-004) |
| [TheStatsAPI](https://www.thestatsapi.com/terms) | Yes | Unclear: ML silent, caching limited | Unclear | Yes, key secret | No | Display in own app | Disabled, Q2 |
| [StatsBomb Open Data](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf) | Yes | Yes | Yes, with StatsBomb logo | Yes | No | No (incl. derived analysis) | Research only |
| FBref / Understat | Not used | No (AI training barred / no licence) | Facts only | No scraping | No | No | Excluded |

## Rules

1. No raw, interim or processed data is committed. `data/` is git-ignored.
2. Every ingested row carries `licence_tier`. Outputs derived from non-public-domain tiers are not committed to `results/` unless this file says that output type is allowed.
3. Football-Data.co.uk: manual download or at most two automated downloads per week, and only after Q1 is resolved.
4. StatsBomb-derived published analysis must carry the StatsBomb logo and attribution, and is never used commercially.
5. Terms are re-checked at the start of each milestone and the date above updated.
