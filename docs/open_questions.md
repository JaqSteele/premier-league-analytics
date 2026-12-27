# Outstanding questions

| ID | Question | Who can answer | Blocks / status |
| --- | --- | --- | --- |
| Q1 | Does Football-Data.co.uk treat a non-commercial open-source statistical modelling project as "academic research" or "AI data training"? | Provider (owner personally; AI-written requests are ignored) | Decided for now: disabled (D-004) |
| Q2 | Does TheStatsAPI permit ML training, a frozen research snapshot after cancellation, and storage beyond its caching clause? | TheStatsAPI, in writing | Use as core source |
| Q3 | EPL depth of TheStatsAPI historical odds and corner odds | TheStatsAPI or trial (needs approval) | Corners market test |
| Q4 | Betfair historical data licence terms | Owner (needs login) | Exchange benchmark |
| Q5 | API-Football terms (page failed to load 2026-12-06) | Re-check | Player stats option |
| Q6 | Is a Football DataCo fixture licence needed for a commercial betting-adjacent product? | Solicitor | Commercial step only |
| Q7 | Is a paid odds source (from $30/month) acceptable at M4? | Owner | M4 |
| Q8 | Private or public repository first? | Owner | Resolved: public (D-013) |
| Q9 | Which seasons form the final test set? | Owner + reviewers | Resolved: 2023/24 to 2025/26 (D-014) |
| Q10 | How to set priors for promoted teams without licensed Championship data? | Reviewers | Resolved for Elo 2026-12-26: a fixed starting offset, tuned on validation seasons (D-040, D-041). Resolved for the M3 goals models 2026-12-27: the same idea as a prior mean, for a first season after an absence only (D-052, D-056) |
| Q11 | Kickoff times come without a time zone (apparently UK local). Adopt Europe/London as stated zone, or leave `kickoff_utc` empty? | Owner | Empty for now (D-015) |
| Q12 | Extend public-domain history before 2010/11 by parsing openfootball's text files (2000/01 onward)? | Owner | Optional M1b |
| Q13 | Goalless matches have no half-time score in the source (408 matches, all 0-0 at full time). Fill half time as 0-0 with a "derived" flag, or leave null? | Owner + reviewers | Null for now; matters only if half-time features are used |
| Q14 | Which independent source should spot-check a sample of results, given Football-Data is disabled? | Owner | Resolved 2026-12-06: official Premier League match pages (primary), with Wikipedia permanent revisions as a documented fallback. All 80 M1-A sample matches confirmed (`docs/verification/m1a_verification_results.csv`) |
| Q15 | Should 2021/22 and 2022/23 be held out within the development seasons for final model selection before the one-time test? | Owner + reviewers | Resolved 2026-12-08: yes, as a selection holdout opened once at M3; 2010/11 is burn-in and 2011/12 to 2020/21 are validation seasons (D-032) |
