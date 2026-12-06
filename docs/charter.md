# Project charter

**Purpose.** Build an open, reproducible research system that produces calibrated probabilities for English Premier League outcomes and events, and tests honestly whether any gap against betting-market prices is real, persistent and usable after costs.

**What it is.** A research and software-engineering project first. The deliverable is this public repository: data engineering, statistical modelling, machine learning and rigorous out-of-sample evaluation.

**What it is not (for now).** No real-money betting, no automated bet placement, no commercial product, no paid data without the owner's approval. Profitability is a hypothesis to test, never an objective (D-017).

**Scope, phase 1.** EPL only. Markets in order: match result (1X2), total goals (Over/Under 2.5), corners, player shots. Each is added only after its data and licensing are cleared.

**Roles.** Jaq: owner and decision-maker. Claude: primary developer and maintainer. ChatGPT: research lead and statistical reviewer. DeepSeek: independent methodological challenger. No reviewer is assumed correct; criticism is investigated on its merits.

**Success.** (a) A pipeline anyone can rerun from documented, legally obtained data. (b) Models compared with sensible baselines on held-out seasons by pre-registered metrics. (c) An honest answer, positive or negative, on model-versus-market questions. A well-documented negative result counts as success.

**Constraints.** Licensing before ingestion. Chronological evaluation only. Provider-independent schema. No raw or restricted data in Git. README separates implemented from planned. Major methodological choices go to the owner with options and a recommendation.
