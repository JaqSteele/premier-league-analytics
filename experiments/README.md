Experiment run records (decision D-035; details in `docs/experiments.md`).

- `<run_id>/run.json`: committed aggregate record (canonical JSON): model, configuration and hashes, git state, data snapshot and scope hashes, overall and per-season metrics. No scores or per-match rows.
- `<run_id>/artifacts/forecasts.parquet`: local forecast table, git-ignored.
- `index.csv`: committed, one row per run, rebuilt from the `run.json` files.

Records are written by `pla run`, checked by `pla runs verify`, and never edited or deleted by hand.
