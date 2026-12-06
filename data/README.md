# data/

Everything in this folder except this file is ignored by Git. Data is downloaded locally by `pla ingest` (from M1) and never committed.

- `raw/<provider>/` untouched downloads plus a manifest of file hashes
- `interim/` parsed into the internal schema
- `processed/` validated tables and features
