"""Command line entry point: `pla ingest`, `pla validate`, `pla run`, `pla runs ...`,
`pla over-under ...` and `pla holdout ...`."""

from __future__ import annotations

import argparse
import sys

from pla import paths
from pla.experiments import commands as experiment_commands
from pla.experiments import holdout_commands, over_under_commands
from pla.ingest.openfootball import season_range
from pla.pipeline import DateIntegrityError, ingest, validate_and_publish

DEFAULT_SEASONS = "2010-11:2025-26"  # completed seasons available from football.json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pla", description="Premier League analytics tools")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="download (or re-use cached) raw data and parse it")
    p_ing.add_argument("provider", choices=["openfootball"])
    p_ing.add_argument("--seasons", default=DEFAULT_SEASONS, help="e.g. 2010-11:2025-26 or 2023-24")
    p_ing.add_argument("--refresh", action="store_true", help="download again even if cached")

    p_val = sub.add_parser("validate", help="check interim data, write report and processed tables")
    p_val.add_argument("provider", choices=["openfootball"])

    experiment_commands.add_parsers(sub)
    over_under_commands.add_parsers(sub)
    holdout_commands.add_parsers(sub)

    args = parser.parse_args(argv)
    if args.command in ("run", "runs"):
        return experiment_commands.handle(args)
    if args.command == "over-under":
        return over_under_commands.handle(args)
    if args.command == "holdout":
        return holdout_commands.handle(args)
    if args.command == "ingest":
        s = ingest(args.provider, season_range(args.seasons), refresh=args.refresh)
        print(
            f"Ingested {len(s.seasons)} seasons ({len(s.downloaded)} downloaded, {len(s.cached)} cached): "
            f"{s.matches} matches, {s.results} results -> {paths.INTERIM}"
        )
        print(f"Date overrides applied: {s.date_overrides_applied} (configs/date_overrides.csv)")
    elif args.command == "validate":
        try:
            r = validate_and_publish(args.provider)
        except DateIntegrityError as exc:
            print(f"Validation failed: {exc}", file=sys.stderr)
            return 1
        t = r.totals
        print(f"Validated {t['seasons']} seasons, {t['matches']} matches.")
        print(f"Date errors: {t['date_errors']}; date warnings: {t['date_warnings']}")
        print(f"Seasons with issues: {t['seasons_with_issues'] or 'none'}")
        print(f"Report: {paths.PROCESSED / 'validation_report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
