"""`pla holdout ...`: the selection-holdout procedure, step by step (D-060, D-068, D-069).

The commands have no option for other folders, seasons, finalists or a dirty working tree. Every
step after the freeze needs the exact hash of the record that was approved. No command commits or
pushes: publishing a record is a separate, deliberate act.
"""

from __future__ import annotations

import argparse

from pla.experiments import commands, holdout
from pla.experiments.records import sha256


def add_parsers(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser(
        "holdout", help="the selection holdout: frozen, opened once, scored once"
    )
    actions = parser.add_subparsers(dest="holdout_command", required=True)
    actions.add_parser("freeze", help="write the freeze record; opens nothing")
    p_open = actions.add_parser("open", help="write the one opening record; reads no result")
    p_open.add_argument("--freeze-sha256", required=True, help="hash of the approved freeze file")
    p_open.add_argument("--approved-by", required=True)
    p_open.add_argument("--approval", required=True, help="when and how it was approved")
    p_open.add_argument("--confirm", required=True, help=f"exactly: {holdout.CONFIRMATION}")
    for name, text in (
        ("forecast", "forecast the finalists that have no forecasts yet; prints no score"),
        ("score", "score all finalists together, once, and record the choice"),
        ("recheck", "forecast and score again, and compare with the records"),
    ):
        p = actions.add_parser(name, help=text)
        p.add_argument("--opening-sha256", required=True, help="hash of the approved opening file")
    actions.add_parser("verify", help="check the records and, if frozen, the frozen code and data")
    actions.add_parser("show", help="print the result as Markdown")


def _workspace() -> holdout.Workspace:
    """Always this project's own repository, data and approved plan."""
    return holdout.Workspace()


def _written(path) -> int:
    print(f"Written: {path}")
    print(f"SHA-256: {sha256(path.read_bytes())}")
    print("Not published yet: commit and push this record before the next step.")
    return 0


def _freeze(args: argparse.Namespace) -> int:
    return _written(holdout.create_freeze(_workspace()))


def _open(args: argparse.Namespace) -> int:
    path = holdout.create_opening(
        _workspace(),
        freeze_sha256=args.freeze_sha256,
        approved_by=args.approved_by,
        approval=args.approval,
        confirmation=args.confirm,
    )
    return _written(path)


def _forecast(args: argparse.Namespace) -> int:
    done = holdout.forecast_holdout(_workspace(), args.opening_sha256)
    for model_id, outcome in done.items():
        print(f"{model_id}: {outcome}")
    print("Nothing was scored. Commit and push the forecast records before scoring.")
    return 0


def _score(args: argparse.Namespace) -> int:
    path = holdout.score_holdout(_workspace(), args.opening_sha256)
    print(holdout.holdout_report(path.parents[1]))
    return _written(path)


def _recheck(args: argparse.Namespace) -> int:
    holdout.recheck_holdout(_workspace(), args.opening_sha256)
    print("OK, every forecast and every score is reproduced exactly")
    return 0


def _verify(args: argparse.Namespace) -> int:
    ws = _workspace()
    report = holdout.verify_holdout(ws.experiments)
    print(f"Stage: {holdout.holdout_stage(ws.experiments)}")
    for warning in report.warnings:
        print(f"warning: {warning}")
    for error in report.errors:
        print(f"error: {error}")
    if report.ok and (ws.folder / holdout.FREEZE).is_file():
        holdout.check_freeze(ws, holdout.read_git_state(ws.root).commit)
        print("The freeze still describes the evidence, code and data")
    print("OK" if report.ok else "FAILED")
    return 0 if report.ok else 1


def _show(args: argparse.Namespace) -> int:
    print(holdout.holdout_report(_workspace().experiments))
    return 0


def handle(args: argparse.Namespace) -> int:
    handlers = {
        "freeze": _freeze,
        "open": _open,
        "forecast": _forecast,
        "score": _score,
        "recheck": _recheck,
        "verify": _verify,
        "show": _show,
    }
    return commands.guarded(handlers[args.holdout_command], args)
