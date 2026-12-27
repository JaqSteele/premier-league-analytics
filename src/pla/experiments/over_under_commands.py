"""`pla over-under ...`: experiments on over/under 2.5 goals, separate from the 1X2 runs (D-064).

The same rules as `pla run`: validation seasons only, data through `load_validation_data`, a
clean working tree unless `--allow-dirty` is given, and new ids only. A season-ahead source needs
a verified selection of its 1X2 family.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pla import paths
from pla.evaluation import build_scope
from pla.evaluation.over_under import paired_differences, run_over_under
from pla.evaluation.periods import check_scorable_seasons
from pla.experiments import commands
from pla.experiments.over_under import (
    check_over_under_id,
    load_over_under_result,
    over_under_run_ids,
    read_over_under_record,
    write_over_under_run,
)
from pla.experiments.store import DEFAULT_EXPERIMENTS_DIR, OVER_UNDER_DIR, RunStoreError
from pla.ingest.openfootball import season_range
from pla.models.over_under import OVER_UNDER_MODELS, PREFIX, create_over_under_model


def add_parsers(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("over-under", help="over/under 2.5 goals: a separate experiment")
    actions = parser.add_subparsers(dest="over_under_command", required=True)
    p_run = actions.add_parser("run", help="run a model on validation seasons and save it")
    p_run.add_argument("--model", required=True, choices=sorted(OVER_UNDER_MODELS))
    p_run.add_argument("--run-id", required=True, help=f"new, unique id starting with {PREFIX}")
    p_run.add_argument("--seasons", default=commands.DEFAULT_RUN_SEASONS)
    configuration = p_run.add_mutually_exclusive_group()
    configuration.add_argument("--config", help="JSON file: configuration of the 1X2 source model")
    configuration.add_argument("--selection", metavar="ID", help="for season-ahead sources")
    p_run.add_argument("--allow-dirty", action="store_true", help="record uncommitted changes")
    p_show = actions.add_parser("show", help="show one run, or list them all")
    p_show.add_argument("run_id", nargs="?")
    p_re = actions.add_parser("recheck", help="re-score a stored run")
    p_re.add_argument("run_id")
    p_cmp = actions.add_parser("compare", help="paired differences A - B; description only")
    p_cmp.add_argument("run_a")
    p_cmp.add_argument("run_b")
    for p in (p_run, p_show, p_re, p_cmp):
        p.add_argument("--experiments-dir", default=str(DEFAULT_EXPERIMENTS_DIR))
        p.add_argument("--processed-dir", default=str(paths.PROCESSED))


def _print_scores(record: dict) -> None:
    print("season\tn\tover\tlog_loss\tbrier\taccuracy\tmean P(over)")
    for season, s in [*record["by_season"].items(), ("all", record["overall"])]:
        scores = [f"{s[k]:.6f}" for k in ("log_loss", "brier", "accuracy", "mean_p_over")]
        print("\t".join([season, str(s["n"]), str(s["n_over"]), *scores]))


def _run(args: argparse.Namespace) -> int:
    experiments_dir = Path(args.experiments_dir)
    check_over_under_id(args.run_id)
    if (experiments_dir / OVER_UNDER_DIR / args.run_id).exists():
        raise RunStoreError(f"over/under run {args.run_id!r} already exists; ids are never reused")
    seasons = season_range(args.seasons)
    check_scorable_seasons(seasons)  # season roles are checked before any data is read
    source = args.model.removeprefix(PREFIX)
    config = commands.model_configuration(source, args.config, args.selection, experiments_dir)
    model = create_over_under_model(args.model, config)
    state = commands.run_state(args.allow_dirty)
    data = commands.load_validation_data(Path(args.processed_dir))  # D-036
    scope = build_scope(data, seasons)
    if args.selection is not None:
        commands.require_usable_selection(experiments_dir, args.selection, data, scope.scope_sha256)
    result = run_over_under(
        model,
        data,
        scope,
        run_id=args.run_id,
        git_commit=None if state is None else state.commit,
        git_dirty=None if state is None else state.dirty,
    )
    path = write_over_under_run(result, experiments_dir)
    print(f"Over/under 2.5 run {args.run_id}: {args.model}")
    _print_scores(read_over_under_record(experiments_dir, args.run_id))
    print(f"Record: {path / 'run.json'}")
    return 0


def _show(args: argparse.Namespace) -> int:
    experiments_dir = Path(args.experiments_dir)
    if args.run_id is None:
        names = over_under_run_ids(experiments_dir)
        print("\n".join(names) if names else "No over/under runs recorded.")
        return 0
    record = read_over_under_record(experiments_dir, args.run_id)
    print(f"Over/under 2.5 run {args.run_id}: {record['manifest']['model_id']}")
    print(json.dumps(record["manifest"]["config"]["model"], sort_keys=True))
    _print_scores(record)
    return 0


def _recheck(args: argparse.Namespace) -> int:
    data = commands.load_validation_data(Path(args.processed_dir))
    load_over_under_result(Path(args.experiments_dir), args.run_id, data)
    print(f"{args.run_id}: OK, every recalculated value agrees")
    return 0


def _compare(args: argparse.Namespace) -> int:
    for run_id in (args.run_a, args.run_b):
        check_over_under_id(run_id)
    data = commands.load_validation_data(Path(args.processed_dir))
    a, b = (
        load_over_under_result(Path(args.experiments_dir), run_id, data)
        for run_id in (args.run_a, args.run_b)
    )
    print(f"{args.run_a} - {args.run_b}, over/under 2.5 (lower is better; description only)")
    for name, d in paired_differences(a, b).items():
        seasons = "; ".join(f"{s} {v:.6f}" for s, v in d["by_season"].items())
        print(f"{name}: {d['overall']:.6f} [{seasons}]")
    return 0


def handle(args: argparse.Namespace) -> int:
    handlers = {"run": _run, "show": _show, "recheck": _recheck, "compare": _compare}
    return commands.guarded(handlers[args.over_under_command], args)
