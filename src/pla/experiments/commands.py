"""`pla run` and `pla runs ...`: run walk-forward experiments and inspect stored runs (D-035).

`pla run` refuses a working tree with uncommitted source changes unless `--allow-dirty` is given
(the dirty state is then recorded), refuses run ids that already exist, and scores validation
seasons only (D-032). Both commands load data with `load_validation_data`, which opens only
burn-in and validation result files (D-036); nothing here opens selection-holdout or final-test
results.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pla import paths
from pla.evaluation import (
    EvaluationInputError,
    build_scope,
    compare,
    run_walk_forward,
)
from pla.evaluation.periods import VALIDATION_SEASONS, check_scorable_seasons
from pla.experiments.data_access import load_validation_data
from pla.experiments.git_state import GitStateError, read_git_state
from pla.experiments.store import (
    DEFAULT_EXPERIMENTS_DIR,
    RunStoreError,
    check_run_id,
    load_run_result,
    read_index,
    read_record,
    verify,
    write_run,
)
from pla.ingest.openfootball import season_range
from pla.models import MODELS, ModelConfigError, create_model

DEFAULT_RUN_SEASONS = f"{VALIDATION_SEASONS[0]}:{VALIDATION_SEASONS[-1]}"
_ERRORS = (
    EvaluationInputError,
    RunStoreError,
    ModelConfigError,
    GitStateError,
    FileNotFoundError,
    ValueError,
)


def add_parsers(sub: argparse._SubParsersAction) -> None:
    p_run = sub.add_parser("run", help="run a model walk-forward on validation seasons and save it")
    p_run.add_argument("--model", required=True, choices=sorted(MODELS))
    p_run.add_argument("--run-id", required=True, help="new, unique id, e.g. base-rate-v1")
    p_run.add_argument("--seasons", default=DEFAULT_RUN_SEASONS, help="validation seasons only")
    p_run.add_argument("--config", help="JSON file with the model configuration")
    p_run.add_argument("--allow-dirty", action="store_true", help="record uncommitted changes")
    p_run.add_argument("--processed-dir", default=str(paths.PROCESSED))
    p_run.add_argument("--experiments-dir", default=str(DEFAULT_EXPERIMENTS_DIR))

    p_runs = sub.add_parser("runs", help="inspect stored runs")
    runs = p_runs.add_subparsers(dest="runs_command", required=True)
    for name, text in (("list", "show the run index"), ("verify", "check records and index")):
        p = runs.add_parser(name, help=text)
        p.add_argument("--experiments-dir", default=str(DEFAULT_EXPERIMENTS_DIR))
    p_show = runs.add_parser("show", help="show one run")
    p_show.add_argument("run_id")
    p_show.add_argument("--experiments-dir", default=str(DEFAULT_EXPERIMENTS_DIR))
    p_cmp = runs.add_parser("compare", help="paired comparison of two stored runs (A - B)")
    p_cmp.add_argument("run_a")
    p_cmp.add_argument("run_b")
    p_cmp.add_argument("--experiments-dir", default=str(DEFAULT_EXPERIMENTS_DIR))
    p_cmp.add_argument("--processed-dir", default=str(paths.PROCESSED))


def _number(value: object) -> str:
    return f"{value:.6f}" if isinstance(value, float) else str(value)


def _run(args: argparse.Namespace) -> int:
    experiments_dir = Path(args.experiments_dir)
    check_run_id(args.run_id)  # before any path is built from it
    if (experiments_dir / args.run_id).exists():
        raise RunStoreError(f"run {args.run_id!r} already exists; run ids are never reused")
    seasons = season_range(args.seasons)
    check_scorable_seasons(seasons)  # season roles are checked before any data is read
    config = None
    if args.config:
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    model = create_model(args.model, config)
    try:
        state = read_git_state(paths.REPO_ROOT)
    except GitStateError:
        if not args.allow_dirty:
            raise
        state = None
    if state is not None and state.dirty and not args.allow_dirty:
        shown = ", ".join(state.changed_paths[:5])
        raise RunStoreError(
            f"uncommitted source changes ({shown}); commit them or use --allow-dirty"
        )
    data = load_validation_data(Path(args.processed_dir))  # burn-in and validation only (D-036)
    scope = build_scope(data, seasons)
    run = run_walk_forward(
        model,
        data,
        scope,
        run_id=args.run_id,
        git_commit=None if state is None else state.commit,
        git_dirty=None if state is None else state.dirty,
    )
    run_dir = write_run(run, experiments_dir)
    overall = run.result.overall
    print(f"Run {args.run_id}: {args.model}, {overall['n']} matches, {run.n_dates} dates")
    print(
        f"log loss {_number(overall['log_loss'])} (infinite: {overall['n_log_loss_infinite']}); "
        f"RPS {_number(overall['rps'])}; Brier {_number(overall['brier'])}; "
        f"accuracy {_number(overall['accuracy'])}"
    )
    print(f"Record: {run_dir / 'run.json'}")
    return 0


def _list(args: argparse.Namespace) -> int:
    rows = read_index(Path(args.experiments_dir))
    if not rows:
        print("No runs recorded.")
        return 0
    columns = ("run_id", "model_id", "seasons", "n_matches", "log_loss", "n_log_loss_infinite")
    print("\t".join(columns))
    for row in rows:
        print("\t".join(row[c] for c in columns))
    return 0


def _show(args: argparse.Namespace) -> int:
    record = read_record(Path(args.experiments_dir), args.run_id)
    evaluation = record["evaluation"]
    manifest = evaluation["manifest"]
    print(f"Run {record['run_id']}: {manifest['model_id']} v{manifest['model_version']}")
    print(f"Created {manifest['created_at_utc']}; git {manifest['git_commit']}")
    print(f"Git dirty: {manifest['git_dirty']}; config sha256 {manifest['config_sha256']}")
    print(f"Data snapshot {evaluation['data_snapshot_sha256']}")
    print("season\tn\tlog_loss\tinfinite\trps\tbrier\taccuracy")
    for season, summary in [*evaluation["by_season"].items(), ("all", evaluation["overall"])]:
        print(
            "\t".join(
                [
                    season,
                    str(summary["n"]),
                    _number(summary["log_loss"]),
                    str(summary["n_log_loss_infinite"]),
                    _number(summary["rps"]),
                    _number(summary["brier"]),
                    _number(summary["accuracy"]),
                ]
            )
        )
    return 0


def _verify(args: argparse.Namespace) -> int:
    report = verify(Path(args.experiments_dir))
    for warning in report.warnings:
        print(f"warning: {warning}")
    for error in report.errors:
        print(f"error: {error}", file=sys.stderr)
    print("OK" if report.ok else "FAILED")
    return 0 if report.ok else 1


def _compare(args: argparse.Namespace) -> int:
    experiments_dir = Path(args.experiments_dir)
    check_run_id(args.run_a)
    check_run_id(args.run_b)
    data = load_validation_data(Path(args.processed_dir))  # burn-in and validation only (D-036)
    comparison = compare(
        load_run_result(experiments_dir, args.run_a, data),
        load_run_result(experiments_dir, args.run_b, data),
    )
    print(f"{args.run_a} - {args.run_b} (paired by match; no intervals until M2.4)")
    for m in comparison.metrics:
        if m.status == "not_comparable":
            counts = ", ".join(f"{run}: {n}" for run, n in m.infinite_counts)
            print(f"{m.metric} ({m.role}): not comparable, infinite log losses ({counts})")
            continue
        seasons = "; ".join(f"{s} {_number(d)}" for s, d in m.by_season)
        print(
            f"{m.metric} ({m.role}, {m.better_when} is better): "
            f"{_number(m.mean_difference)} [{seasons}]"
        )
    return 0


def handle(args: argparse.Namespace) -> int:
    """Run a `run` or `runs` command; errors are printed and give exit code 1."""
    try:
        if args.command == "run":
            return _run(args)
        handler = {"list": _list, "show": _show, "verify": _verify, "compare": _compare}
        return handler[args.runs_command](args)
    except _ERRORS as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
