"""`pla run` and `pla runs ...`: run walk-forward experiments and inspect stored runs (D-035).

`pla run` refuses a working tree with uncommitted source changes unless `--allow-dirty` is given
(the dirty state is then recorded), refuses run ids that already exist, and scores validation
seasons only (D-032). Both commands load data with `load_validation_data`, which opens only
burn-in and validation result files (D-036); nothing here opens selection-holdout or final-test
results. `pla runs compare --save ID` also stores the comparison with its intervals (D-043), and
`pla runs recheck ID` recalculates a stored one. `pla runs select ID RUN... --model FAMILY` records
the choice made from the 24 stored grid runs of one family, after re-scoring all of them, and
`pla run --model <family>-season-ahead --selection ID` runs its schedule (D-045, D-050, D-061).
`pla runs diagnose` replays the fit behind stored goals-model forecasts (D-063) and
`pla runs calibration` describes a run's reliability (D-065).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections.abc import Callable
from pathlib import Path

from pla import paths
from pla.evaluation import (
    Comparison,
    EvaluationInputError,
    build_scope,
    compare,
    run_walk_forward,
)
from pla.evaluation.periods import VALIDATION_SEASONS, check_scorable_seasons
from pla.evaluation.uncertainty import (
    CONDITION,
    comparison_autocorrelation,
    comparison_intervals,
)
from pla.experiments.calibration import (
    build_calibration,
    recheck_calibration,
    verify_calibrations,
    write_calibration,
)
from pla.experiments.comparisons import (
    build_comparison,
    recheck_comparison,
    verify_comparisons,
    write_comparison,
)
from pla.experiments.data_access import load_validation_data
from pla.experiments.diagnostics import (
    build_diagnostics,
    recheck_diagnostics,
    verify_diagnostics,
    write_diagnostics,
)
from pla.experiments.git_state import GitState, GitStateError, read_git_state
from pla.experiments.holdout import verify_holdout
from pla.experiments.over_under import verify_over_under
from pla.experiments.selections import (
    FAMILIES,
    SEASON_AHEAD_MODELS,
    build_selection,
    read_selection,
    recheck_selection,
    require_usable_selection,
    schedule_config,
    selection_family,
    verify_selections,
    write_selection,
)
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
from pla.models.over_under import PREFIX as OVER_UNDER_PREFIX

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
    configuration = p_run.add_mutually_exclusive_group()
    configuration.add_argument("--config", help="JSON file with the model configuration")
    configuration.add_argument(
        "--selection",
        metavar="ID",
        help="run this selection's schedule (needed for the season-ahead models)",
    )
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
    p_cmp.add_argument("--save", metavar="ID", help="also store the comparison under a new id")
    p_sel = runs.add_parser("select", help="record the selection from 24 grid runs of one model")
    p_sel.add_argument("selection_id")
    p_sel.add_argument("run_ids", nargs="+", metavar="run_id")
    p_sel.add_argument("--model", default="elo", choices=sorted(FAMILIES), help="default: elo")
    p_sel.add_argument("--experiments-dir", default=str(DEFAULT_EXPERIMENTS_DIR))
    p_sel.add_argument("--processed-dir", default=str(paths.PROCESSED))
    p_re = runs.add_parser("recheck", help="recalculate a stored comparison or selection")
    p_re.add_argument("record_id", help="a comparison id, or a selection id with --selection")
    p_re.add_argument("--selection", action="store_true", help="the id is a selection's")
    p_re.add_argument("--experiments-dir", default=str(DEFAULT_EXPERIMENTS_DIR))
    p_re.add_argument("--processed-dir", default=str(paths.PROCESSED))
    p_dia = runs.add_parser("diagnose", help="replay the fit behind one date's stored forecasts")
    p_dia.add_argument("run_id")
    p_dia.add_argument("forecast_date", type=dt.date.fromisoformat, metavar="YYYY-MM-DD")
    p_cal = runs.add_parser("calibration", help="describe a stored run's reliability")
    p_cal.add_argument("run_id")
    for p in (p_dia, p_cal):
        action = p.add_mutually_exclusive_group()
        action.add_argument("--save", action="store_true", help="also store the record")
        action.add_argument("--recheck", action="store_true", help="recalculate the stored record")
        p.add_argument("--experiments-dir", default=str(DEFAULT_EXPERIMENTS_DIR))
        p.add_argument("--processed-dir", default=str(paths.PROCESSED))


def _number(value: object) -> str:
    return f"{value:.6f}" if isinstance(value, float) else str(value)


def model_configuration(
    model_id: str, config_file: str | None, selection_id: str | None, experiments_dir: Path
) -> dict | None:
    """The configuration of a new run: from a file, or from a selection of the model's family.

    The season-ahead models accept only a selection, so a hand-written schedule is refused.
    """
    if (selection_id is not None) != (model_id in SEASON_AHEAD_MODELS):
        raise RunStoreError(
            f"{model_id if model_id in SEASON_AHEAD_MODELS else 'a season-ahead model'} "
            "needs --selection, and no other model accepts it"
        )
    if selection_id is not None:
        selection = read_selection(experiments_dir, selection_id)
        family = selection_family(selection)
        if family.adaptive.model_id != model_id:
            raise RunStoreError(
                f"selection {selection_id} belongs to {family.adaptive.model_id}, not {model_id}"
            )
        return schedule_config(selection)
    if config_file:
        return json.loads(Path(config_file).read_text(encoding="utf-8"))
    return None


def run_state(allow_dirty: bool) -> GitState | None:
    """The git state for a new run: clean, unless `--allow-dirty` was given."""
    try:
        state = read_git_state(paths.REPO_ROOT)
    except GitStateError:
        if not allow_dirty:
            raise
        return None
    if state.dirty and not allow_dirty:
        shown = ", ".join(state.changed_paths[:5])
        raise RunStoreError(
            f"uncommitted source changes ({shown}); commit them or use --allow-dirty"
        )
    return state


def _run(args: argparse.Namespace) -> int:
    experiments_dir = Path(args.experiments_dir)
    check_run_id(args.run_id)  # before any path is built from it
    if args.run_id.startswith(OVER_UNDER_PREFIX):
        raise RunStoreError(f"ids starting with {OVER_UNDER_PREFIX!r} are for over/under runs")
    if (experiments_dir / args.run_id).exists():
        raise RunStoreError(f"run {args.run_id!r} already exists; run ids are never reused")
    seasons = season_range(args.seasons)
    check_scorable_seasons(seasons)  # season roles are checked before any data is read
    config = model_configuration(args.model, args.config, args.selection, experiments_dir)
    model = create_model(args.model, config)
    state = run_state(args.allow_dirty)
    data = load_validation_data(Path(args.processed_dir))  # burn-in and validation only (D-036)
    scope = build_scope(data, seasons)
    if args.selection is not None:
        require_usable_selection(experiments_dir, args.selection, data, scope.scope_sha256)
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
    report.errors += verify_comparisons(Path(args.experiments_dir)).errors
    checks = (
        verify_selections,
        verify_diagnostics,
        verify_calibrations,
        verify_over_under,
        verify_holdout,
    )
    for check in checks:
        found = check(Path(args.experiments_dir))
        report.errors += found.errors
        report.warnings += [w for w in found.warnings if w not in report.warnings]
    for warning in report.warnings:
        print(f"warning: {warning}")
    for error in report.errors:
        print(f"error: {error}", file=sys.stderr)
    print("OK" if report.ok else "FAILED")
    return 0 if report.ok else 1


def _clean_state() -> GitState:
    """The git state, which must be clean: saved comparisons and selections have no override."""
    state = read_git_state(paths.REPO_ROOT)
    if state.dirty:
        shown = ", ".join(state.changed_paths[:5])
        raise RunStoreError(f"uncommitted source changes ({shown}); commit them before saving")
    return state


def _select(args: argparse.Namespace) -> int:
    experiments_dir = Path(args.experiments_dir)
    check_run_id(args.selection_id)
    state = _clean_state()
    record = build_selection(
        experiments_dir,
        args.selection_id,
        args.run_ids,
        load_validation_data(Path(args.processed_dir)),  # burn-in and validation only (D-036)
        model_id=args.model,
        git_commit=state.commit,
        git_dirty=state.dirty,
    )
    path = write_selection(record, experiments_dir)
    names = list(selection_family(record).grids)
    print("\t".join(["season", *names, "run", "basis"]))
    choices = list(record["season_ahead"].items())
    for season, choice in [*choices, ("frozen", record["frozen"])]:
        p = choice["parameters"]
        basis = choice.get("basis", "all ten seasons (tuning score only)")
        at_edge = choice.get("at_grid_edge")
        if at_edge is None:  # version 2
            at_edge = [f"{n} ({v})" for n, v in choice["grid_position"].items() if v != "inside"]
        edge = f"; at grid edge: {', '.join(at_edge)}"
        ties = f"; tied: {', '.join(choice['tied_run_ids'])}"
        note = (edge if at_edge else "") + (ties if choice["tied_run_ids"] else "")
        values = "\t".join(str(p[name]) for name in names)
        print(f"{season}\t{values}\t{choice['run_id']}\t{basis}{note}")
    print(f"Grid edges: {record['rule']['grid_edges']}")
    print(f"Selection: {path}")
    return 0


def _compare(args: argparse.Namespace) -> int:
    experiments_dir = Path(args.experiments_dir)
    check_run_id(args.run_a)
    check_run_id(args.run_b)
    state = None
    if args.save is not None:
        check_run_id(args.save)
        state = _clean_state()
    data = load_validation_data(Path(args.processed_dir))  # burn-in and validation only (D-036)
    comparison = compare(
        load_run_result(experiments_dir, args.run_a, data),
        load_run_result(experiments_dir, args.run_b, data),
    )
    print(f"{args.run_a} - {args.run_b} (paired by match)")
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
    _print_intervals(comparison)
    if state is not None:
        record = build_comparison(
            experiments_dir,
            args.save,
            args.run_a,
            args.run_b,
            data,
            git_commit=state.commit,
            git_dirty=state.dirty,
        )
        meaning = f" ({record['role_meaning']})" if "role_meaning" in record else ""
        print(f"Role: {record['role']}{meaning}")
        if record["conclusion"]:
            print(f"Conclusion: {record['conclusion']['statement']}")
            if record["conclusion"]["sensitivity_agrees"] is False:
                print(f"Sensitivity check disagrees: {record['conclusion']['sensitivity_result']}")
        print(f"Comparison: {write_comparison(record, experiments_dir)}")
    return 0


def _print_intervals(comparison: Comparison) -> None:
    if {season for season, _ in comparison.metric("rps").by_season} != set(VALIDATION_SEASONS):
        print("log-loss intervals: not available, they need all ten validation seasons")
        return
    intervals = comparison_intervals(comparison)
    if intervals is None:
        print("log-loss intervals: not comparable")
        return
    t, b = intervals.season_t, intervals.block_bootstrap
    print(f"log-loss 95% intervals, {CONDITION}:")
    print(f"  season t (primary): {t.lower:.6f} to {t.upper:.6f}")
    print(f"  match-week bootstrap (sensitivity, seasons fixed): {b.lower:.6f} to {b.upper:.6f}")
    lags = comparison_autocorrelation(comparison)
    shown = ", ".join("-" if v.value is None else f"{v.value:.3f}" for v in lags)
    print(f"  match-week autocorrelation, lags 1 to {len(lags)} (description only): {shown}")


def _recheck(args: argparse.Namespace) -> int:
    check_run_id(args.record_id)
    data = load_validation_data(Path(args.processed_dir))  # burn-in and validation only (D-036)
    recheck = recheck_selection if args.selection else recheck_comparison
    recheck(Path(args.experiments_dir), args.record_id, data)
    print(f"{args.record_id}: OK, every recalculated value agrees")
    return 0


def _diagnose(args: argparse.Namespace) -> int:
    experiments_dir, run_id, day = Path(args.experiments_dir), args.run_id, args.forecast_date
    check_run_id(run_id)
    state = _clean_state() if args.save else None
    data = load_validation_data(Path(args.processed_dir))  # burn-in and validation only (D-036)
    if args.recheck:
        recheck_diagnostics(experiments_dir, run_id, day, data)
        print(f"{run_id} {day}: OK, the saved diagnostics are reproduced exactly")
        return 0
    facts = {} if state is None else {"git_commit": state.commit, "git_dirty": state.dirty}
    record = build_diagnostics(experiments_dir, run_id, day, data, **facts)
    solver, history, rho = record["solver"], record["history"], record["rho"]
    print(f"{run_id} {day}: {len(record['targets'])} stored forecasts reproduced exactly")
    print(f"parameters: {record['parameters']}")
    print(f"solver: {solver['status']} in {solver['iterations']} iterations")
    print(
        f"history: {history['matches_with_result']} results, total weight "
        f"{history['total_weight']:.2f}, effective matches {history['effective_matches']:.1f}"
    )
    teams = record["teams"]
    print(
        f"teams: {teams['count']}; new: {', '.join(teams['first_appearance']) or 'none'}; "
        f"returning: {', '.join(teams['returning']) or 'none'}"
    )
    if rho is not None:
        print(f"rho: {rho['rho']:.6f} ({rho['status']}), [{rho['lower']:.4f}, {rho['upper']:.4f}]")
    if args.save:
        print(f"Diagnostics: {write_diagnostics(record, experiments_dir)}")
    return 0


def _calibration(args: argparse.Namespace) -> int:
    experiments_dir = Path(args.experiments_dir)
    check_run_id(args.run_id)
    state = _clean_state() if args.save else None
    data = load_validation_data(Path(args.processed_dir))  # burn-in and validation only (D-036)
    if args.recheck:
        recheck_calibration(experiments_dir, args.run_id, data)
        print(f"{args.run_id}: OK, every recalculated value agrees")
        return 0
    facts = {} if state is None else {"git_commit": state.commit, "git_dirty": state.dirty}
    record = build_calibration(experiments_dir, args.run_id, data, **facts)
    print("Description only. The range is the central 95% of a binomial count; not a test.")
    for name, table in record["by_outcome"].items():
        print(f"{name}\tn\tmean forecast\tobserved\tcount\trange\twithin")
        for row in table["bins"]:
            if row["count"]:
                print(
                    f"[{row['lower']:.2f}, {row['upper']:.2f})\t{row['count']}\t"
                    f"{row['mean_forecast']:.4f}\t{row['observed_frequency']:.4f}\t"
                    f"{row['observed_count']}\t{row['consistent_from']}-{row['consistent_to']}\t"
                    f"{'yes' if row['within'] else 'no'}"
                )
    if args.save:
        print(f"Calibration: {write_calibration(record, experiments_dir)}")
    return 0


def guarded(command: Callable[[argparse.Namespace], int], args: argparse.Namespace) -> int:
    """Run a command; expected errors are printed and give exit code 1."""
    try:
        return command(args)
    except _ERRORS as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def handle(args: argparse.Namespace) -> int:
    """Run a `run` or `runs` command."""
    if args.command == "run":
        return guarded(_run, args)
    handlers = {
        "list": _list,
        "show": _show,
        "verify": _verify,
        "compare": _compare,
        "recheck": _recheck,
        "select": _select,
        "diagnose": _diagnose,
        "calibration": _calibration,
    }
    return guarded(handlers[args.runs_command], args)
