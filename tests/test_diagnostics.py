"""Diagnostics replay of stored goals-model runs (D-063). Invented runs only."""

import math
import shutil
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from leakage_checks import GOALS_SCHEDULE_CONFIG
from stage_c_helpers import (
    CLEAN,
    FACTS,
    FORECASTS,
    file_hashes,
    load_json,
    run_model,
    save_json,
    write_small_processed,
)

from pla import cli
from pla.evaluation import (
    align,
    build_scope,
    development_data_from_frames,
    evaluate,
    validate_forecast_table,
)
from pla.evaluation.data import _development_results
from pla.experiments import (
    ReplayError,
    RunStoreError,
    build_diagnostics,
    load_run_result,
    load_validation_data,
    read_diagnostics,
    rebuild_index,
    recheck_diagnostics,
    verify,
    verify_diagnostics,
    write_diagnostics,
    write_run,
)
from pla.experiments import commands as commands_module
from pla.experiments import diagnostics as module
from pla.experiments.records import sha256
from pla.experiments.store import manifest_from_record
from pla.models import create_model
from pla.models.goals import PoissonForecaster
from pla.models.goals_core import ConvergenceError, ProbabilityError
from pla.models.goals_season_ahead import fit_for

SEASONS = ("2011-12", "2012-13")
RUNS = {
    "poisson-1": ("poisson", None),
    "dc-1": ("dixon-coles-2s", None),
    "poisson-ahead-1": ("poisson-season-ahead", GOALS_SCHEDULE_CONFIG),
    "dc-ahead-1": ("dixon-coles-2s-season-ahead", GOALS_SCHEDULE_CONFIG),
    "base-1": ("base-rate", None),
}
GOALS = pytest.mark.parametrize("run_id", [r for r in RUNS if r != "base-1"])


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("diagnostics")
    processed = write_small_processed(root / "processed", protected="unreadable")
    data = load_validation_data(processed)
    store = root / "experiments"
    for run_id, (model_id, config) in RUNS.items():
        write_run(run_model(data, create_model(model_id, config), run_id, seasons=SEASONS), store)
    return processed, data, store


@pytest.fixture
def store(built, tmp_path):
    return shutil.copytree(built[2], tmp_path / "experiments")


@pytest.fixture
def data(built):
    return built[1]


@pytest.fixture
def day(data):
    """The first match day of 2012-13, when a team returns after a season away."""
    matches = data.matches()
    return matches.loc[matches["season"] == "2012-13", "match_date"].min()


def all_days(data):
    matches = data.matches()
    return sorted(matches.loc[matches["season"].isin(SEASONS), "match_date"].unique())


# --- Exact reproduction ---


@GOALS
def test_every_date_of_every_goals_run_is_reproduced_exactly(store, data, run_id):
    stored = pd.read_parquet(store / run_id / FORECASTS).set_index("match_id")
    seen = []
    before = file_hashes(store)
    for as_of in all_days(data):
        record = build_diagnostics(store, run_id, as_of, data, **FACTS)
        assert record["reproduction"]["equal"] is True
        for row in record["targets"]:
            seen.append(row["match_id"])
            for column in ("p_home", "p_draw", "p_away"):
                assert row[column] == stored.loc[row["match_id"], column]
    assert sorted(seen) == sorted(stored.index)
    assert file_hashes(store) == before  # nothing written, and no stored forecast changed


@GOALS
def test_record_contents_agree_with_the_fit_and_the_run(store, data, day, run_id):
    record = build_diagnostics(store, run_id, day, data, **FACTS)
    fit, history, _, _ = module.replay_forecast(store, run_id, day, data)
    run, stored = record["run"], load_json(store / run_id / "run.json")["evaluation"]
    assert run["model_id"] == RUNS[run_id][0] and run["model_version"] == "1"
    assert run["model_config"] == stored["manifest"]["config"]["model"]
    assert run["config_sha256"] == stored["manifest"]["config_sha256"]
    assert run["scope"] == stored["scope"]
    assert run["data_snapshot_sha256"] == data.snapshot_sha256
    assert run["record_sha256"] == sha256((store / run_id / "run.json").read_bytes())
    expected = GOALS_SCHEDULE_CONFIG["schedule"]["2012-13"]
    if "ahead" in run_id:  # the parameters are those of the forecast season
        assert record["parameters"] == expected
    assert record["parameters"] == fit.parameters.to_dict()

    # History facts again, calculated here from the results before the date.
    results = history.results().merge(data.matches(), on="match_id")
    assert max(results["match_date"]) < day
    age = np.array([(day - d).days for d in results["match_date"]])
    weights = np.exp(-math.log(2) * age / fit.parameters.half_life_days)
    found = record["history"]
    assert found["matches_with_result"] == len(results) == 24
    assert found["first_date"] < found["last_date"] < day.isoformat()
    assert found["total_weight"] == pytest.approx(weights.sum(), rel=1e-12)
    assert found["largest_weight"] == pytest.approx(weights.max(), rel=1e-12)
    assert found["effective_matches"] == pytest.approx(
        weights.sum() ** 2 / (weights**2).sum(), rel=1e-12
    )
    assert sum(found["weight_by_season"].values()) == pytest.approx(weights.sum(), rel=1e-12)

    solver = record["solver"]
    assert solver["status"] == "converged" and 1 <= solver["iterations"] <= 100
    assert solver["objective"] == fit.solver.objective
    assert all(0 <= c["value"] <= c["limit"] for c in solver["checks"].values())
    strengths = record["strengths"]
    assert strengths["attack"] == dict(zip(fit.teams, fit.attack, strict=True))
    assert strengths["defence_summary"]["largest"] == max(fit.defence)
    assert strengths["home_advantage"] == fit.home_advantage
    for row in record["targets"]:
        a, d = strengths["attack"], strengths["defence"]
        rate = math.exp(
            strengths["intercept"]
            + strengths["home_advantage"]
            + a[row["home_team_id"]]
            - d[row["away_team_id"]]
        )
        assert row["home_rate"] == pytest.approx(rate, rel=1e-12)
        assert 0 < row["omitted_probability_bound"] <= 1e-15
    if run_id.startswith("dc"):
        rho = record["rho"]
        assert rho["lower"] <= rho["rho"] <= rho["upper"]
        assert rho["status"] in ("flat", "interior", "lower bound", "upper bound")
        assert rho["rho"] == fit.rho.rho
    else:
        assert record["rho"] is None


def test_new_and_returning_teams_are_told_apart(store, data):
    """t5 appears for the first time in 2011-12, t4 returns in 2012-13."""
    found = {}
    for season in SEASONS:
        matches = data.matches()
        first = matches.loc[matches["season"] == season, "match_date"].min()
        found[season] = build_diagnostics(store, "poisson-1", first, data)["teams"]
    assert found["2011-12"]["first_appearance"] and not found["2011-12"]["returning"]
    assert found["2012-13"]["returning"] and not found["2012-13"]["first_appearance"]
    assert found["2012-13"]["prior_mean_of_new_teams"] == -0.1


# --- What is refused ---


def nudged(run_id, data, store):
    """A run that says it is `poisson` but whose stored forecasts differ in the last digit."""

    class Nudged(PoissonForecaster):
        def predict(self, history, targets):
            p = super().predict(history, targets)
            p[0, 0] = np.nextafter(p[0, 0], 1)
            return p

    write_run(run_model(data, Nudged(), run_id, seasons=SEASONS), store)


def test_a_difference_in_the_last_digit_is_a_failure_not_a_match(store, data, day):
    nudged("nudged-1", data, store)
    assert verify(store).ok  # nothing in the run itself shows it
    before = file_hashes(store)
    with pytest.raises(ReplayError, match="only exact equality is accepted") as caught:
        build_diagnostics(store, "nudged-1", day, data)
    failure = caught.value.failure
    assert failure["stage"] == "reproduction" and failure["error"] == "NotReproduced"
    assert failure["run_id"] == "nudged-1" and failure["forecast_date"] == day.isoformat()
    assert "1 of 2 forecasts differ, by up to" in failure["reason"]
    assert file_hashes(store) == before


@pytest.mark.parametrize(
    ("name", "error", "stage"),
    [
        ("fit_for", ConvergenceError("no convergence in 100 iterations"), "fit"),
        ("forecast_probabilities", ProbabilityError("sum too far from 1"), "probabilities"),
    ],
)
def test_numerical_failures_are_explicit(store, data, day, monkeypatch, name, error, stage):
    def fail(*args):
        raise error

    monkeypatch.setattr(module, name, fail)
    with pytest.raises(ReplayError) as caught:
        build_diagnostics(store, "poisson-1", day, data)
    assert caught.value.failure["stage"] == stage
    assert caught.value.failure["error"] == type(error).__name__
    assert caught.value.failure["reason"] == str(error)
    assert not (store / "diagnostics").exists()


def test_the_replay_uses_the_accepted_fitting_function():
    assert module.fit_for is fit_for
    assert fit_for.__module__ == "pla.models.goals_season_ahead"


def test_a_replay_that_changes_stored_forecasts_is_detected(store, data, day, monkeypatch):
    """Negative control: a replay that writes to the stored forecasts is found by the hashes."""
    before = file_hashes(store)
    original = module.fit_for

    def writing(*args):
        path = store / "poisson-1" / FORECASTS
        frame = pd.read_parquet(path)
        frame.loc[0, "p_home"], frame.loc[0, "p_away"] = 0.2, 0.8 - frame.loc[0, "p_draw"]
        frame.to_parquet(path, index=False)
        return original(*args)

    monkeypatch.setattr(module, "fit_for", writing)
    try:
        write_diagnostics(build_diagnostics(store, "poisson-1", day, data), store)
    except RunStoreError:
        pass
    assert file_hashes(store) != before
    assert not verify(store).ok


def test_only_goals_models_known_dates_and_matching_data(store, data, day):
    with pytest.raises(RunStoreError, match="goals models only"):
        build_diagnostics(store, "base-1", day, data)
    with pytest.raises(RunStoreError, match="no forecasts for"):
        build_diagnostics(store, "poisson-1", day + timedelta(days=1), data)
    first_season = data.matches()["match_date"].min()  # in the data, not in the run's scope
    with pytest.raises(RunStoreError, match="no forecasts for"):
        build_diagnostics(store, "poisson-1", first_season, data)
    matches, results = data.matches(), []
    for m in matches["match_id"]:
        results.append((m, 1, 0))
    other = development_data_from_frames(
        matches, pd.DataFrame(results, columns=["match_id", "home_goals", "away_goals"])
    )
    with pytest.raises(RunStoreError, match="data"):
        build_diagnostics(store, "poisson-1", day, other)


def mean_log_loss(frame, data, season):
    """One season's mean log loss, worked out here without the project's scoring code."""
    goals = _development_results(data).set_index("match_id")
    seasons = data.matches().set_index("match_id")["season"]
    losses = []
    for row in frame.itertuples():
        if seasons[row.match_id] == season:
            home, away = goals.loc[row.match_id, ["home_goals", "away_goals"]]
            p = row.p_home if home > away else row.p_away if home < away else row.p_draw
            losses.append(-math.log(p))
    return math.fsum(losses) / len(losses)


def swap_home_and_away(store, data, *, drawn):
    """Exchange P(home) and P(away) of one stored `poisson-1` forecast: the most lopsided one
    among the drawn matches, or among the others. Returns its row, and the table before and
    after. On a draw the exchange keeps every metric; otherwise the probability of the actual
    outcome changes."""
    path = store / "poisson-1" / FORECASTS
    before = pd.read_parquet(path)
    goals = _development_results(data).set_index("match_id").loc[before["match_id"]]
    is_draw = (goals["home_goals"] == goals["away_goals"]).to_numpy()
    gap = (before["p_home"] - before["p_away"]).abs()
    row = gap[is_draw == drawn].idxmax()
    after = before.copy()
    after.loc[row, ["p_home", "p_away"]] = before.loc[row, ["p_away", "p_home"]].tolist()
    assert gap[row] > 0.1
    after.to_parquet(path, index=False)
    return row, before, after


def test_altered_forecasts_are_refused_before_any_fit(store, data, day, monkeypatch):
    fits = []
    monkeypatch.setattr(module, "fit_for", lambda *args: fits.append(args))
    row, before, after = swap_home_and_away(store, data, drawn=False)
    path = store / "poisson-1" / FORECASTS
    with pytest.raises(RunStoreError, match="does not match"):
        build_diagnostics(store, "poisson-1", day, data)
    stored = load_json(store / "poisson-1" / "run.json")
    stored["artifacts"]["forecasts"]["sha256"] = sha256(path.read_bytes())
    save_json(store / "poisson-1" / "run.json", stored)
    # The swap changes a season's mean log loss by far more than rounding. Re-scoring compares
    # exactly; 1e-12 is the tolerance used elsewhere for records.
    season = data.matches().set_index("match_id").loc[before.loc[row, "match_id"], "season"]
    recorded = stored["evaluation"]["by_season"][season]["log_loss"]
    assert recorded == pytest.approx(mean_log_loss(before, data, season), abs=1e-12)
    assert abs(mean_log_loss(after, data, season) - recorded) > 1e-3
    with pytest.raises(RunStoreError, match="re-scored evaluation differs"):
        build_diagnostics(store, "poisson-1", day, data)
    assert fits == []


def test_a_swap_on_a_drawn_match_keeps_the_scores_but_not_the_replay(store, data):
    """Stated limit: re-scoring compares summaries, so it cannot be relied on to find every
    altered forecast. Exact replay finds this one, on the altered date only."""
    file = store / "poisson-1" / "run.json"
    stored = load_json(file)
    row, _, after = swap_home_and_away(store, data, drawn=True)

    # Every metric, overall and by season, is the same up to rounding.
    evaluation = stored["evaluation"]
    scope = build_scope(data, evaluation["scope"]["seasons"])
    manifest = manifest_from_record(evaluation["manifest"])
    altered = evaluate(
        align(validate_forecast_table(after), scope, data), data, manifest=manifest
    ).to_record()
    summaries = [(altered["overall"], evaluation["overall"])]
    summaries += [(altered["by_season"][s], evaluation["by_season"][s]) for s in SEASONS]
    for new, old in summaries:
        for metric in ("log_loss", "rps", "brier", "accuracy"):
            assert new[metric] == pytest.approx(old[metric], abs=1e-12)

    # Someone who also recalculates the record leaves nothing for hashes or re-scoring to find.
    # Storing the recalculated summaries keeps last-digit rounding out of this test.
    stored["evaluation"] = altered
    stored["artifacts"]["forecasts"]["sha256"] = sha256(
        (store / "poisson-1" / FORECASTS).read_bytes()
    )
    save_json(file, stored)
    rebuild_index(store)
    assert verify(store).ok
    load_run_result(store, "poisson-1", data)

    match = after.loc[row, "match_id"]
    altered_day = data.matches().set_index("match_id").loc[match, "match_date"]
    with pytest.raises(ReplayError) as caught:
        build_diagnostics(store, "poisson-1", altered_day, data)
    assert caught.value.failure["stage"] == "reproduction"
    assert "1 of 2 forecasts differ" in caught.value.failure["reason"]
    # Another date of the same altered run is still reproduced: a replay checks one date.
    other_day = next(d for d in all_days(data) if d != altered_day)
    build_diagnostics(store, "poisson-1", other_day, data)


# --- Records ---


def saved(store, data, day, run_id="dc-1"):
    record = build_diagnostics(store, run_id, day, data, **FACTS)
    return record, write_diagnostics(record, store)


def test_records_are_immutable_and_apart_from_the_run(store, data, day):
    runs_before = {k: v for k, v in file_hashes(store).items()}
    record, path = saved(store, data, day)
    assert path == store / "diagnostics" / "dc-1" / "artifacts" / f"{day}.json"
    assert read_diagnostics(store, "dc-1", day) == record
    assert recheck_diagnostics(store, "dc-1", day, data) == record
    report = verify_diagnostics(store)
    assert report.ok and report.warnings == []
    with pytest.raises(RunStoreError, match="already exists"):
        write_diagnostics(record, store)
    after = file_hashes(store)
    assert {k: after[k] for k in runs_before} == runs_before and len(after) == len(runs_before) + 1
    assert verify(store).ok  # the folder is not mistaken for a run


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("record_format",), "pla.goals.diagnostics/2", "unknown record_format"),
        (("reproduction", "equal"), False, "exact reproduction"),
        (("targets", 0, "p_home"), 0.5, "probabilities differ from the stored"),
        (("run", "config_sha256"), "0" * 64, "config_sha256 differs from the run"),
        (("run", "record_sha256"), "0" * 64, "record_sha256 differs from the run"),
        (("run", "forecast_content_sha256"), "0" * 64, "forecast_content_sha256"),
        (("run", "data_snapshot_sha256"), "0" * 64, "data_snapshot_sha256 differs"),
        (("run", "run_id"), "poisson-1", "run_id does not match"),
        (("run", "model_id"), "base-rate", "not a goals model"),
        (("solver", "status"), "failed", "only a converged fit"),
        (("solver", "checks", "last_step", "value"), 1.0, "acceptance rule"),
        (("rho",), None, "Dixon-Coles models only"),
        (("rho", "rho"), 9.0, "not admissible"),
        (("targets", 0, "home_rate"), 0.0, "invalid number"),
        (("targets", 0, "home_team_id"), "t9", "not in the fit"),
        (("targets", 0, "omitted_probability_bound"), 1e-3, "too much probability"),
    ],
)
def test_altered_records_are_found_even_with_a_new_hash(store, data, day, path, value, message):
    record, file = saved(store, data, day)
    part = record
    for key in path[:-1]:
        part = part[key]
    part[path[-1]] = value
    save_json(file, record)
    (error,) = verify_diagnostics(store).errors
    assert message in error


@pytest.mark.parametrize(
    "path",
    [
        ("strengths", "home_advantage"),
        ("history", "total_weight"),
        ("solver", "objective"),
        ("rho", "slope"),
    ],
)
def test_values_only_a_replay_can_check_are_found_by_recheck(store, data, day, path):
    record, file = saved(store, data, day)
    record[path[0]][path[1]] = 0.123
    save_json(file, record)
    assert verify_diagnostics(store).ok  # stated limit: `verify` has no data and does not refit
    with pytest.raises(RunStoreError, match=f"replayed values differ in \\['{path[0]}'\\]"):
        recheck_diagnostics(store, "dc-1", day, data)


def test_missing_runs_forecasts_and_strange_files_are_reported(store, data, day):
    _, file = saved(store, data, day)
    (file.parent / "notes.txt").write_bytes(b"x")
    shutil.rmtree(store / "dc-1" / "artifacts")
    report = verify_diagnostics(store)
    assert "notes.txt: unexpected entry" in report.errors[0] and len(report.errors) == 1
    assert report.warnings == ["dc-1: forecast file not available locally"]
    shutil.rmtree(store / "dc-1")
    assert len(verify_diagnostics(store).errors) == 2


# --- Command line ---


def test_diagnose_command(built, store, data, day, monkeypatch, capsys):
    monkeypatch.setattr(commands_module, "read_git_state", lambda root: CLEAN)
    for unbound in ("poisson-ahead-1", "dc-ahead-1"):  # `runs verify` refuses these
        shutil.rmtree(store / unbound)
    rebuild_index(store)
    common = ["--experiments-dir", str(store), "--processed-dir", str(built[0])]

    def run(*args):
        code = cli.main(["runs", "diagnose", *args, *common])
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    code, out, _ = run("dc-1", str(day))
    assert code == 0 and "2 stored forecasts reproduced exactly" in out and "rho:" in out
    assert not (store / "diagnostics").exists()
    assert run("dc-1", str(day), "--save")[0] == 0
    code, out, _ = run("dc-1", str(day), "--recheck")
    assert code == 0 and "reproduced exactly" in out
    assert cli.main(["runs", "verify", "--experiments-dir", str(store)]) == 0
    capsys.readouterr()
    nudged("nudged-1", data, store)
    code, out, err = run("nudged-1", str(day), "--save")
    assert code == 1 and "replay failed at stage 'reproduction'" in err and "exactly" not in out
    code, _, err = run("../x", str(day))
    assert code == 1 and "invalid run id" in err
