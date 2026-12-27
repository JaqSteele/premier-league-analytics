"""Over/under 2.5 goals: forecasts, scores, driver, records and separation from 1X2 (D-064).

Invented data only.
"""

import itertools
import math
import shutil
from fractions import Fraction

import leakage_checks
import numpy as np
import pandas as pd
import pytest
from league_helpers import changing_league
from leakage_checks import ALL_CHECKS, GOALS_SCHEDULE_CONFIG
from stage_c_helpers import (
    CLEAN,
    COMMIT,
    CREATED,
    FACTS,
    file_hashes,
    load_json,
    protected_files,
    run_model,
    save_json,
    write_small_processed,
)

from pla import cli
from pla.evaluation import (
    AlignmentError,
    EvaluationInputError,
    ForecastSchemaError,
    ScopeError,
    TemporalIntegrityError,
    WalkForwardError,
    build_scope,
    history_before,
    make_targets,
    validate_forecast_table,
)
from pla.evaluation.over_under import (
    PRODUCT,
    evaluate_over_under,
    over_index,
    over_under_content_sha256,
    over_under_scores,
    paired_differences,
    run_over_under,
    validate_over_under,
    validate_over_under_table,
)
from pla.experiments import (
    GitState,
    RunStoreError,
    build_selection,
    load_over_under_result,
    load_validation_data,
    over_under_run_ids,
    read_over_under_record,
    verify,
    verify_over_under,
    write_over_under_run,
    write_run,
)
from pla.experiments import commands as commands_module
from pla.experiments.records import sha256
from pla.models import ModelConfigError, create_model
from pla.models.goals import approved_grid
from pla.models.goals_core import under_over_25
from pla.models.over_under import (
    OVER_UNDER_MODELS,
    SOURCES,
    OverUnderBaseRate,
    create_over_under_model,
)

SEASONS = ("2011-12", "2012-13")
CONFIGS = {
    f"ou25-{s}": GOALS_SCHEDULE_CONFIG if s.endswith("season-ahead") else None for s in SOURCES
}


def make(model_id):
    return create_over_under_model(model_id, CONFIGS.get(model_id))


def run(data, model_id, run_id, *, seasons=SEASONS, **facts):
    scope = build_scope(data, list(seasons))
    return run_over_under(make(model_id), data, scope, run_id=run_id, **(FACTS | facts))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("over-under")
    processed = write_small_processed(root / "processed", protected="unreadable")
    data = load_validation_data(processed)
    store = root / "experiments"
    for name in ("base-rate", "poisson", "dixon-coles-2s"):
        write_over_under_run(run(data, f"ou25-{name}", f"ou25-{name}-1"), store)
    write_run(run_model(data, create_model("poisson"), "poisson-1", seasons=SEASONS), store)
    return processed, data, store


@pytest.fixture
def store(built, tmp_path):
    return shutil.copytree(built[2], tmp_path / "experiments")


@pytest.fixture
def data(built):
    return built[1]


# --- Outcomes, probabilities, scores ---


def test_outcome_boundary():
    assert over_index([0, 1, 2, 0, 3, 2, 1], [0, 1, 0, 3, 0, 1, 2]).tolist() == [
        0,
        0,
        0,
        1,
        1,
        1,
        1,
    ]
    with pytest.raises(EvaluationInputError):
        over_index([1], [-1])


@pytest.mark.parametrize(
    "row",
    [
        (0.0, 1.0),
        (1.0, 0.0),
        (math.nextafter(1, 2), 1e-13),
        (float("nan"), 0.5),
        (0.5, float("inf")),
        (0.5, 0.5 + 3e-12),
        (-0.1, 1.1),
    ],
)
def test_invalid_probabilities_are_refused(row):
    with pytest.raises(EvaluationInputError):
        validate_over_under([row])


def test_valid_probabilities_are_kept_exactly():
    rows = [(0.5, 0.5), (1.0, 1e-13), (0.3, 0.7 + 5e-13)]
    assert validate_over_under(rows).tolist() == [list(r) for r in rows]


def test_scores_by_hand():
    s = over_under_scores([(0.25, 0.75), (0.25, 0.75), (0.5, 0.5)], np.array([1, 0, 1]))
    assert s["log_loss"].tolist() == [-math.log(0.75), -math.log(0.25), -math.log(0.5)]
    assert s["brier"].tolist() == [0.0625, 0.5625, 0.25]
    assert s["accuracy"].tolist() == [1.0, 0.0, 0.5]
    with pytest.raises(EvaluationInputError):
        over_under_scores([(0.5, 0.5)], np.array([2]))


# --- Models ---


def date_inputs(data, n=3):
    matches = data.matches()
    day = sorted(matches.loc[matches["season"] == "2012-13", "match_date"].unique())[n]
    ids = list(matches.loc[matches["match_date"] == day, "match_id"])
    return history_before(data, day), make_targets(data, ids, day)


def test_baseline_formula(data):
    history, targets = date_inputs(data)
    results = history.results()
    over = int((results["home_goals"] + results["away_goals"] >= 3).sum())
    n = len(results)
    p = OverUnderBaseRate().predict(history, targets)
    assert (
        p.tolist() == [[float(Fraction(n - over + 1, n + 2)), float(Fraction(over + 1, n + 2))]] * 2
    )
    first = data.matches()["match_date"].min()
    ids = list(data.matches().query("match_date == @first")["match_id"])
    empty = OverUnderBaseRate().predict(history_before(data, first), make_targets(data, ids, first))
    assert empty.tolist() == [[0.5, 0.5]] * len(ids)


@pytest.mark.parametrize("source", SOURCES)
def test_goals_versions_use_the_fitted_rates(data, source):
    from pla.models.goals_season_ahead import fit_for

    history, targets = date_inputs(data)
    model = make(f"ou25-{source}")
    fit = fit_for(create_model(source, CONFIGS[f"ou25-{source}"]), history, targets)
    expected = [under_over_25(a, b) for a, b in zip(fit.home_rates, fit.away_rates, strict=True)]
    assert model.predict(history, targets).tolist() == [list(e) for e in expected]


def test_rho_does_not_matter(built):
    a, b = (
        load_over_under_result(built[2], f"ou25-{n}-1", built[1]).table
        for n in ("poisson", "dixon-coles-2s")
    )
    assert over_under_content_sha256(a) == over_under_content_sha256(b)


def test_model_configurations():
    assert OVER_UNDER_MODELS == ("ou25-base-rate", *(f"ou25-{s}" for s in SOURCES))
    config = make("ou25-poisson").config()
    assert config["source"]["model_id"] == "poisson"
    assert config["source"]["config"] == create_model("poisson").config()
    with pytest.raises(ModelConfigError):
        create_over_under_model("poisson")
    with pytest.raises(ModelConfigError):
        create_over_under_model("ou25-base-rate", {"pseudo_count_per_outcome": 2})
    with pytest.raises(ModelConfigError):  # the 1X2 grid also applies here
        create_over_under_model("ou25-poisson", {"half_life_days": 90, "sigma": 0.1, "delta": 0.0})


@pytest.fixture
def flip_totals(monkeypatch):
    """The shared checks change results by swapping scores and adding three home goals, which
    makes every changed match an over. If those matches were overs already, a leaking over/under
    model would not notice. Here every changed match moves to the other side of 2.5."""

    def flip(results, mask, extra_home=3):
        changed = results.copy()
        goals = changed.loc[mask, ["home_goals", "away_goals"]].to_numpy()
        over = goals.sum(axis=1) >= 3
        changed.loc[mask, ["home_goals", "away_goals"]] = np.where(over[:, None], 0, goals + [3, 0])
        return changed

    monkeypatch.setattr(leakage_checks, "_swap_scores", flip)


class ThreeColumns:
    """Lets an over/under model run in the shared 1X2 leakage suite: any change in P(under) or
    P(over) changes a column."""

    def __init__(self, model):
        self._model = model
        self.model_id, self.model_version = model.model_id, model.model_version

    def config(self):
        return self._model.config()

    def predict(self, history, targets):
        p = self._model.predict(history, targets)
        return np.column_stack([p[:, 0], p[:, 1] / 2, p[:, 1] / 2])


@pytest.mark.parametrize(
    ("model_id", "check"),
    list(itertools.product(OVER_UNDER_MODELS, ALL_CHECKS)),
    ids=lambda value: value if isinstance(value, str) else value.__name__,
)
@pytest.mark.parametrize("teams", ["fixed", "changing"])
def test_over_under_models_pass_every_leakage_check(
    model_id, check, teams, monkeypatch, flip_totals
):
    if teams == "changing":
        monkeypatch.setattr(leakage_checks, "league", changing_league)
    check(lambda: ThreeColumns(make(model_id)))


class LeakyOverUnder:  # negative control
    """Counts overs among results from the forecast date on, from outside its inputs."""

    model_id, model_version = "ou25-leaky", "1"

    def __init__(self, same_day):
        self.same_day = same_day

    def config(self):
        return {}

    def predict(self, history, targets):
        dates = leakage_checks.WORLD["matches"].set_index("match_id")["match_date"]
        results = leakage_checks.WORLD["results"]
        when = results["match_id"].map(dates)
        chosen = results[when == targets.as_of if self.same_day else when > targets.as_of]
        over = int((chosen["home_goals"] + chosen["away_goals"] >= 3).sum())
        n = len(chosen)
        return np.tile([(n - over + 1) / (n + 2), (over + 1) / (n + 2)], (len(targets), 1))


@pytest.mark.parametrize("same_day", [True, False], ids=["same-day", "future"])
def test_a_leaky_over_under_model_is_detected(same_day, flip_totals):
    def leaky():
        return ThreeColumns(LeakyOverUnder(same_day))

    check, other = leakage_checks.check_no_same_day_results, leakage_checks.check_no_future_results
    with pytest.raises(AssertionError):
        (check if same_day else other)(leaky)


# --- Driver ---


class Probe:
    """Records what the driver hands to a model."""

    product, model_id, model_version = PRODUCT, "ou25-probe", "1"

    def __init__(self):
        self.seen = []

    def config(self):
        return {}

    def predict(self, history, targets):
        dates = history.matches()["match_date"]
        self.seen.append((targets.as_of, max(dates), list(targets.frame().columns)))
        return np.tile([0.5, 0.5], (len(targets), 1))


def test_the_driver_is_chronological_and_shows_no_outcomes(data):
    probe = Probe()
    result = run_over_under(probe, data, build_scope(data, list(SEASONS)), run_id="ou25-probe")
    days = [day for day, _, _ in probe.seen]
    assert days == sorted(set(days)) == list(result.dates)
    assert all(latest < day for day, latest, _ in probe.seen)
    fields = ["match_id", "season", "match_date", "home_team_id", "away_team_id"]
    assert all(sorted(c) == sorted(fields) for _, _, c in probe.seen)
    assert not {"home_goals", "away_goals", "over"} & set(result.table.frame().columns)


@pytest.mark.parametrize(
    "output",
    [[[0.5, 0.5]], [[0.5, 0.25, 0.25]] * 2, [[0.5, 0.6]] * 2, [[1.0, 0.0]] * 2],
    ids=["rows", "three-columns", "sum", "zero"],
)
def test_bad_model_output_stops_the_run(data, output):
    class Bad(Probe):
        def predict(self, history, targets):
            return np.array(output)

    with pytest.raises(WalkForwardError, match="ou25-probe"):
        run_over_under(Bad(), data, build_scope(data, list(SEASONS)), run_id="ou25-bad")


def test_evaluation_checks_coverage_cutoffs_and_scope(data):
    result = run(data, "ou25-base-rate", "ou25-x")
    frame = result.table.frame()
    args = (result.scope, data, result.manifest)
    with pytest.raises(AlignmentError):
        evaluate_over_under(validate_over_under_table(frame.iloc[1:]), *args)
    late = frame.copy()
    late.loc[0, "information_cutoff_date"] = (
        data.matches().set_index("match_id").loc[late.loc[0, "match_id"], "match_date"]
    )
    with pytest.raises(TemporalIntegrityError, match="day before"):
        evaluate_over_under(validate_over_under_table(late), *args)
    other = build_scope(data, ["2010-11"])  # burn-in cannot be scored
    with pytest.raises(ScopeError):
        run_over_under(make("ou25-base-rate"), data, other, run_id="ou25-y")


def test_summary_values(data):
    result = run(data, "ou25-poisson", "ou25-x")
    rows, p = result.per_match(), result.table.frame().set_index("match_id")
    over = rows["over"].to_numpy()
    p_over = p.loc[rows["match_id"], "p_over_2_5"].to_numpy()
    p_under = p.loc[rows["match_id"], "p_under_2_5"].to_numpy()
    overall = result.overall
    assert overall["n"] == 24 and overall["n_over"] == int(over.sum())
    assert overall["log_loss"] == pytest.approx(
        -np.log(np.where(over == 1, p_over, p_under)).mean(), abs=1e-15
    )
    assert overall["brier"] == pytest.approx(((p_over - over) ** 2).mean(), abs=1e-15)
    assert overall["mean_p_over"] == pytest.approx(p_over.mean(), abs=1e-15)
    assert overall["observed_over_frequency"] == over.mean()


def test_paired_differences_are_description_only(data):
    a, b = run(data, "ou25-poisson", "ou25-a"), run(data, "ou25-base-rate", "ou25-b")
    found = paired_differences(a, b)
    assert set(found) == {"log_loss", "brier"} and set(found["brier"]) == {"overall", "by_season"}
    assert found["brier"]["overall"] == pytest.approx(
        a.overall["brier"] - b.overall["brier"], abs=1e-14
    )
    with pytest.raises(AlignmentError):
        paired_differences(a, run(data, "ou25-poisson", "ou25-c", seasons=SEASONS[:1]))


# --- Records ---


def test_records_round_trip(store, data):
    record = read_over_under_record(store, "ou25-poisson-1")
    assert record["record_format"] == "pla.over_under_2_5.run/1" and record["product"] == PRODUCT
    manifest = record["manifest"]
    assert manifest["git_commit"] == COMMIT and manifest["created_at_utc"] == CREATED
    assert manifest["metrics_version"] == record["metrics_version"] == "ou25-1"
    assert manifest["config"]["data"]["result_access"] == "burn_in_and_validation_only"
    assert manifest["data_snapshot_sha256"] == data.snapshot_sha256
    assert load_over_under_result(store, "ou25-poisson-1", data).overall == record["overall"]
    assert verify_over_under(store).ok and verify(store).ok
    assert over_under_run_ids(store) == [
        "ou25-base-rate-1",
        "ou25-dixon-coles-2s-1",
        "ou25-poisson-1",
    ]
    with pytest.raises(RunStoreError, match="already exists"):
        write_over_under_run(run(data, "ou25-poisson", "ou25-poisson-1"), store)
    assert not list(store.glob(".tmp-*"))


def test_both_probabilities_are_stored(store):
    path = store / "over_under_2_5" / "ou25-poisson-1" / "artifacts" / "forecasts.parquet"
    frame = pd.read_parquet(path)
    assert list(frame.columns) == [
        "run_id", "match_id", "p_under_2_5", "p_over_2_5", "information_cutoff_date",
    ]  # fmt: skip
    p = frame[["p_under_2_5", "p_over_2_5"]].to_numpy()
    assert (np.abs(p.sum(axis=1) - 1) <= 1e-12).all()


RECORD = ("over_under_2_5", "ou25-poisson-1", "run.json")


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("record_format",), "pla.experiment.run/1"),
        (("product",), "1x2"),
        (("metrics_version",), "m2-1"),
        (("overall", "log_loss"), 0.1),
        (("overall", "n_over"), 3),
        (("by_season", "2011-12", "brier"), 0.01),
        (("scope", "seasons"), ["2011-12", "2021-22"]),
        (("walk_forward", "cutoff_rule"), "match_date"),
        (("artifacts", "forecasts", "content_sha256"), "0" * 64),
        (("artifacts", "forecasts", "rows"), 23),
        (("manifest", "config", "product"), "1x2"),
        (("manifest", "config", "model", "source", "config", "sigma"), 0.2),
    ],
)
def test_altered_records_are_found_even_with_a_new_hash(store, path, value):
    file = store.joinpath(*RECORD)
    record = load_json(file)
    part = record
    for key in path[:-1]:
        part = part[key]
    assert part[path[-1]] != value
    part[path[-1]] = value
    save_json(file, record)
    (error,) = verify_over_under(store).errors
    assert error.startswith("over/under ou25-poisson-1")


def test_consistent_but_wrong_scores_are_found_by_recheck(store, data):
    file = store.joinpath(*RECORD)
    record = load_json(file)
    for summary in (record["overall"], *record["by_season"].values()):
        summary["log_loss"] *= 0.9
    save_json(file, record)
    assert verify_over_under(store).ok  # stated limit: consistent in itself
    with pytest.raises(
        RunStoreError, match="re-scored values differ in \\['by_season', 'overall'\\]"
    ):
        load_over_under_result(store, "ou25-poisson-1", data)


def test_altered_forecasts_are_found(store, data):
    path = store / "over_under_2_5" / "ou25-poisson-1" / "artifacts" / "forecasts.parquet"
    frame = pd.read_parquet(path)
    row = ["p_under_2_5", "p_over_2_5"]
    frame.loc[0, row] = frame.loc[0, row[::-1]].tolist()
    frame.to_parquet(path, index=False)
    assert "forecast file does not match" in verify_over_under(store).errors[0]
    record = load_json(store.joinpath(*RECORD))
    record["artifacts"]["forecasts"]["sha256"] = sha256(path.read_bytes())
    save_json(store.joinpath(*RECORD), record)
    assert "content_sha256 does not match" in verify_over_under(store).errors[0]


# --- Separation from 1X2 ---


def test_the_two_products_reject_each_other(store, data):
    binary = run(data, "ou25-poisson", "ou25-x")
    one_x_two = run_model(data, create_model("poisson"), "poisson-x", seasons=SEASONS)
    with pytest.raises(ForecastSchemaError):
        validate_forecast_table(binary.table.frame())
    with pytest.raises(ForecastSchemaError):
        validate_over_under_table(one_x_two.forecasts.frame())
    with pytest.raises(AlignmentError, match="another run|over/under manifest"):
        evaluate_over_under(binary.table, binary.scope, data, one_x_two.manifest)
    with pytest.raises((TypeError, AttributeError)):
        write_run(binary, store)
    with pytest.raises(TypeError):
        write_over_under_run(one_x_two, store)
    with pytest.raises(TypeError, match="over/under model"):
        run_over_under(create_model("poisson"), data, binary.scope, run_id="ou25-y")
    with pytest.raises(WalkForwardError):  # two columns are not a 1X2 forecast
        run_model(data, make("ou25-poisson"), "x-1", seasons=SEASONS)
    with pytest.raises(RunStoreError, match="must start with 'ou25-'"):
        write_over_under_run(run(data, "ou25-poisson", "poisson-1"), store)


def test_moved_records_are_found(store):
    """Negative control: a record of one product placed in the other's folder."""
    shutil.copytree(store / "over_under_2_5" / "ou25-poisson-1", store / "ou25-poisson-1")
    assert any(e.startswith("ou25-poisson-1") for e in verify(store).errors)
    shutil.copytree(store / "poisson-1", store / "over_under_2_5" / "ou25-moved")
    assert verify_over_under(store).errors[0].startswith("over/under ou25-moved")


def test_a_selection_cannot_use_over_under_runs(store, data):
    ids = [f"ou25-{i:02d}" for i in range(24)]
    with pytest.raises(RunStoreError, match="run.json is missing"):
        build_selection(store, "s-1", ids, data, model_id="poisson")
    for run_id in ids:
        shutil.copytree(store / "over_under_2_5" / "ou25-poisson-1", store / run_id)
    with pytest.raises(RunStoreError):
        build_selection(store, "s-1", ids, data, model_id="poisson")
    assert len(approved_grid()) == 24


def test_season_ahead_sources_must_name_a_selection(store, data):
    with pytest.raises(RunStoreError, match="names no selection record"):
        write_over_under_run(run(data, "ou25-poisson-season-ahead", "ou25-ahead"), store)
    assert not (store / "over_under_2_5" / "ou25-ahead").exists()
    assert not list(store.glob(".tmp-*"))


# --- Command line and file access ---


@pytest.fixture
def command(built, store, monkeypatch, capsys):
    monkeypatch.setattr(commands_module, "read_git_state", lambda root: CLEAN)

    def call(*args, processed=True):
        extra = ["--processed-dir", str(built[0])] if processed else []
        code = cli.main([*args, "--experiments-dir", str(store), *extra])
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    return call


def test_commands(command, store):
    seasons = ("--seasons", "2011-12:2012-13")
    new = ("over-under", "run", "--model", "ou25-poisson", "--run-id", "ou25-cli", *seasons)
    code, out, _ = command(*new)
    assert code == 0 and "Over/under 2.5 run ou25-cli" in out
    assert command(*new)[2].strip().endswith("ids are never reused")
    assert "ou25-cli" in command("over-under", "show")[1]
    assert '"model_id": "poisson"' in command("over-under", "show", "ou25-cli")[1]
    assert command("over-under", "recheck", "ou25-cli")[0] == 0
    code, out, _ = command("over-under", "compare", "ou25-cli", "ou25-base-rate-1")
    assert code == 0 and "description only" in out and "interval" not in out
    assert "ou25" not in command("runs", "list", processed=False)[1]  # not a 1X2 run
    assert command("runs", "verify", processed=False)[1].strip() == "OK"
    file = store / "over_under_2_5" / "ou25-cli" / "run.json"
    record = load_json(file)
    record["overall"]["n"] = 1
    save_json(file, record)
    code, _, err = command("runs", "verify", processed=False)
    assert code == 1 and "over/under ou25-cli" in err


def test_command_refusals(command, store, monkeypatch):
    run_ou = ("over-under", "run", "--run-id")
    assert "must start with" in command(*run_ou, "x-1", "--model", "ou25-poisson")[2]
    assert "invalid run id" in command(*run_ou, "../ou25-x", "--model", "ou25-poisson")[2]
    ahead = command(*run_ou, "ou25-x", "--model", "ou25-poisson-season-ahead")
    assert ahead[0] == 1 and "needs --selection" in ahead[2]
    fixed = command(*run_ou, "ou25-x", "--model", "ou25-poisson", "--selection", "s")
    assert fixed[0] == 1 and "no other model accepts it" in fixed[2]
    for season in ("2021-22", "2023-24"):
        code, _, _ = command(*run_ou, "ou25-x", "--model", "ou25-base-rate", "--seasons", season)
        assert code == 1
    dirty = GitState(commit=COMMIT, dirty=True, changed_paths=("src/x.py",))
    monkeypatch.setattr(commands_module, "read_git_state", lambda root: dirty)
    assert "uncommitted" in command(*run_ou, "ou25-x", "--model", "ou25-base-rate")[2]
    assert "ou25-x" not in over_under_run_ids(store)


def test_no_command_opens_a_protected_file(built, store, tmp_path, command, monkeypatch):
    """Every new command, while each file-opening route is recorded. The protected files hold no
    Parquet data in this store, so reading one would also fail."""
    opened = []

    def recorder(original):
        def wrapper(*args, **kwargs):
            opened.extend(
                str(a) for a in (*args, *kwargs.values()) if isinstance(a, (str, type(store)))
            )
            return original(*args, **kwargs)

        return wrapper

    skip = ("load_development_data", "load_validation_data", "read_manifest")
    for owner, name in leakage_checks.FILE_ROUTES:
        if name not in skip:
            monkeypatch.setattr(owner, name, recorder(getattr(owner, name)))
    day = str(built[1].matches().query("season == '2012-13'")["match_date"].min())
    before = file_hashes(built[0])
    for args in (
        (
            "over-under",
            "run",
            "--model",
            "ou25-poisson",
            "--run-id",
            "ou25-new",
            "--seasons",
            "2011-12",
        ),
        ("over-under", "recheck", "ou25-new"),
        ("over-under", "compare", "ou25-poisson-1", "ou25-base-rate-1"),
        ("runs", "diagnose", "poisson-1", day, "--save"),
        ("runs", "calibration", "poisson-1", "--save"),
        ("run", "--model", "dixon-coles-2s", "--run-id", "dc-new", "--seasons", "2011-12"),
    ):
        opened.clear()
        assert command(*args)[0] == 0, args
        assert any(p.endswith("2010-11.parquet") for p in opened)  # the recorder works
        names = {str(p) for p in protected_files(built[0])}
        assert not [p for p in opened if p in names]
    assert len(protected_files(built[0])) == 4  # combined, two holdout, one final-test
    assert file_hashes(built[0]) == before
