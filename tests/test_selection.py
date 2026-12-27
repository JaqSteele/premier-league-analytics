"""The season-ahead model and Elo selection records (D-041, D-045). Synthetic data only."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
from league_helpers import changing_league
from leakage_checks import SCHEDULE_CONFIG

from pla import cli
from pla.evaluation import (
    VALIDATION_SEASONS,
    WalkForwardError,
    build_scope,
    canonical_json,
    development_data_from_frames,
    history_before,
    make_targets,
    run_walk_forward,
)
from pla.experiments import (
    GitState,
    RunStoreError,
    build_selection,
    check_run_id,
    check_season_ahead_run,
    comparisons,
    read_selection,
    rebuild_index,
    recheck_selection,
    run_ids,
    schedule_config,
    selection_ids,
    verify,
    verify_selections,
    write_run,
    write_selection,
)
from pla.experiments import commands as commands_module
from pla.experiments import selections as module
from pla.models import EloForecaster, ModelConfigError, SeasonAheadEloForecaster, create_model
from pla.models.elo import DEFAULT, approved_grid

COMMIT = "0123456789abcdef0123456789abcdef01234567"
CREATED = "2026-12-27T00:00:00+00:00"
CLEAN = GitState(commit=COMMIT, dirty=False, changed_paths=())
GRID = approved_grid()
GRID_IDS = [f"elo-{i:02d}" for i in range(24)]
PROBABILITIES = ["p_home", "p_draw", "p_away"]


def run_model(built_data, model, run_id, *, dirty=False, commit=COMMIT, seasons=None):
    scope = build_scope(built_data, list(seasons or VALIDATION_SEASONS))
    return run_walk_forward(
        model,
        built_data,
        scope,
        run_id=run_id,
        git_commit=commit,
        git_dirty=dirty,
        created_at_utc=CREATED,
    )


@pytest.fixture(scope="module")
def data():
    matches, results, _ = changing_league(("2010-11", *VALIDATION_SEASONS), ())
    return development_data_from_frames(matches, results)


@pytest.fixture(scope="module")
def built(data, tmp_path_factory):
    """A store with the 24 grid runs, their selection and its season-ahead run."""
    store = tmp_path_factory.mktemp("selection") / "experiments"
    for run_id, parameters in zip(GRID_IDS, GRID, strict=True):
        write_run(run_model(data, EloForecaster(parameters), run_id), store)
    record = build(store, data)
    write_selection(record, store)
    model = create_model("elo-season-ahead", schedule_config(record))
    write_run(run_model(data, model, "headline-1"), store)
    return store


def build(store, data, ids=GRID_IDS, name="selection-1"):
    return build_selection(
        store, name, ids, data, git_commit=COMMIT, git_dirty=False, created_at_utc=CREATED
    )


@pytest.fixture
def store(built, tmp_path):
    return shutil.copytree(built, tmp_path / "experiments")


@pytest.fixture(scope="module")
def frames(built):
    """Forecasts of every stored run, by run id."""
    return {r: stored_forecasts(built, r) for r in run_ids(built)}


def stored_forecasts(store, run_id):
    frame = pd.read_parquet(store / run_id / "artifacts" / "forecasts.parquet")
    return frame.set_index("match_id")[PROBABILITIES]


def in_season(data, frame, season):
    matches = data.matches()
    return frame.loc[matches.loc[matches["season"] == season, "match_id"]]


# --- The season-ahead model ---


def test_forecasts_equal_the_chosen_fixed_runs_exactly(built, data, frames):
    model = create_model("elo-season-ahead", SCHEDULE_CONFIG)
    found = run_model(data, model, "check-1").forecasts.frame().set_index("match_id")[PROBABILITIES]
    for season, entry in SCHEDULE_CONFIG["schedule"].items():
        fixed = GRID_IDS[[p.to_dict() for p in GRID].index(entry)]
        assert in_season(data, found, season).equals(in_season(data, frames[fixed], season))


@pytest.mark.parametrize("changed", ["2013-14", "2017-18", "2020-21"])
def test_a_schedule_entry_affects_its_own_season_and_no_other(data, changed):
    schedule = {s: dict(e) for s, e in SCHEDULE_CONFIG["schedule"].items()}
    schedule[changed] = next(
        p.to_dict() for p in GRID if p.k != schedule[changed]["k"] and p.c != schedule[changed]["c"]
    )
    neighbours = [s for s in VALIDATION_SEASONS if abs(int(s[:4]) - int(changed[:4])) <= 2]
    before, after = (
        run_model(data, create_model("elo-season-ahead", c), "check-1", seasons=neighbours)
        .forecasts.frame()
        .set_index("match_id")[PROBABILITIES]
        for c in (SCHEDULE_CONFIG, {"schedule": schedule})
    )
    for season in neighbours:
        same = in_season(data, before, season).equals(in_season(data, after, season))
        assert same == (season != changed)  # earlier and later seasons: bit for bit


class NextSeasonsConfiguration(SeasonAheadEloForecaster):
    """Negative control: uses the entry of the season after the target's."""

    def predict(self, history, targets):
        season = targets.frame()["season"].iloc[0]
        following = VALIDATION_SEASONS[VALIDATION_SEASONS.index(season) + 1]
        return EloForecaster(self._schedule[following]).predict(history, targets)


def test_a_model_that_reads_a_later_entry_is_detected(data):
    schedule = {s: dict(e) for s, e in SCHEDULE_CONFIG["schedule"].items()}
    schedule["2014-15"] = {"k": 10, "c": 0.5, "delta": 0}
    one, two = (
        run_model(
            data, NextSeasonsConfiguration.from_config(c), "check-1", seasons=["2013-14"]
        ).forecasts.frame()[PROBABILITIES]
        for c in (SCHEDULE_CONFIG, {"schedule": schedule})
    )
    assert not one.equals(two)


def test_schedule_configuration_rules(data):
    model = create_model("elo-season-ahead", SCHEDULE_CONFIG)
    assert create_model("elo-season-ahead", model.config()).config() == model.config()
    schedule = SCHEDULE_CONFIG["schedule"]
    without_last = {s: e for s, e in schedule.items() if s != "2020-21"}
    for bad, message in (
        (None, "only a schedule"),
        ({}, "only a schedule"),
        ({"schedule": schedule, "k": 20}, "only a schedule"),
        ({"schedule": [1]}, "must map each season"),
        ({"schedule": without_last}, "exactly the ten"),
        ({"schedule": {**schedule, "2021-22": DEFAULT.to_dict()}}, "exactly the ten"),
        ({"schedule": {**schedule, "2011-12": GRID[0].to_dict()}}, "must use the default"),
        ({"schedule": {**schedule, "2015-16": {"k": 0, "c": 1, "delta": 0}}}, "tests only"),
    ):
        with pytest.raises(ModelConfigError, match=message):
            create_model("elo-season-ahead", bad)
    day = data.matches()["match_date"].min()
    ids = list(data.matches().query("match_date == @day")["match_id"])
    with pytest.raises(ModelConfigError, match="no configuration for 2010-11"):
        model.predict(history_before(data, day), make_targets(data, ids, day))


# --- The selection rule ---


def losses(changes=()):
    """24 configurations with equal losses of 1 in every season, then the given changes."""
    table = [dict.fromkeys(VALIDATION_SEASONS, 1.0) for _ in GRID]
    for position, season, value in changes:
        table[position][season] = value
    return table


def entries(table):
    return [
        {"run_id": run_id, "parameters": p.to_dict(), "log_loss_by_season": by_season}
        for run_id, p, by_season in zip(GRID_IDS, GRID, table, strict=True)
    ]


def test_lowest_mean_wins_and_exact_ties_go_to_the_first_in_grid_order():
    seasons = VALIDATION_SEASONS[:2]
    chosen, scores, tied = module.select(losses([(7, "2012-13", 0.8)]), seasons)
    assert (chosen, scores[7], tied) == (7, pytest.approx(0.9), [7])
    chosen, _, tied = module.select(losses([(9, "2011-12", 0.5), (4, "2012-13", 0.5)]), seasons)
    assert (chosen, tied) == (4, [4, 9])
    assert module.select(losses(), seasons)[0] == 0
    # The smallest possible difference is not a tie.
    nearly = np.nextafter(0.5, 0)
    chosen, _, tied = module.select(
        losses([(4, "2011-12", 0.5), (9, "2011-12", nearly)]), ["2011-12"]
    )
    assert (chosen, tied) == (9, [9])
    with pytest.raises(RunStoreError, match="at least one season"):
        module.select(losses(), ())


@pytest.mark.parametrize(
    ("better", "worse"),
    [
        ((10, 1.0, -75), (20, 0.5, 0)),  # smaller k first
        ((20, 0.5, -75), (20, 0.75, 0)),  # then smaller c
        ((20, 0.5, 0), (20, 0.5, -75)),  # then delta nearer 0
    ],
)
def test_tie_breaking_order(better, worse):
    position = {(p.k, p.c, p.delta): i for i, p in enumerate(GRID)}
    table = losses([(position[better], "2011-12", 0.5), (position[worse], "2011-12", 0.5)])
    assert module.select(table, ["2011-12"])[0] == position[better]


def test_first_season_uses_the_default_whatever_the_evidence():
    table = losses([(0, s, 0.1) for s in VALIDATION_SEASONS])
    first = module._results(entries(table))["season_ahead"]["2011-12"]
    assert first["parameters"] == DEFAULT.to_dict() and first["basis"] == "default"
    assert first["eligible_seasons"] == [] and first["scores"] == []


def test_each_season_uses_strictly_earlier_seasons():
    assert module.eligible_seasons("2011-12") == ()
    assert module.eligible_seasons("2014-15") == ("2011-12", "2012-13", "2013-14")
    rng = np.random.default_rng(8)
    table = [{s: float(rng.uniform(0.9, 1.1)) for s in VALIDATION_SEASONS} for _ in GRID]
    original = module._results(entries(table))
    for i, season in enumerate(VALIDATION_SEASONS):
        changed = [
            {s: 2 - v if s >= season else v for s, v in by_season.items()} for by_season in table
        ]
        found = module._results(entries(changed))
        for s in VALIDATION_SEASONS[: i + 1]:  # up to and including the changed season itself
            assert found["season_ahead"][s] == original["season_ahead"][s]
        assert found["frozen"] != original["frozen"]
        if i + 1 < len(VALIDATION_SEASONS):
            later = VALIDATION_SEASONS[i + 1]
            assert found["season_ahead"][later] != original["season_ahead"][later]


def test_a_rule_that_includes_the_target_season_is_detected(monkeypatch):
    honest = module.eligible_seasons

    def peeking(season):
        return (*honest(season), season) if season != "2011-12" else ()

    monkeypatch.setattr(module, "eligible_seasons", peeking)
    one = module._results(entries(losses([(3, "2012-13", 0.5)])))["season_ahead"]["2012-13"]
    two = module._results(entries(losses([(8, "2012-13", 0.5)])))["season_ahead"]["2012-13"]
    assert one["run_id"] != two["run_id"]  # its own season's losses change its choice


def test_headline_and_frozen_choices_are_separate():
    # Configuration 5 is best early on; 12 is so good in the last season that it wins overall.
    table = losses([(5, "2011-12", 0.9), (12, "2020-21", 0.1)])
    results = module._results(entries(table))
    assert {results["season_ahead"][s]["run_id"] for s in VALIDATION_SEASONS[1:]} == {"elo-05"}
    assert results["frozen"]["run_id"] == "elo-12"
    assert results["frozen"]["eligible_seasons"] == list(VALIDATION_SEASONS)
    assert "not an estimate of performance" in results["frozen"]["meaning"]


def test_grid_edges_are_reported_for_k_c_and_delta():
    edge = {p: module._edges(p) for p in GRID}
    # Delta is always at an edge: its approved grid has only two values.
    assert edge[DEFAULT] == ["delta"] and all("delta" in names for names in edge.values())
    assert {tuple(edge[p]) for p in GRID if p.k in (10, 40) and p.c == 0.75} == {("k", "delta")}
    assert {tuple(edge[p]) for p in GRID if p.k in (20, 30) and p.c != 0.75} == {("c", "delta")}
    assert {tuple(edge[p]) for p in GRID if p.k == 40 and p.c == 1.0} == {("k", "c", "delta")}
    assert "delta is always at an edge" in module.RULE["grid_edges"]


# --- Records ---


def test_record_contents(store, data):
    record = read_selection(store, "selection-1")
    assert [r["run_id"] for r in record["runs"]] == GRID_IDS
    assert [r["parameters"] for r in record["runs"]] == [p.to_dict() for p in GRID]
    assert record["runs_git_commit"] == COMMIT
    assert record["data_snapshot_sha256"] == data.snapshot_sha256
    assert record["scope"]["n_matches"] == 300
    # Recalculate every choice from the stored run records, without the module's own rule.
    stored = {
        r: json.loads((store / r / "run.json").read_bytes())["evaluation"]["by_season"]
        for r in GRID_IDS
    }
    for i, season in enumerate(VALIDATION_SEASONS):
        choice = record["season_ahead"][season]
        assert choice["eligible_seasons"] == list(VALIDATION_SEASONS[:i])
        if i:
            means = [
                sum(stored[r][s]["log_loss"] for s in VALIDATION_SEASONS[:i]) / i for r in GRID_IDS
            ]
            assert choice["scores"] == pytest.approx(means, abs=1e-14)
            assert choice["run_id"] == GRID_IDS[int(np.argmin(means))]
    text = json.dumps(record)
    assert not any(w in text for w in ("home_goals", "p_home", "outcome", "2010-11", "2021-22"))


def test_the_order_of_the_runs_does_not_matter(store, data):
    assert build(store, data, GRID_IDS[::-1]) == read_selection(store, "selection-1")


def test_store_verifies_including_the_season_ahead_run(store, frames, data):
    report = verify_selections(store)
    assert report.ok and report.warnings == [] and verify(store).ok
    record = read_selection(store, "selection-1")
    assert check_season_ahead_run(store, record, "headline-1") is True
    for season, choice in record["season_ahead"].items():
        assert in_season(data, frames["headline-1"], season).equals(
            in_season(data, frames[choice["run_id"]], season)
        )


def test_the_season_ahead_run_is_the_primary_comparison(store, data):
    write_run(run_model(data, create_model("base-rate"), "base-1"), store)
    record = comparisons.build_comparison(store, "cmp-1", "headline-1", "base-1", data)
    assert record["role"] == "primary" and record["conclusion"] is not None
    fixed = comparisons.build_comparison(store, "cmp-2", "elo-00", "base-1", data)
    assert fixed["role"] == "context" and fixed["conclusion"] is None


def test_selections_are_kept_apart_from_runs(store):
    assert "selections" not in run_ids(store) and selection_ids(store) == ["selection-1"]
    with pytest.raises(RunStoreError, match="reserved for saved selections"):
        check_run_id("selections")
    before = (store / "selections" / "selection-1.json").read_bytes()
    with pytest.raises(RunStoreError, match="already exists"):
        write_selection(read_selection(store, "selection-1"), store)
    assert (store / "selections" / "selection-1.json").read_bytes() == before


def test_incomplete_or_mixed_grids_are_refused(store, data):
    with pytest.raises(RunStoreError, match="exactly 24 different runs"):
        build(store, data, GRID_IDS[:-1])
    with pytest.raises(RunStoreError, match="exactly 24 different runs"):
        build(store, data, [*GRID_IDS[:-1], GRID_IDS[0]])
    with pytest.raises(RunStoreError, match="not an 'elo' run"):
        build(store, data, [*GRID_IDS[:-1], "headline-1"])
    write_run(run_model(data, EloForecaster(GRID[0]), "again-1"), store)
    with pytest.raises(RunStoreError, match="configuration appears twice"):
        build(store, data, [*GRID_IDS[:-1], "again-1"])
    write_run(run_model(data, EloForecaster(GRID[-1]), "commit-1", commit="f" * 40), store)
    with pytest.raises(RunStoreError, match="runs_git_commit differs"):
        build(store, data, [*GRID_IDS[:-1], "commit-1"])
    write_run(run_model(data, EloForecaster(GRID[-1]), "dirty-1", dirty=True), store)
    with pytest.raises(RunStoreError, match="runs_git_dirty differs"):
        build(store, data, [*GRID_IDS[:-1], "dirty-1"])
    part = VALIDATION_SEASONS[:3]
    write_run(run_model(data, EloForecaster(GRID[-1]), "part-1", seasons=part), store)
    with pytest.raises(RunStoreError, match="scope differs"):
        build(store, data, [*GRID_IDS[:-1], "part-1"])


# --- Tampering ---


def save(store, record, *, rehash=True):
    if rehash:
        record["content_sha256"] = comparisons.content_sha256(record)
    path = store / "selections" / "selection-1.json"
    path.write_bytes((canonical_json(record) + "\n").encode("utf-8"))


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("season_ahead", "2015-16", "run_id"), "elo-99"),
        (("season_ahead", "2015-16", "parameters", "k"), 99),
        (("season_ahead", "2015-16", "eligible_seasons"), list(VALIDATION_SEASONS)),
        (("season_ahead", "2015-16", "scores", 3), 0.5),
        (("season_ahead", "2011-12", "parameters"), {"k": 10, "c": 0.5, "delta": 0}),
        (("frozen", "run_id"), "elo-99"),
        (("frozen", "meaning"), "expected performance"),
        (("rule", "ties"), "random"),
        (("runs", 0, "log_loss_by_season", "2011-12"), 0.1),
        (("runs", 0, "log_loss_by_season", "2011-12"), "+inf"),
        (("runs", 0, "parameters", "c"), 0.75),
        (("runs", 0, "run_id"), "elo-01"),
        (("runs", 0, "forecast_content_sha256"), "x"),
        (("runs", 0, "model_version"), "2"),
        (("runs",), []),
        (("runs_git_commit",), None),
        (("scope", "n_matches"), 1),
        (("scope", "seasons"), ["2011-12"]),
        (("record_format",), "other"),
        (("extra",), 1),
    ],
    ids=lambda v: "-".join(map(str, v)) if isinstance(v, tuple) else None,
)
def test_altered_records_are_found_even_with_a_new_hash(store, path, value):
    record = read_selection(store, "selection-1")
    part = record
    for key in path[:-1]:
        part = part[key]
    part[path[-1]] = value
    save(store, record)
    with pytest.raises(RunStoreError, match="selection selection-1"):
        read_selection(store, "selection-1")
    assert not verify_selections(store).ok


def test_any_change_without_a_new_hash_is_found(store):
    record = read_selection(store, "selection-1")
    record["runs"][5]["forecasts_sha256"] = "0" * 64
    save(store, record, rehash=False)
    with pytest.raises(RunStoreError, match="content_sha256 does not match"):
        read_selection(store, "selection-1")


def test_a_consistent_forgery_is_found_from_the_run_records(store):
    # Improve one run's losses and recalculate every choice that follows.
    record = read_selection(store, "selection-1")
    for season in VALIDATION_SEASONS:
        record["runs"][2]["log_loss_by_season"][season] = 0.5
    record |= module._results(record["runs"])
    save(store, record)
    assert read_selection(store, "selection-1")["frozen"]["run_id"] == "elo-02"
    assert "elo-02: log_loss_by_season differs" in verify_selections(store).errors[0]


@pytest.mark.parametrize("key", ["record_sha256", "forecasts_sha256", "forecast_content_sha256"])
def test_run_hashes_are_checked(store, key):
    record = read_selection(store, "selection-1")
    record["runs"][7][key] = "0" * 64
    save(store, record)
    assert f"elo-07: {key}" in verify_selections(store).errors[0]


def test_a_season_ahead_run_needs_a_matching_selection_and_forecasts(store, data):
    record = read_selection(store, "selection-1")
    write_run(run_model(data, create_model("elo-season-ahead", SCHEDULE_CONFIG), "other-1"), store)
    with pytest.raises(RunStoreError, match="does not name selection selection-1"):
        check_season_ahead_run(store, record, "other-1")
    assert verify_selections(store).errors == ["other-1: names no selection record"]


def reference_to(record, **changes):
    config = schedule_config(record)
    return config | {"selection": config["selection"] | changes}


@pytest.fixture
def twins(store, data):
    """Two valid selections with the same schedule but different runs as their evidence."""
    again = [f"again-{i:02d}" for i in range(24)]
    for old, new in zip(GRID_IDS, again, strict=True):
        table = pd.read_parquet(store / old / "artifacts" / "forecasts.parquet")
        (store / new / "artifacts").mkdir(parents=True)
        path = store / new / "artifacts" / "forecasts.parquet"
        table.assign(run_id=new).to_parquet(path, index=False)
        text = (
            (store / old / "run.json").read_text(encoding="utf-8").replace(f'"{old}"', f'"{new}"')
        )
        stored = json.loads(text)
        stored["evaluation"]["manifest"]["git_commit"] = "f" * 40  # made at another commit
        stored["artifacts"]["forecasts"]["sha256"] = comparisons._sha256(path.read_bytes())
        (store / new / "run.json").write_bytes((canonical_json(stored) + "\n").encode("utf-8"))
    rebuild_index(store)
    second = build(store, data, again, "selection-2")
    write_selection(second, store)
    first = read_selection(store, "selection-1")
    assert schedule_config(first)["schedule"] == schedule_config(second)["schedule"]
    assert first["content_sha256"] != second["content_sha256"]
    return first, second


def test_identical_schedules_are_told_apart_by_their_selection(store, data, twins):
    first, second = twins
    write_run(
        run_model(data, create_model("elo-season-ahead", schedule_config(second)), "headline-2"),
        store,
    )
    report = verify_selections(store)
    assert report.ok and verify(store).ok
    assert check_season_ahead_run(store, first, "headline-1")
    assert check_season_ahead_run(store, second, "headline-2")
    for record, run_id in ((second, "headline-1"), (first, "headline-2")):
        with pytest.raises(RunStoreError, match="does not name selection"):
            check_season_ahead_run(store, record, run_id)
    # The other selection's identical schedule is no substitute for the one that was named.
    (store / "selections" / "selection-2.json").unlink()
    errors = verify_selections(store).errors
    assert errors == ["headline-2: selection 'selection-2' is missing or did not verify"]


def test_evidence_of_the_named_selection_is_what_counts(store, twins):
    # Damage a run behind selection-1 only. Its headline run fails; selection-2 is unaffected.
    record = read_selection(store, "selection-1")
    path = store / "elo-20" / "artifacts" / "forecasts.parquet"
    path.write_bytes(path.read_bytes() + b"x")
    assert record["runs"][20]["run_id"] == "elo-20"
    errors = verify_selections(store).errors
    assert errors == [
        "selection selection-1: elo-20: forecast file does not match",
        "headline-1: selection 'selection-1' is missing or did not verify",
    ]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"content_sha256": "0" * 64}, "does not name selection selection-1 with its content hash"),
        ({"selection_id": "selection-9"}, "selection 'selection-9' is missing or did not verify"),
    ],
)
def test_incorrect_selection_references_are_found(store, data, changes, message):
    config = reference_to(read_selection(store, "selection-1"), **changes)
    write_run(run_model(data, create_model("elo-season-ahead", config), "other-1"), store)
    errors = verify_selections(store).errors
    assert len(errors) == 1 and errors[0].startswith("other-1") and message in errors[0]


def test_a_correct_reference_with_another_schedule_is_found(store, data):
    record = read_selection(store, "selection-1")
    config = schedule_config(record) | {"schedule": SCHEDULE_CONFIG["schedule"]}
    assert config["schedule"] != schedule_config(record)["schedule"]
    write_run(run_model(data, create_model("elo-season-ahead", config), "other-1"), store)
    assert (
        "does not use the schedule of selection selection-1" in verify_selections(store).errors[0]
    )


def test_a_selection_made_again_is_not_the_one_that_was_named(store, data):
    # Same id, runs and schedule, but created at another time: a different record.
    other = build_selection(
        store, "selection-1", GRID_IDS, data, created_at_utc="2026-12-28T00:00:00+00:00"
    )
    save(store, other)
    assert "headline-1: does not name selection" in verify_selections(store).errors[0]


def test_the_selection_reference_never_affects_a_forecast(data):
    plain = create_model("elo-season-ahead", SCHEDULE_CONFIG)
    reference = {"selection_id": "selection-1", "content_sha256": "a" * 64}
    named = create_model("elo-season-ahead", SCHEDULE_CONFIG | {"selection": reference})
    assert "selection" not in plain.config() and named.config()["selection"] == reference
    one, two = (
        run_model(data, m, "check-1", seasons=["2012-13"]).forecasts.frame() for m in (plain, named)
    )
    assert one.equals(two)
    for bad in ({}, "selection-1", {"selection_id": "x"}, reference | {"content_sha256": "A" * 64}):
        with pytest.raises(ModelConfigError, match="selection must have"):
            create_model("elo-season-ahead", SCHEDULE_CONFIG | {"selection": bad})


# --- Re-scoring the 24 runs ---


def forge_score(store, run_id="elo-02", factor=0.9):
    """Lower a run's stored log losses consistently: overall, every season, and the index."""
    path = store / run_id / "run.json"
    stored = json.loads(path.read_bytes())
    evaluation = stored["evaluation"]
    for summary in (evaluation["overall"], *evaluation["by_season"].values()):
        summary["log_loss"] *= factor
    path.write_bytes((canonical_json(stored) + "\n").encode("utf-8"))
    rebuild_index(store)


def test_a_wrong_stored_score_cannot_become_a_selection(store, data):
    forge_score(store)
    assert verify(store).ok  # the forged run record is consistent in itself
    with pytest.raises(RunStoreError, match="elo-02: re-scored evaluation differs"):
        build(store, data, name="selection-2")


def test_a_selection_from_a_wrong_score_is_found_by_rechecking(store, data, monkeypatch):
    shutil.rmtree(store / "headline-1")
    forge_score(store)
    with monkeypatch.context() as patch:  # make the selection as if nothing had been re-scored
        patch.setattr(module, "_rescore", lambda *args: None)
        save(store, build(store, data))
    assert read_selection(store, "selection-1")["frozen"]["run_id"] == "elo-02"  # the forgery won
    assert verify_selections(store).ok  # consistent with the forged run record
    with pytest.raises(RunStoreError, match="elo-02: re-scored evaluation differs"):
        recheck_selection(store, "selection-1", data)


def test_every_run_is_rescored(store, data, monkeypatch):
    seen = []
    original = module.load_run_result

    def recording(directory, run_id, given):
        seen.append(run_id)
        return original(directory, run_id, given)

    monkeypatch.setattr(module, "load_run_result", recording)
    assert recheck_selection(store, "selection-1", data) == read_selection(store, "selection-1")
    assert seen == GRID_IDS


def test_rescoring_needs_the_same_data(store):
    matches, results, _ = changing_league(("2010-11", *VALIDATION_SEASONS), (), seed=5)
    other = development_data_from_frames(matches, results)
    with pytest.raises(RunStoreError, match="data has changed since this run"):
        recheck_selection(store, "selection-1", other)


class SlightlyWrong(SeasonAheadEloForecaster):
    """Negative control: correct schedule, forecasts altered in the last digits."""

    def predict(self, history, targets):
        probs = super().predict(history, targets)
        probs[0] = [np.nextafter(probs[0][0], 1), probs[0][1], probs[0][2]]
        return probs


def test_season_ahead_forecasts_must_be_exactly_the_fixed_ones(store, data):
    record = read_selection(store, "selection-1")
    model = SlightlyWrong.from_config(schedule_config(record))
    write_run(run_model(data, model, "wrong-1"), store)
    with pytest.raises(RunStoreError, match="wrong-1: the .* log loss differs|forecasts differ"):
        check_season_ahead_run(store, record, "wrong-1")


def test_missing_forecast_files_are_a_warning(store, data):
    shutil.rmtree(store / "elo-10" / "artifacts")
    report = verify_selections(store)
    assert report.ok and "elo-10: forecast file not available locally" in report.warnings
    with pytest.raises(RunStoreError, match="not available locally"):
        build(store, data)


@pytest.mark.parametrize("text", [b"{", b"[]\n", b"{}\n", b"\xff"])
def test_unreadable_records_are_reported_not_raised(store, text):
    shutil.rmtree(store / "headline-1")
    (store / "selections" / "selection-1.json").write_bytes(text)
    assert len(verify_selections(store).errors) == 1


def test_unexpected_entries_are_reported(store):
    (store / "selections" / "notes.txt").write_bytes(b"x")
    assert verify_selections(store).errors == ["selections/notes.txt: unexpected entry"]
    shutil.rmtree(store / "selections")
    shutil.rmtree(store / "headline-1")
    assert verify_selections(store).ok
    (store / "selections").write_bytes(b"x")
    assert verify_selections(store).errors == ["selections: must be a directory"]


# --- Command line ---


def test_select_verify_and_recheck_commands(store, data, capsys, monkeypatch):
    monkeypatch.setattr(commands_module, "read_git_state", lambda root: CLEAN)
    monkeypatch.setattr(commands_module, "load_validation_data", lambda directory: data)
    common = ["--experiments-dir", str(store)]
    assert cli.main(["runs", "select", "selection-2", *GRID_IDS, *common]) == 0
    out = capsys.readouterr().out
    assert "2011-12\t20\t0.75\t-75" in out and "tuning score only" in out
    assert "at grid edge: delta" in out and "delta is always at an edge" in out
    assert cli.main(["runs", "verify", *common]) == 0
    assert cli.main(["runs", "recheck", "selection-2", "--selection", *common]) == 0
    assert cli.main(["runs", "recheck", "selection-2", *common]) == 1  # not a comparison
    assert cli.main(["runs", "select", "selection-2", *GRID_IDS, *common]) == 1
    dirty = GitState(commit=COMMIT, dirty=True, changed_paths=("src/x.py",))
    monkeypatch.setattr(commands_module, "read_git_state", lambda root: dirty)
    assert cli.main(["runs", "select", "selection-3", *GRID_IDS, *common]) == 1
    assert selection_ids(store) == ["selection-1", "selection-2"]
    record = read_selection(store, "selection-1")
    record["frozen"]["run_id"] = "elo-99"
    save(store, record)
    assert cli.main(["runs", "verify", *common]) == 1


def test_run_with_a_selection(store, data, capsys, monkeypatch, frames):
    monkeypatch.setattr(commands_module, "read_git_state", lambda root: CLEAN)
    monkeypatch.setattr(commands_module, "load_validation_data", lambda directory: data)
    common = ["--experiments-dir", str(store)]
    run = ["run", "--run-id", "cli-1", "--selection", "selection-1", *common]
    assert cli.main([*run, "--model", "elo"]) == 1
    assert "no other model accepts it" in capsys.readouterr().err
    assert cli.main([*run, "--model", "elo-season-ahead"]) == 0
    assert stored_forecasts(store, "cli-1").equals(frames["headline-1"])
    assert verify_selections(store).ok
    stored = json.loads((store / "cli-1" / "run.json").read_bytes())
    named = stored["evaluation"]["manifest"]["config"]["model"]["selection"]
    record = read_selection(store, "selection-1")
    assert named == {"selection_id": "selection-1", "content_sha256": record["content_sha256"]}


def test_season_ahead_cannot_be_run_without_a_valid_selection(
    store, data, capsys, monkeypatch, tmp_path
):
    monkeypatch.setattr(commands_module, "read_git_state", lambda root: CLEAN)
    monkeypatch.setattr(commands_module, "load_validation_data", lambda directory: data)

    def attempt(*args):
        code = cli.main(
            ["run", "--model", "elo-season-ahead", "--run-id", "cli-1", *args]
            + ["--experiments-dir", str(store)]
        )
        assert code == 1 and "cli-1" not in run_ids(store)
        return capsys.readouterr().err

    assert "needs --selection" in attempt()
    # A hand-written configuration is refused, even one that names a real selection.
    config = tmp_path / "config.json"
    config.write_text(json.dumps(schedule_config(read_selection(store, "selection-1"))), "utf-8")
    assert "needs --selection" in attempt("--config", str(config))
    assert "record is missing" in attempt("--selection", "selection-9")
    assert "different data snapshot or scope" in attempt(
        "--selection", "selection-1", "--seasons", "2011-12:2012-13"
    )
    shutil.rmtree(store / "elo-03" / "artifacts")
    assert "elo-03: forecast file not available" in attempt("--selection", "selection-1")
    shutil.rmtree(store / "elo-03")
    assert "run.json is missing" in attempt("--selection", "selection-1")


def test_a_run_outside_the_schedule_is_refused(data):
    matches, results, _ = changing_league(("2010-11", *VALIDATION_SEASONS), ())
    renamed = matches.assign(season=matches["season"].replace({"2010-11": "2009-10"}))
    gap = development_data_from_frames(renamed, results)
    with pytest.raises(WalkForwardError, match="2011-12 cannot follow 2009-10"):
        run_model(gap, EloForecaster(), "check-1", seasons=["2011-12"])
