"""Version 2 selections, season-ahead runs and M3 comparison roles (D-056, D-057, D-061, D-062).

Invented data only. One store holds the 72 grid runs of three families, their selections and
their season-ahead runs, made through the same functions as real runs would be.
"""

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from stage_c_helpers import (
    CLEAN,
    COMMIT,
    FACTS,
    FORECASTS,
    file_hashes,
    load_json,
    run_model,
    save_json,
    stored_forecasts,
    write_small_processed,
)

from pla import cli, paths
from pla.evaluation import VALIDATION_SEASONS, compare
from pla.evaluation.data import _development_results
from pla.evaluation.uncertainty import comparison_autocorrelation, comparison_intervals
from pla.experiments import (
    GitState,
    RunStoreError,
    build_comparison,
    build_selection,
    check_season_ahead_run,
    load_run_result,
    load_validation_data,
    read_comparison,
    read_selection,
    rebuild_index,
    recheck_comparison,
    recheck_selection,
    run_ids,
    schedule_config,
    selection_ids,
    verify,
    verify_comparisons,
    verify_selections,
    write_comparison,
    write_run,
    write_selection,
)
from pla.experiments import commands as commands_module
from pla.experiments import comparisons as comparisons_module
from pla.experiments import selections as module
from pla.experiments.records import sha256
from pla.models import create_model
from pla.models.goals import DEFAULT, approved_grid

GRID = approved_grid()
IDS = {
    "elo": [f"elo-{i:02d}" for i in range(24)],
    "poisson": [f"poi-{i:02d}" for i in range(24)],
    "dixon-coles-2s": [f"dc-{i:02d}" for i in range(24)],
}
SELECTIONS = {"elo": "sel-elo", "poisson": "sel-poi", "dixon-coles-2s": "sel-dc"}
AHEAD = {"elo": "ahead-elo", "poisson": "ahead-poi", "dixon-coles-2s": "ahead-dc"}
GOALS = ("poisson", "dixon-coles-2s")
EACH_FAMILY = pytest.mark.parametrize("model_id", GOALS)


def build(store, data, model_id, ids=None, name=None):
    return build_selection(
        store, name or SELECTIONS[model_id], ids or IDS[model_id], data, model_id=model_id, **FACTS
    )


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("stage-c")
    # The protected files are unreadable from the start: nothing below may open them.
    processed = write_small_processed(root / "processed", protected="unreadable")
    data = load_validation_data(processed)
    store = root / "experiments"
    for model_id, ids in IDS.items():
        family = module.FAMILIES[model_id]
        for run_id, parameters in zip(ids, family.approved_grid(), strict=True):
            write_run(run_model(data, family.fixed(parameters), run_id), store)
        record = build(store, data, model_id)
        write_selection(record, store)
        model = create_model(family.adaptive.model_id, schedule_config(record))
        write_run(run_model(data, model, AHEAD[model_id]), store)
    return processed, data, store


@pytest.fixture
def store(built, tmp_path):
    return shutil.copytree(built[2], tmp_path / "experiments")


@pytest.fixture
def data(built):
    return built[1]


def selection_path(store, model_id):
    return store / "selections" / f"{SELECTIONS[model_id]}.json"


# --- The rule for goals families ---


def table(changes=()):
    """24 configurations with losses of 1 in every season, then the given changes."""
    losses = [dict.fromkeys(VALIDATION_SEASONS, 1.0) for _ in GRID]
    for position, season, value in changes:
        losses[position][season] = value
    return [
        {"run_id": r, "parameters": p.to_dict(), "log_loss_by_season": by_season}
        for r, p, by_season in zip(IDS["poisson"], GRID, losses, strict=True)
    ]


def results(entries):
    return module._results(entries, module.FAMILIES["poisson"])


@pytest.mark.parametrize(
    ("better", "worse"),
    [
        ((180, 0.10, 0.10), (1460, 0.15, 0.0)),  # smaller sigma first
        ((1460, 0.15, 0.10), (730, 0.15, 0.0)),  # then the longer half-life
        ((365, 0.22, 0.0), (365, 0.22, 0.10)),  # then delta = 0
    ],
)
def test_tie_order(better, worse):
    position = {tuple(p.to_dict().values()): i for i, p in enumerate(GRID)}
    entries = table([(position[better], "2011-12", 0.5), (position[worse], "2011-12", 0.5)])
    choice = results(entries)["season_ahead"]["2012-13"]
    assert tuple(choice["parameters"].values()) == better
    assert set(choice["tied_run_ids"]) == {IDS["poisson"][position[p]] for p in (better, worse)}


def test_first_season_uses_the_default_and_the_mean_is_unweighted():
    found = results(table([(0, s, 0.1) for s in VALIDATION_SEASONS]))["season_ahead"]["2011-12"]
    assert found["parameters"] == DEFAULT.to_dict() and found["basis"] == "default"
    assert found["scores"] == [] and found["eligible_seasons"] == []
    choice = results(table([(3, "2011-12", 0.4), (3, "2012-13", 0.8)]))["season_ahead"]["2014-15"]
    assert choice["lowest_score"] == pytest.approx((0.4 + 0.8 + 1.0) / 3, abs=1e-15)
    assert choice["scores"][3] == {"run_id": "poi-03", "score": choice["lowest_score"]}


def test_a_choice_never_depends_on_its_own_or_a_later_season():
    rng = np.random.default_rng(3)
    entries = table()
    for entry in entries:
        entry["log_loss_by_season"] = {s: float(rng.uniform(0.9, 1.1)) for s in VALIDATION_SEASONS}
    original = results(entries)["season_ahead"]
    for i, season in enumerate(VALIDATION_SEASONS):
        changed = [
            e
            | {
                "log_loss_by_season": {
                    s: 2 - v if s >= season else v for s, v in e["log_loss_by_season"].items()
                }
            }
            for e in entries
        ]
        found = results(changed)["season_ahead"]
        assert all(found[s] == original[s] for s in VALIDATION_SEASONS[: i + 1])
        if i + 1 < len(VALIDATION_SEASONS):
            assert found[VALIDATION_SEASONS[i + 1]] != original[VALIDATION_SEASONS[i + 1]]


@pytest.mark.parametrize("leak", ["current season", "all seasons"])
def test_a_schedule_made_with_later_results_is_refused(store, data, monkeypatch, leak):
    """Negative control: the same record, but with choices that saw the season itself or later
    ones. The reader recalculates every choice from strictly earlier seasons."""

    def peeking(season):
        if season == VALIDATION_SEASONS[0]:
            return ()
        last = VALIDATION_SEASONS.index(season) + 1 if leak == "current season" else 10
        return VALIDATION_SEASONS[:last]

    with monkeypatch.context() as patch:
        patch.setattr(module, "eligible_seasons", peeking)
        record = build(store, data, "poisson", name="sel-leaky")
    save_json(store / "selections" / "sel-leaky.json", record)
    with pytest.raises(RunStoreError, match="season_ahead does not follow"):
        read_selection(store, "sel-leaky")
    record["season_ahead"] = {
        s: c | {"eligible_seasons": list(VALIDATION_SEASONS[:i])}  # the leak hidden
        for i, (s, c) in enumerate(record["season_ahead"].items())
    }
    save_json(store / "selections" / "sel-leaky.json", record)
    with pytest.raises(RunStoreError, match="season_ahead does not follow"):
        read_selection(store, "sel-leaky")


# --- Records ---


PUBLISHED = {  # SHA-256 of the M2.4 records as committed; they never change
    "comparisons/base-rate-vs-uniform-v1.json": "5ac367542708413a68ee24b69c1fb6dfdb256c91644667e9ee4e6b1d6c74c949",
    "comparisons/elo-season-ahead-vs-base-rate-v1.json": "2beb55d11c6748f081d295f2a7686c09d5765ce64863173d6b84676eeada8302",
    "comparisons/elo-season-ahead-vs-uniform-v1.json": "a8f3d6024eddb2a469551a295fc240f3ba98097bcc86056fb9b5b8f8f981a2fb",
    "selections/elo-selection-v1.json": "0c3ac616cb989ffb8fc182abf03eec11345794cdb2f5641b1d21ff91eeb05c1b",
}


def test_the_published_m24_records_are_unchanged_and_readable():
    root = paths.REPO_ROOT / "experiments"
    assert {name: sha256((root / name).read_bytes()) for name in PUBLISHED} == PUBLISHED
    assert read_selection(root, "elo-selection-v1")["record_format"] == "pla.selection.record/1"
    for name in list(PUBLISHED)[:3]:
        record = read_comparison(root, Path(name).stem)
        assert record["record_format"] == "pla.comparison.record/1"
    assert verify_selections(root).ok and verify_comparisons(root).ok


@EACH_FAMILY
def test_record_contents(store, data, model_id):
    record = read_selection(store, SELECTIONS[model_id])
    assert record["record_format"] == "pla.selection.record/2"
    assert record["family"] == {
        "model_id": model_id,
        "model_version": "1",
        "season_ahead_model_id": f"{model_id}-season-ahead",
        "season_ahead_model_version": "1",
    }
    assert [r["run_id"] for r in record["runs"]] == IDS[model_id]
    assert [r["parameters"] for r in record["runs"]] == [p.to_dict() for p in GRID]
    assert record["result_access"]["result_access"] == "burn_in_and_validation_only"
    assert record["result_access"]["result_seasons"] == ["2010-11", *VALIDATION_SEASONS]
    # Every choice again, from the stored run records and without the module's rule.
    stored = {
        r: load_json(store / r / "run.json")["evaluation"]["by_season"] for r in IDS[model_id]
    }
    for i, season in enumerate(VALIDATION_SEASONS):
        choice = record["season_ahead"][season]
        assert choice["eligible_seasons"] == list(VALIDATION_SEASONS[:i])
        assert set(choice["grid_position"]) == {"half_life_days", "sigma", "delta"}
        assert choice["grid_position"]["delta"] in ("lowest", "highest")
        if i:
            means = [
                sum(stored[r][s]["log_loss"] for s in VALIDATION_SEASONS[:i]) / i
                for r in IDS[model_id]
            ]
            assert [s["run_id"] for s in choice["scores"]] == IDS[model_id]
            assert [s["score"] for s in choice["scores"]] == pytest.approx(means, abs=1e-14)
            assert choice["run_id"] == IDS[model_id][int(np.argmin(means))]
    assert record["frozen"]["eligible_seasons"] == list(VALIDATION_SEASONS)
    assert "not an estimate of performance" in record["frozen"]["meaning"]
    text = json.dumps(record)
    assert not any(w in text for w in ("home_goals", "p_home", "2021-22", "2023-24", "brier"))


def test_the_version_1_format_is_unchanged(store):
    record = read_selection(store, "sel-elo")
    assert record["record_format"] == "pla.selection.record/1"
    assert not {"family", "result_access", "walk_forward"} & set(record)
    choice = record["season_ahead"]["2015-16"]
    assert "at_grid_edge" in choice and "grid_position" not in choice
    assert all(type(s) is float for s in choice["scores"])


@EACH_FAMILY
def test_season_ahead_runs_equal_the_chosen_fixed_runs_exactly(store, data, model_id):
    record = read_selection(store, SELECTIONS[model_id])
    assert check_season_ahead_run(store, record, AHEAD[model_id]) is True
    found = stored_forecasts(store, AHEAD[model_id])
    season_of = data.matches().set_index("match_id")["season"]
    for season, choice in record["season_ahead"].items():
        rows = [m for m in found.index if season_of[m] == season]
        assert len(rows) == 12
        assert found.loc[rows].equals(stored_forecasts(store, choice["run_id"]).loc[rows])


def test_the_whole_store_verifies(store, data):
    assert verify(store).ok
    report = verify_selections(store)
    assert report.ok and report.warnings == []
    for selection_id in SELECTIONS.values():
        assert recheck_selection(store, selection_id, data)["selection_id"] == selection_id


def test_families_are_never_combined(store, data):
    with pytest.raises(RunStoreError, match="not an 'poisson' run"):
        build(store, data, "poisson", [*IDS["poisson"][:-1], IDS["dixon-coles-2s"][-1]], "sel-x")
    with pytest.raises(RunStoreError, match="not an 'poisson' run"):
        build(store, data, "poisson", IDS["dixon-coles-2s"], "sel-x")
    with pytest.raises(RunStoreError, match="exactly 24 different runs"):
        build(store, data, "poisson", IDS["poisson"] + IDS["dixon-coles-2s"], "sel-x")
    with pytest.raises(RunStoreError, match="exactly 24 different runs"):
        build(store, data, "poisson", [*IDS["poisson"], IDS["poisson"][0]], "sel-x")
    with pytest.raises(RunStoreError, match="no selection for 'base-rate'"):
        build_selection(store, "sel-x", IDS["poisson"], data, model_id="base-rate")


def test_mixed_runs_are_refused(store, data):
    model = create_model("poisson", GRID[-1].to_dict())
    others = IDS["poisson"][:-1]
    for run_id, facts, message in (
        ("other-commit", {"git_commit": "f" * 40}, "runs_git_commit differs"),
        ("other-dirty", {"git_dirty": True}, "runs_git_dirty differs"),
        ("other-scope", {"seasons": VALIDATION_SEASONS[:3]}, "scope differs"),
        ("poi-again", {}, None),
    ):
        write_run(run_model(data, model, run_id, **facts), store)
        if message:
            with pytest.raises(RunStoreError, match=message):
                build(store, data, "poisson", [*others, run_id], "sel-x")
    with pytest.raises(RunStoreError, match="configuration appears twice"):
        build(store, data, "poisson", [*IDS["poisson"][1:], "poi-again"], "sel-x")


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("record_format",), "pla.selection.record/1", "keys"),
        (("record_format",), "pla.selection.record/3", "unknown record_format"),
        (("family", "model_id"), "dixon-coles-2s", "unknown model family"),
        (("family", "model_version"), "2", "unknown model family"),
        (("rule", "ties"), "random", "unknown selection rule"),
        (("result_access", "result_access"), "includes_other_seasons", "validation results only"),
        (("runs", 0, "log_loss_by_season", "2011-12"), 0.1, "does not follow"),
        (("runs", 0, "parameters", "sigma"), 0.15, "approved grid"),
        (("season_ahead", "2015-16", "scores", 3, "score"), 0.5, "does not follow"),
        (("season_ahead", "2015-16", "scores", 3, "run_id"), "poi-04", "does not follow"),
        (("season_ahead", "2015-16", "grid_position", "sigma"), "x", "does not follow"),
        (("frozen", "run_id"), "poi-99", "does not follow"),
        (("frozen", "meaning"), "expected performance", "does not follow"),
    ],
)
def test_altered_records_are_found_even_with_a_new_hash(store, path, value, message):
    record = read_selection(store, "sel-poi")
    part = record
    for key in path[:-1]:
        part = part[key]
    part[path[-1]] = value
    save_json(selection_path(store, "poisson"), record)
    with pytest.raises(RunStoreError, match=message):
        read_selection(store, "sel-poi")
    assert not verify_selections(store).ok


@pytest.mark.parametrize("key", ["result_access", "walk_forward"])
def test_driver_and_access_are_compared_with_the_runs(store, key):
    record = read_selection(store, "sel-poi")
    if key == "walk_forward":
        record[key]["driver_version"] = "9"
    else:
        record[key]["result_seasons"] = ["2010-11"]
    save_json(selection_path(store, "poisson"), record)
    read_selection(store, "sel-poi")  # nothing in the record itself contradicts it
    assert f"{key} differs from the run record" in verify_selections(store).errors[0]


# --- Tampering with the evidence ---


def forge_score(store, run_id, data, factor=0.9):
    """Lower a run's stored log losses consistently: overall, every season, and the index."""
    path = store / run_id / "run.json"
    stored = load_json(path)
    evaluation = stored["evaluation"]
    for summary in (evaluation["overall"], *evaluation["by_season"].values()):
        summary["log_loss"] *= factor
    save_json(path, stored)
    rebuild_index(store)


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


def forge_forecasts(store, run_id, data):
    """Alter one stored forecast and recalculate the file's hash in the run record.

    P(home) and P(away) are exchanged for a match that was not drawn, so the probability of the
    actual outcome changes. On a draw the scores would stay the same (see test_diagnostics.py).
    """
    path = store / run_id / FORECASTS
    before = pd.read_parquet(path)
    goals = _development_results(data).set_index("match_id").loc[before["match_id"]]
    decisive = (goals["home_goals"] != goals["away_goals"]).to_numpy()
    row = (before["p_home"] - before["p_away"]).abs()[decisive].idxmax()
    after = before.copy()
    after.loc[row, ["p_home", "p_away"]] = before.loc[row, ["p_away", "p_home"]].tolist()
    after.to_parquet(path, index=False)
    stored = load_json(store / run_id / "run.json")
    season = data.matches().set_index("match_id").loc[before.loc[row, "match_id"], "season"]
    recorded = stored["evaluation"]["by_season"][season]["log_loss"]
    assert recorded == pytest.approx(mean_log_loss(before, data, season), abs=1e-12)
    assert abs(mean_log_loss(after, data, season) - recorded) > 1e-3  # far above rounding
    stored["artifacts"]["forecasts"]["sha256"] = sha256(path.read_bytes())
    save_json(store / run_id / "run.json", stored)
    rebuild_index(store)


@pytest.mark.parametrize("forge", [forge_score, forge_forecasts])
def test_an_altered_run_with_new_hashes_cannot_be_used(store, data, forge, monkeypatch):
    forge(store, "poi-02", data)
    assert verify(store).ok  # the altered record is consistent in itself
    with pytest.raises(RunStoreError, match="poi-02: re-scored evaluation differs"):
        build(store, data, "poisson", name="sel-2")
    # Even a selection made without re-scoring is stopped before a season-ahead run, and by
    # `recheck`; `verify` alone, which has no results, cannot see it (D-050).
    (store / "selections" / "sel-poi.json").unlink()
    with monkeypatch.context() as patch:
        patch.setattr(module, "_rescore", lambda *args: None)
        record = build(store, data, "poisson")
    write_selection(record, store)
    scope = record["scope"]["scope_sha256"]
    for check in (
        lambda: module.require_usable_selection(store, "sel-poi", data, scope),
        lambda: recheck_selection(store, "sel-poi", data),
    ):
        with pytest.raises(RunStoreError, match="poi-02: re-scored evaluation differs"):
            check()


def test_an_altered_forecast_file_is_found(store):
    path = store / "dc-05" / FORECASTS
    frame = pd.read_parquet(path)
    frame.loc[0, ["p_home", "p_away"]] = frame.loc[0, ["p_away", "p_home"]].tolist()
    frame.to_parquet(path, index=False)
    assert "dc-05: forecast file does not match" in verify_selections(store).errors[0]


def test_a_selection_with_the_same_schedule_is_no_substitute(store, data):
    # The same runs selected again at another time: same schedule, different record.
    other = build_selection(
        store,
        "sel-other",
        IDS["poisson"],
        data,
        model_id="poisson",
        created_at_utc="2026-12-28T00:00:00+00:00",
    )
    first = read_selection(store, "sel-poi")
    assert schedule_config(other)["schedule"] == schedule_config(first)["schedule"]
    write_selection(other, store)
    with pytest.raises(RunStoreError, match="does not name selection sel-other"):
        check_season_ahead_run(store, other, "ahead-poi")
    save_json(selection_path(store, "poisson"), other | {"selection_id": "sel-poi"})
    assert "ahead-poi: does not name selection sel-poi" in verify_selections(store).errors[0]
    selection_path(store, "poisson").unlink()
    assert verify_selections(store).errors == [
        "ahead-poi: selection 'sel-poi' is missing or did not verify"
    ]


def test_a_run_of_one_family_cannot_name_the_others_selection(store, data):
    record = read_selection(store, "sel-poi")
    model = create_model("dixon-coles-2s-season-ahead", schedule_config(record))
    write_run(run_model(data, model, "crossed-1"), store)
    assert "not a current poisson-season-ahead run" in verify_selections(store).errors[0]


# --- Comparison roles ---


@pytest.fixture(scope="module")
def compared(built):
    """The three planned comparisons, one same-configuration pair and others."""
    _, data, store = built
    pairs = {
        "primary": ("ahead-dc", "ahead-elo"),
        "secondary": ("ahead-poi", "ahead-elo"),
        "context": ("ahead-dc", "ahead-poi"),
        "same_configuration": ("dc-07", "poi-07"),
    }
    return {
        k: build_comparison(store, f"cmp-{i}", a, b, data, **FACTS)
        for i, (k, (a, b)) in enumerate(pairs.items())
    }


def test_roles_follow_from_the_ordered_pair(compared):
    for role, record in compared.items():
        assert record["role"] == role and record["record_format"] == "pla.comparison.record/2"
        assert record["role_meaning"] == comparisons_module.ROLE_MEANINGS[role]
        assert (record["conclusion"] is not None) == (role == "primary")
    statement = compared["primary"]["conclusion"]["statement"]
    assert statement.startswith("on the ten validation seasons, and assuming approximately")
    assert "ahead-dc compared with ahead-elo on log loss" in statement
    assert "mixes rho with tuning" in compared["context"]["role_meaning"]
    assert "rho alone" in compared["same_configuration"]["role_meaning"]


def test_every_other_pair_is_unplanned(built):
    _, data, store = built
    for a, b in (
        ("ahead-elo", "ahead-dc"),  # reversed
        ("poi-07", "dc-07"),  # reversed
        ("dc-07", "poi-08"),  # different configurations
        ("dc-07", "ahead-elo"),  # a fixed run is not the season-ahead procedure
        ("ahead-dc", "elo-03"),
    ):
        record = build_comparison(store, "cmp-x", a, b, data)
        assert record["role"] == "unplanned" and record["conclusion"] is None


def test_the_methods_are_the_accepted_ones(built, compared):
    _, data, store = built
    a, b = (load_run_result(store, r, data) for r in ("ahead-dc", "ahead-elo"))
    paired = compare(a, b)
    expected = comparison_intervals(paired)
    record = compared["primary"]
    assert record["intervals"]["season_t"]["result"] == expected.season_t.to_dict()
    assert record["intervals"]["block_bootstrap"]["result"] == expected.block_bootstrap.to_dict()
    settings = record["intervals"]["block_bootstrap"]["settings"]
    assert (settings["resamples"], settings["seed"], settings["block_weeks"]) == (
        10_000,
        20261226,
        4,
    )
    lags = comparison_autocorrelation(paired)
    assert record["autocorrelation"]["result"] == [v.to_dict() for v in lags]
    assert set(record["metrics"]) == {"log_loss", "rps", "brier", "accuracy"}


def test_version_1_comparisons_keep_their_format(built):
    _, data, store = built
    record = build_comparison(store, "cmp-x", "ahead-elo", "elo-03", data)
    assert record["record_format"] == "pla.comparison.record/1"
    assert "role_meaning" not in record and "parameters" not in record["run_a"]
    assert record["role"] == "context"


def test_the_same_configuration_comparison_refits_nothing(built, monkeypatch):
    _, data, store = built

    def refuse(*args, **kwargs):
        raise AssertionError("a model was fitted")

    monkeypatch.setattr("pla.models.goals.fit_poisson", refuse)
    record = build_comparison(store, "cmp-x", "dc-07", "poi-07", data)
    assert record["run_a"]["parameters"] == record["run_b"]["parameters"] == GRID[7].to_dict()


@pytest.mark.parametrize(
    ("role", "changes", "message"),
    [
        ("same_configuration", {"role": "primary"}, "role does not match"),
        ("context", {"role": "primary"}, "role does not match"),
        ("secondary", {"role": "primary"}, "role does not match"),
        ("primary", {"role_meaning": "proof"}, "unknown role_meaning"),
        ("primary", {"conclusion": None}, "conclusion does not follow"),
        ("primary", {"record_format": "pla.comparison.record/1"}, "keys"),
    ],
)
def test_a_role_cannot_be_supplied(store, compared, role, changes, message):
    record = json.loads(json.dumps(compared[role])) | changes
    path = store / "comparisons" / f"{record['comparison_id']}.json"
    path.parent.mkdir(exist_ok=True)
    save_json(path, record)
    with pytest.raises(RunStoreError, match=message):
        read_comparison(store, record["comparison_id"])


def test_a_goals_comparison_cannot_be_written_in_version_1(store, compared):
    record = json.loads(json.dumps(compared["secondary"]))
    del record["role_meaning"]
    for side in ("run_a", "run_b"):
        del record[side]["parameters"], record[side]["selection"]
    record |= {"record_format": "pla.comparison.record/1", "role": "context"}
    path = store / "comparisons" / "cmp-1.json"
    path.parent.mkdir(exist_ok=True)
    save_json(path, record)
    with pytest.raises(RunStoreError, match="record_format does not match the models"):
        read_comparison(store, "cmp-1")


def test_an_unbound_season_ahead_run_cannot_produce_the_headline(store, data):
    record = read_selection(store, "sel-dc")
    unbound = {"schedule": schedule_config(record)["schedule"]}
    model = create_model("dixon-coles-2s-season-ahead", unbound)
    write_run(run_model(data, model, "unbound-1"), store)
    with pytest.raises(RunStoreError, match="unbound-1: names no selection record"):
        build_comparison(store, "cmp-x", "unbound-1", "ahead-elo", data)


def test_planned_comparisons_need_the_selected_runs_forecasts(store, data):
    record = read_selection(store, "sel-dc")
    chosen = record["season_ahead"]["2020-21"]["run_id"]
    shutil.rmtree(store / chosen / "artifacts")
    with pytest.raises(RunStoreError, match="could not be compared"):
        build_comparison(store, "cmp-x", "ahead-dc", "ahead-elo", data)


def test_saved_comparisons_verify_and_recheck(store, data, compared):
    for record in compared.values():
        write_comparison(record, store)
        assert recheck_comparison(store, record["comparison_id"], data) == record
    assert verify_comparisons(store).ok
    altered = read_comparison(store, "cmp-3")
    altered["run_a"]["parameters"] = altered["run_b"]["parameters"] = GRID[8].to_dict()
    save_json(store / "comparisons" / "cmp-3.json", altered)
    assert "parameters differs from the run record" in verify_comparisons(store).errors[0]


# --- Command line ---


@pytest.fixture
def command(built, store, monkeypatch, capsys):
    monkeypatch.setattr(commands_module, "read_git_state", lambda root: CLEAN)

    def run(*args, processed=True):
        extra = ["--processed-dir", str(built[0])] if processed else []
        code = cli.main([*args, "--experiments-dir", str(store), *extra])
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    return run


def test_the_whole_procedure_on_the_command_line(command, store):
    """Selection, recheck, season-ahead run, comparison and verification, with unreadable
    protected files throughout (see `built`)."""
    code, out, _ = command("runs", "select", "cli-sel", *IDS["poisson"], "--model", "poisson")
    assert code == 0 and "season\thalf_life_days\tsigma\tdelta\trun\tbasis" in out
    assert "2011-12\t365\t0.15\t0.1\tpoi-12\tdefault" in out.replace(
        IDS["poisson"][GRID.index(DEFAULT)], "poi-12"
    )
    assert "tuning score only" in out and "at grid edge: " in out
    assert command("runs", "recheck", "cli-sel", "--selection")[0] == 0
    run = ("run", "--model", "poisson-season-ahead", "--run-id", "cli-ahead")
    assert command(*run, "--selection", "cli-sel")[0] == 0
    assert stored_forecasts(store, "cli-ahead").equals(stored_forecasts(store, "ahead-poi"))
    code, out, _ = command("runs", "compare", "cli-ahead", "ahead-elo", "--save", "cli-cmp")
    assert code == 0 and "Role: secondary" in out and "Conclusion" not in out
    code, out, _ = command("runs", "compare", "ahead-dc", "ahead-elo", "--save", "cli-main")
    assert code == 0 and "Role: primary" in out and "Conclusion: on the ten validation" in out
    assert command("runs", "recheck", "cli-main")[0] == 0
    code, out, _ = command("runs", "verify", processed=False)
    assert code == 0 and out.strip() == "OK"


@EACH_FAMILY
def test_a_season_ahead_run_needs_a_verified_selection(command, store, data, model_id, tmp_path):
    def attempt(*args):
        before = run_ids(store)
        code, _, err = command(
            "run", "--model", f"{model_id}-season-ahead", "--run-id", "x-1", *args
        )
        assert code == 1 and run_ids(store) == before
        return err

    name, other = SELECTIONS[model_id], SELECTIONS[GOALS[model_id == "poisson"]]
    assert "needs --selection" in attempt()
    config = tmp_path / "config.json"
    record = read_selection(store, name)
    for hand_written in (
        schedule_config(record),
        {"schedule": schedule_config(record)["schedule"]},
    ):
        config.write_text(json.dumps(hand_written), "utf-8")
        assert "needs --selection" in attempt("--config", str(config))
    assert "record is missing" in attempt("--selection", "sel-none")
    assert "belongs to" in attempt("--selection", other)
    assert "belongs to elo-season-ahead" in attempt("--selection", "sel-elo")
    assert "different data snapshot or scope" in attempt(
        "--selection", name, "--seasons", "2011-12:2012-13"
    )
    forge_score(store, IDS[model_id][2], data)
    assert "record_sha256 differs from the run record" in attempt("--selection", name)
    save_json(
        store / "selections" / f"{name}.json", record | {"content_sha256": "0" * 64}, rehash=False
    )
    assert "content_sha256 does not match" in attempt("--selection", name)


def test_over_under_from_a_season_ahead_source(command, store, data):
    """The 1X2 selection fixes the schedule; the over/under run is bound to it (D-064)."""
    new = ("over-under", "run", "--model", "ou25-dixon-coles-2s-season-ahead")
    before = file_hashes(store)
    assert "belongs to" in command(*new, "--run-id", "ou25-x", "--selection", "sel-poi")[2]
    assert command(*new, "--run-id", "ou25-ahead", "--selection", "sel-dc")[0] == 0
    after = file_hashes(store)
    assert {k: after[k] for k in before} == before  # no 1X2 record or index changed
    assert command("over-under", "recheck", "ou25-ahead")[0] == 0
    assert command("runs", "verify", processed=False)[0] == 0
    # Another record with the same schedule is no substitute here either.
    other = build_selection(store, "sel-dc", IDS["dixon-coles-2s"], data, model_id="dixon-coles-2s")
    save_json(selection_path(store, "dixon-coles-2s"), other)
    assert (
        "ou25-ahead: does not use the schedule and content hash"
        in command("runs", "verify", processed=False)[2]
    )


def test_command_line_refusals(command, store, monkeypatch):
    assert (
        "no other model accepts it"
        in command("run", "--model", "poisson", "--run-id", "x-1", "--selection", "sel-poi")[2]
    )
    assert "for over/under runs" in command("run", "--model", "poisson", "--run-id", "ou25-x")[2]
    code, _, err = command("runs", "select", "x-1", *IDS["poisson"])  # the default is Elo
    assert code == 1 and "not an 'elo' run" in err
    dirty = GitState(commit=COMMIT, dirty=True, changed_paths=("src/x.py",))
    monkeypatch.setattr(commands_module, "read_git_state", lambda root: dirty)
    code, _, err = command("runs", "select", "x-1", *IDS["poisson"], "--model", "poisson")
    assert code == 1 and "uncommitted source changes" in err
    assert selection_ids(store) == sorted(SELECTIONS.values())


def test_nothing_above_changed_an_earlier_record(built):
    """The shared store is only read by these tests; every record still verifies."""
    _, data, store = built
    before = file_hashes(store)
    assert verify_selections(store).ok and verify(store).ok
    recheck_selection(store, "sel-dc", data)
    assert file_hashes(store) == before
