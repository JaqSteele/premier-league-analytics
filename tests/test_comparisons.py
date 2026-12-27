"""Saved comparison records (D-043). Synthetic data only."""

import copy
import hashlib
import json
import os
import shutil
import subprocess
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from league_helpers import PROTECTED_SEASONS, write_processed_league

import pla.evaluation
import pla.evaluation.data
from pla import cli, paths
from pla.evaluation import (
    VALIDATION_SEASONS,
    LagAutocorrelation,
    build_scope,
    canonical_json,
    forecast_content_sha256,
    run_walk_forward,
    season_t_interval,
    validate_forecast_table,
)
from pla.evaluation.uncertainty import CONDITION
from pla.experiments import (
    GitState,
    RunStoreError,
    VerifyReport,
    build_comparison,
    check_run_id,
    comparison_ids,
    load_validation_data,
    read_comparison,
    rebuild_index,
    recheck_comparison,
    run_ids,
    verify,
    verify_comparisons,
    write_comparison,
    write_run,
)
from pla.experiments import commands as commands_module
from pla.experiments import comparisons as comparisons_module
from pla.experiments.comparisons import content_sha256
from pla.models import BaseRateForecaster, UniformForecaster

CREATED = "2026-12-26T00:00:00+00:00"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
CLEAN = GitState(commit=COMMIT, dirty=False, changed_paths=())


class StandIn:
    """Not Elo: fixed probabilities under the headline model's name, to exercise its role."""

    model_id, model_version = "elo-season-ahead", "0"

    def __init__(self, probs):
        self.probs = probs

    def config(self):
        return {"stand_in": True}

    def predict(self, history, targets):
        return np.tile(self.probs, (len(targets), 1))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Processed tables, their data, and a store with four runs over the ten seasons."""
    root = tmp_path_factory.mktemp("comparisons")
    processed = write_processed_league(root / "processed")
    data = load_validation_data(processed)
    scope = build_scope(data, list(VALIDATION_SEASONS))
    store = root / "experiments"
    for model, run_id in (
        (UniformForecaster(), "uniform-1"),
        (BaseRateForecaster(), "base-1"),
        (StandIn((0.5, 0.25, 0.25)), "headline-1"),
        (StandIn((0.0, 0.5, 0.5)), "infinite-1"),
    ):
        write_run(
            run_walk_forward(model, data, scope, run_id=run_id, created_at_utc=CREATED), store
        )
    part = build_scope(data, ["2011-12"])
    write_run(run_walk_forward(UniformForecaster(), data, part, run_id="partial-1"), store)
    write_comparison(build(store, data, "headline-vs-base", "headline-1", "base-1"), store)
    return processed, data, store


def build(store, data, name, a, b):
    return build_comparison(
        store, name, a, b, data, git_commit=COMMIT, git_dirty=False, created_at_utc=CREATED
    )


@pytest.fixture
def store(built, tmp_path):
    """A private copy of the store, safe to alter."""
    return shutil.copytree(built[2], tmp_path / "experiments")


@pytest.fixture
def data(built):
    return built[1]


def save(store, record, *, rehash=True, name="headline-vs-base"):
    if rehash:
        record["content_sha256"] = content_sha256(record)
    path = store / "comparisons" / f"{name}.json"
    path.write_bytes((canonical_json(record) + "\n").encode("utf-8"))


# --- Contents ---


def test_record_contents(store, data):
    record = read_comparison(store, "headline-vs-base")
    assert record["record_format"] == "pla.comparison.record/1"
    assert record["role"] == "primary" and record["difference"] == "run_a - run_b"
    assert record["scope"]["seasons"] == list(VALIDATION_SEASONS)
    assert record["scope"]["matches_by_season"] == dict.fromkeys(VALIDATION_SEASONS, 30)
    assert record["data_snapshot_sha256"] == data.snapshot_sha256
    assert {m: v["role"] for m, v in record["metrics"].items()} == {
        "log_loss": "selection",
        "rps": "diagnostic",
        "brier": "diagnostic",
        "accuracy": "diagnostic",
    }
    log_loss, intervals = record["metrics"]["log_loss"], record["intervals"]
    assert intervals["season_t"]["result"] == season_t_interval(log_loss["by_season"]).to_dict()
    assert intervals["season_t"]["settings"]["role"] == "primary"
    settings = intervals["block_bootstrap"]["settings"]
    assert settings["role"] == "sensitivity"
    assert (settings["block_weeks"], settings["resamples"], settings["seed"]) == (
        4,
        10000,
        20261226,
    )
    # Seasons have equal match counts here, so all three point estimates agree.
    for result in (intervals["season_t"]["result"], intervals["block_bootstrap"]["result"]):
        assert result["estimate"] == pytest.approx(log_loss["mean_difference"], abs=1e-12)
    assert record["conclusion"]["statement"].startswith(CONDITION)
    assert record["conclusion"]["result"] in ("better", "worse", "not resolved")
    text = json.dumps(record)
    assert not any(w in text for w in ("home_goals", "away_goals", "p_home", "outcome", "2021-22"))


def test_only_the_primary_comparison_has_a_conclusion(store, data):
    assert build(store, data, "cmp-1", "headline-1", "uniform-1")["role"] == "secondary"
    for a, b in (("headline-1", "uniform-1"), ("base-1", "uniform-1"), ("base-1", "headline-1")):
        record = build(store, data, "cmp-1", a, b)
        assert record["role"] != "primary" and record["conclusion"] is None
        assert record["intervals"]["status"] == "available"


def test_autocorrelation_is_recorded_but_influences_nothing(store, data, monkeypatch):
    record = read_comparison(store, "headline-vs-base")
    result = record["autocorrelation"]["result"]
    assert [v["lag"] for v in result] == list(range(1, 9))
    assert record["autocorrelation"]["settings"]["role"].startswith("descriptive only")
    # Replace the diagnostic by an extreme one: every other part of the record stays the same.
    extreme = tuple(LagAutocorrelation(v["lag"], v["pairs"], 1.0) for v in result)
    monkeypatch.setattr(comparisons_module, "comparison_autocorrelation", lambda c: extreme)
    other = build(store, data, "headline-vs-base", "headline-1", "base-1")
    assert other["autocorrelation"]["result"][0]["value"] == 1.0
    ignored = ("autocorrelation", "content_sha256")
    assert {k: v for k, v in other.items() if k not in ignored} == {
        k: v for k, v in record.items() if k not in ignored
    }


def test_infinite_log_loss_is_recorded_as_not_comparable(store, data):
    record = build(store, data, "cmp-1", "infinite-1", "base-1")
    log_loss = record["metrics"]["log_loss"]
    assert log_loss["status"] == "not_comparable" and log_loss["mean_difference"] is None
    assert log_loss["infinite_counts"]["infinite-1"] > 0
    assert record["intervals"]["status"] == "not_comparable"
    assert record["intervals"]["season_t"]["result"] is None
    assert record["intervals"]["block_bootstrap"]["result"] is None
    assert record["autocorrelation"]["result"] is None
    assert record["conclusion"]["result"] == "not comparable"
    assert record["metrics"]["rps"]["status"] == "comparable"
    write_comparison(record, store)
    assert verify_comparisons(store).ok
    recheck_comparison(store, "cmp-1", data)


def test_records_are_reproducible(store, data):
    again = build(store, data, "headline-vs-base", "headline-1", "base-1")
    assert again == read_comparison(store, "headline-vs-base")
    assert recheck_comparison(store, "headline-vs-base", data) == again


# --- Writing ---


def test_ids_are_never_reused_and_nothing_is_left_behind(store, data):
    before = (store / "comparisons" / "headline-vs-base.json").read_bytes()
    other = build(store, data, "headline-vs-base", "base-1", "uniform-1")
    with pytest.raises(RunStoreError, match="already exists"):
        write_comparison(other, store)
    assert (store / "comparisons" / "headline-vs-base.json").read_bytes() == before
    assert not [p for p in store.rglob("*") if p.name.startswith(".tmp-")]


def test_invalid_records_are_not_written(store, data):
    record = build(store, data, "cmp-1", "base-1", "uniform-1")
    record["role"] = "primary"
    with pytest.raises(RunStoreError):
        write_comparison(record, store)
    with pytest.raises(RunStoreError, match="invalid run id"):
        write_comparison({}, store)
    assert comparison_ids(store) == ["headline-vs-base"]


def test_partial_scope_same_run_and_bad_ids_are_refused(store, data):
    with pytest.raises(RunStoreError, match="every match of the ten"):
        build(store, data, "cmp-1", "partial-1", "base-1")
    with pytest.raises(ValueError, match="both results are from run"):
        build(store, data, "cmp-1", "base-1", "base-1")
    with pytest.raises(RunStoreError, match="invalid run id"):
        build(store, data, "../cmp", "base-1", "uniform-1")
    with pytest.raises(RunStoreError, match="record is missing"):
        read_comparison(store, "cmp-none")


def test_comparisons_are_kept_apart_from_runs(store):
    assert "comparisons" not in run_ids(store) and len(run_ids(store)) == 5
    assert verify(store).ok and not verify(store).warnings
    with pytest.raises(RunStoreError, match="reserved for saved comparisons"):
        check_run_id("comparisons")


# --- Compatibility with the run store ---


def tree(directory):
    return {
        p.relative_to(directory).as_posix(): p.read_bytes()
        for p in directory.rglob("*")
        if p.is_file()
    }


def test_comparisons_do_not_affect_runs_or_their_index(store, data):
    without = store.parent / "without"
    shutil.copytree(store, without, ignore=shutil.ignore_patterns("comparisons"))
    assert run_ids(store) == run_ids(without)
    index = (store / "index.csv").read_bytes()
    rebuild_index(store)
    rebuild_index(without)
    assert (store / "index.csv").read_bytes() == (without / "index.csv").read_bytes() == index
    before = tree(store / "comparisons")
    scope = build_scope(data, ["2012-13"])
    run = run_walk_forward(UniformForecaster(), data, scope, run_id="later-1")
    write_run(run, store)
    assert "later-1" in run_ids(store) and verify(store).ok and verify_comparisons(store).ok
    assert tree(store / "comparisons") == before


def test_saving_a_comparison_changes_only_its_own_file(store, data):
    before = tree(store)
    write_comparison(build(store, data, "cmp-1", "base-1", "uniform-1"), store)
    after = tree(store)
    assert set(after) - set(before) == {"comparisons/cmp-1.json"}
    assert {k: after[k] for k in before} == before


def test_runs_and_comparisons_may_share_a_name(store, data):
    # Different files and separate id lists, so neither can hide or replace the other.
    record = build(store, data, "base-1", "base-1", "uniform-1")
    write_comparison(record, store)
    assert "base-1" in run_ids(store) and "base-1" in comparison_ids(store)
    assert verify(store).ok and verify_comparisons(store).ok
    assert read_comparison(store, "base-1")["run_a"]["run_id"] == "base-1"


@pytest.mark.parametrize("failing", ["write", "rename"])
def test_a_failed_save_leaves_the_store_unchanged(store, data, monkeypatch, failing):
    record = build(store, data, "cmp-1", "base-1", "uniform-1")
    before = tree(store)

    def broken(*args, **kwargs):
        raise OSError("disk full")

    if failing == "write":
        monkeypatch.setattr(Path, "write_bytes", broken)
    else:
        monkeypatch.setattr(os, "rename", broken)
    with pytest.raises(OSError, match="disk full"):
        write_comparison(record, store)
    monkeypatch.undo()
    assert tree(store) == before
    write_comparison(record, store)  # the id is still free


def test_an_interrupted_save_is_reported_and_ignored_by_git(store):
    left = ".tmp-cmp-1-0123456789abcdef0123456789abcdef"
    (store / left).write_bytes(b"{")
    assert verify(store).ok and left in verify(store).warnings[0]
    assert comparison_ids(store) == ["headline-vs-base"] and verify_comparisons(store).ok
    command = ["git", "check-ignore", "-q", f"experiments/{left}"]
    assert subprocess.run(command, cwd=paths.REPO_ROOT, check=False).returncode == 0
    command[-1] = "experiments/comparisons/cmp-1.json"
    assert subprocess.run(command, cwd=paths.REPO_ROOT, check=False).returncode == 1


def test_a_file_in_place_of_the_directory_is_reported(store):
    shutil.rmtree(store / "comparisons")
    assert verify_comparisons(store).ok and comparison_ids(store) == []
    (store / "comparisons").write_bytes(b"x")
    assert verify_comparisons(store).errors == ["comparisons: must be a directory"]


def test_saving_and_rechecking_never_need_protected_results(built, store, monkeypatch, tmp_path):
    processed = shutil.copytree(built[0], tmp_path / "processed")
    (processed / "match_result.parquet").unlink()
    for season in PROTECTED_SEASONS:
        (processed / "match_result_by_season" / f"{season}.parquet").write_bytes(b"unreadable")

    def forbidden(*args, **kwargs):
        raise AssertionError("the full loader must not be used")

    monkeypatch.setattr(pla.evaluation, "load_development_data", forbidden)
    monkeypatch.setattr(pla.evaluation.data, "load_development_data", forbidden)
    monkeypatch.setattr(commands_module, "read_git_state", lambda root: CLEAN)
    common = ["--processed-dir", str(processed), "--experiments-dir", str(store)]
    assert cli.main(["runs", "compare", "base-1", "uniform-1", "--save", "cmp-1", *common]) == 0
    assert cli.main(["runs", "recheck", "cmp-1", *common]) == 0


# --- Tampering ---


def set_in(record, path, value):
    *parents, last = path
    for key in parents:
        record = record[key]
    record[last] = value


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("intervals", "season_t", "result", "lower"), -9.0),
        (("intervals", "season_t", "settings", "critical_value"), 1.96),
        (("intervals", "block_bootstrap", "settings", "seed"), 1),
        (("intervals", "block_bootstrap", "result", "estimate"), 0.5),
        (("intervals", "block_bootstrap", "result", "lower"), 9.0),
        (("intervals", "block_bootstrap", "result", "upper"), None),
        (("intervals", "block_bootstrap"), None),
        (("conclusion", "result"), "certain"),
        (("conclusion", "statement"), "A wins"),
        (("conclusion",), None),
        (("role",), "secondary"),
        (("difference",), "run_b - run_a"),
        (("metrics", "log_loss", "role"), "diagnostic"),
        (("metrics", "log_loss", "by_season", "2015-16"), 0.25),
        (("metrics", "log_loss", "status"), "not_comparable"),
        (("metrics", "rps", "mean_difference"), 0.25),
        (("metrics", "rps", "by_season"), {}),
        (("metrics", "brier", "infinite_counts"), {"headline-1": 1}),
        (("scope", "n_matches"), 299),
        (("scope", "seasons"), ["2011-12"]),
        (("run_a", "record_sha256"), "x"),
        (("run_a", "git_dirty"), 1),
        (("run_a", "run_id"), "base-1"),
        (("git_commit",), "abc"),
        (("created_at_utc",), "2026-12-26T00:00:00"),
        (("environment",), {}),
        (("metrics_version",), "2"),
        (("extra",), 1),
        (("autocorrelation", "settings", "lags"), [1]),
        (("autocorrelation", "result"), None),
        (("autocorrelation", "result", 0, "value"), 1.5),
        (("autocorrelation", "result", 0, "pairs"), 0),
        (("record_format",), "other"),
        (("comparison_id",), "other-id"),
    ],
    ids=lambda v: "-".join(map(str, v)) if isinstance(v, tuple) else None,
)
def test_altered_fields_are_found_even_with_a_new_hash(store, path, value):
    record = read_comparison(store, "headline-vs-base")
    set_in(record, path, value)
    save(store, record)
    with pytest.raises(RunStoreError, match="comparison headline-vs-base"):
        read_comparison(store, "headline-vs-base")
    assert not verify_comparisons(store).ok


def test_any_change_without_a_new_hash_is_found(store):
    record = read_comparison(store, "headline-vs-base")
    record["environment"]["numpy_version"] = "0"
    save(store, record, rehash=False)
    with pytest.raises(RunStoreError, match="content_sha256 does not match"):
        read_comparison(store, "headline-vs-base")


def test_a_consistent_forgery_is_found_from_the_run_records(store, data):
    # Swap the season differences of two seasons, then recalculate everything that follows.
    record = read_comparison(store, "headline-vs-base")
    seasons = record["metrics"]["log_loss"]["by_season"]
    seasons["2011-12"], seasons["2012-13"] = seasons["2012-13"], seasons["2011-12"]
    save(store, record)
    read_comparison(store, "headline-vs-base")  # nothing in the record itself is inconsistent
    report = verify_comparisons(store)
    assert "do not follow from the run records" in report.errors[0]


def test_altered_bootstrap_limits_are_found_by_rechecking(store, data):
    record = read_comparison(store, "headline-vs-base")
    record["intervals"]["block_bootstrap"]["result"]["lower"] -= 1e-6
    save(store, record)
    assert verify_comparisons(store).ok  # documented limit: needs the forecasts
    with pytest.raises(RunStoreError, match="block_bootstrap.result.lower"):
        recheck_comparison(store, "headline-vs-base", data)


@pytest.mark.parametrize("key", ["record_sha256", "forecasts_sha256", "config_sha256"])
def test_run_identity_must_match_the_run_record(store, key):
    record = read_comparison(store, "headline-vs-base")
    record["run_b"][key] = "0" * 64
    save(store, record)
    assert f"{key} differs from the run record" in verify_comparisons(store).errors[0]


def test_forecast_content_hash_is_checked_by_rechecking(store, data):
    record = read_comparison(store, "headline-vs-base")
    record["run_b"]["forecast_content_sha256"] = "0" * 64
    save(store, record)
    with pytest.raises(RunStoreError, match="run_b.forecast_content_sha256"):
        recheck_comparison(store, "headline-vs-base", data)


def test_missing_or_altered_runs_are_found(store, data):
    forecasts = store / "base-1" / "artifacts" / "forecasts.parquet"
    forecasts.write_bytes(forecasts.read_bytes() + b"x")
    with pytest.raises(RunStoreError, match="does not match its recorded hash"):
        recheck_comparison(store, "headline-vs-base", data)
    shutil.rmtree(store / "base-1")
    assert "run.json is missing" in verify_comparisons(store).errors[0]


@pytest.mark.parametrize("text", [b"{", b"[]\n", b"{}\n", b"\xff", b'{"a": NaN}\n'])
def test_unreadable_records_are_reported_not_raised(store, text):
    (store / "comparisons" / "headline-vs-base.json").write_bytes(text)
    assert len(verify_comparisons(store).errors) == 1


def test_non_canonical_and_unexpected_files_are_reported(store):
    path = store / "comparisons" / "headline-vs-base.json"
    path.write_bytes(json.dumps(json.loads(path.read_bytes()), indent=1).encode("utf-8"))
    (store / "comparisons" / "notes.txt").write_bytes(b"x")
    errors = verify_comparisons(store).errors
    assert "notes.txt: unexpected entry" in errors[0] and "not in canonical form" in errors[1]


# --- Forecast content hash (D-045) ---


def test_forecast_content_hash_ignores_the_run_id_and_row_order(store):
    frame = pd.read_parquet(store / "base-1" / "artifacts" / "forecasts.parquet")
    expected = forecast_content_sha256(validate_forecast_table(frame))
    renamed = frame.assign(run_id="other-1").iloc[::-1].reset_index(drop=True)
    assert forecast_content_sha256(validate_forecast_table(renamed)) == expected
    changed = frame.copy()
    changed.loc[0, "p_home"] = np.nextafter(changed.loc[0, "p_home"], 1)
    assert forecast_content_sha256(validate_forecast_table(changed)) != expected
    with pytest.raises(TypeError, match="ForecastTable"):
        forecast_content_sha256(frame)


FORECAST = {
    "run_id": ["any-run"] * 2,
    "match_id": ["m_b", "m_a"],
    "p_home": [0.5, 1 / 3],
    "p_draw": [0.25, 1 / 3],
    "p_away": [0.25, 1 / 3],
    "information_cutoff_date": [date(2015, 8, 7), date(2015, 8, 8)],
}


def content_hash(**changes):
    return forecast_content_sha256(validate_forecast_table(pd.DataFrame(FORECAST | changes)))


def test_forecast_content_hash_reference():
    # The canonical text, written out by hand.
    text = (
        "pla.forecast.content/1\n"
        "match_id\tp_home\tp_draw\tp_away\tinformation_cutoff_date\n"
        "m_a\t0.3333333333333333\t0.3333333333333333\t0.3333333333333333\t2015-08-08\n"
        "m_b\t0.5\t0.25\t0.25\t2015-08-07\n"
    )
    expected = hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert content_hash() == expected
    assert content_hash(run_id=["another-run"] * 2) == expected


@pytest.mark.parametrize(
    "changes",
    [
        {"match_id": ["m_b", "m_c"]},
        {"p_home": [0.25, 1 / 3], "p_draw": [0.5, 1 / 3]},
        {"p_draw": [0.2, 1 / 3], "p_away": [0.3, 1 / 3]},
        {"p_away": [np.nextafter(0.25, 1), 1 / 3]},
        {"information_cutoff_date": [date(2015, 8, 6), date(2015, 8, 8)]},
    ],
    ids=["match", "home-draw", "draw-away", "last-digit", "cutoff"],
)
def test_forecast_content_hash_changes_with_the_forecasts(changes):
    assert content_hash(**changes) != content_hash()


# --- Command line ---


@pytest.fixture
def run_cli(built, store, monkeypatch):
    monkeypatch.setattr(commands_module, "read_git_state", lambda root: CLEAN)

    def run(*args, processed=True):
        extra = ["--processed-dir", str(built[0])] if processed else []
        return cli.main(["runs", *args, "--experiments-dir", str(store), *extra])

    return run


def test_compare_save_recheck_and_verify(run_cli, store, capsys, monkeypatch):
    assert run_cli("compare", "headline-1", "base-1", "--save", "saved-1") == 0
    out = capsys.readouterr().out
    assert "lags 1 to 8 (description only)" in out
    assert "season t (primary)" in out and "bootstrap (sensitivity, seasons fixed)" in out
    assert f"Conclusion: {CONDITION}" in out and "Role: primary" in out
    assert read_comparison(store, "saved-1")["git_commit"] == COMMIT
    assert run_cli("recheck", "saved-1") == 0
    assert "every recalculated value agrees" in capsys.readouterr().out
    # The stand-in is not a real season-ahead run, and `verify` says so (D-045). That is its only
    # complaint; the rest of this test looks at the comparison checks alone.
    assert run_cli("verify", processed=False) == 1
    errors = [e for e in capsys.readouterr().err.splitlines() if e]
    assert errors == [
        f"error: {run}: names no selection record" for run in ("headline-1", "infinite-1")
    ]
    monkeypatch.setattr(commands_module, "verify_selections", lambda directory: VerifyReport())
    assert run_cli("verify", processed=False) == 0
    record = read_comparison(store, "saved-1")
    record["run_a"]["model_version"] = "9"
    save(store, record, name="saved-1")
    assert run_cli("verify", processed=False) == 1
    assert "model_version differs from the run record" in capsys.readouterr().err


def test_compare_without_save_writes_nothing(run_cli, store, capsys):
    assert run_cli("compare", "base-1", "uniform-1") == 0
    out = capsys.readouterr().out
    assert "log-loss 95% intervals" in out and "Conclusion" not in out
    assert run_cli("compare", "infinite-1", "base-1") == 0
    assert "log-loss intervals: not comparable" in capsys.readouterr().out
    assert comparison_ids(store) == ["headline-vs-base"]


def test_saving_needs_a_clean_tree_and_a_valid_new_id(run_cli, store, capsys, monkeypatch):
    for bad in ("", "../x", "headline-vs-base"):
        assert run_cli("compare", "base-1", "uniform-1", "--save", bad) == 1
    dirty = GitState(commit=COMMIT, dirty=True, changed_paths=("src/x.py",))
    monkeypatch.setattr(commands_module, "read_git_state", lambda root: dirty)
    assert run_cli("compare", "base-1", "uniform-1", "--save", "saved-1") == 1
    assert "uncommitted source changes (src/x.py)" in capsys.readouterr().err
    assert comparison_ids(store) == ["headline-vs-base"]


def test_records_are_plain_data(store):
    record = read_comparison(store, "headline-vs-base")
    assert json.loads(canonical_json(copy.deepcopy(record))) == record
