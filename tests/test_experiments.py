"""Run records, index, verification, re-scoring and git state (D-035). Synthetic data only."""

import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest
from league_helpers import VALIDATION, league

from pla.evaluation import build_scope, compare, development_data_from_frames, run_walk_forward
from pla.evaluation.provenance import encode_record_value
from pla.experiments import (
    INDEX_COLUMNS,
    GitStateError,
    RunStoreError,
    load_run_result,
    read_git_state,
    read_index,
    read_record,
    rebuild_index,
    verify,
    write_run,
)
from pla.experiments import store as store_module
from pla.models import BaseRateForecaster, UniformForecaster

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def data():
    matches, results, _ = league()
    return development_data_from_frames(matches, results)


@pytest.fixture(scope="module")
def scope(data):
    return build_scope(data, list(VALIDATION))


def make_run(data, scope, model=None, run_id="run-a", created="2026-12-08T00:00:00+00:00"):
    return run_walk_forward(
        model or BaseRateForecaster(), data, scope, run_id=run_id, created_at_utc=created
    )


@pytest.fixture
def store(tmp_path, data, scope):
    directory = tmp_path / "experiments"
    write_run(
        make_run(data, scope, UniformForecaster(), "uniform-1", "2026-12-08T00:00:01+00:00"),
        directory,
    )
    write_run(make_run(data, scope, BaseRateForecaster(), "base-rate-1"), directory)
    return directory


# --- Writing ---


def test_written_run_layout_and_record(store, data, scope):
    run_dir = store / "base-rate-1"
    text = (run_dir / "run.json").read_text(encoding="utf-8")
    record = json.loads(text)
    assert text.endswith("\n") and text.count("\n") == 1  # canonical JSON, one line
    assert record["record_format"] == "pla.experiment.run/1"
    assert record["run_id"] == "base-rate-1"
    assert record["walk_forward"]["cutoff_rule"] == "match_date_minus_1_day"
    assert record["evaluation"]["scope"]["seasons"] == list(VALIDATION)
    assert record["evaluation"]["manifest"]["model_id"] == "base-rate"
    assert record["artifacts"]["forecasts"]["rows"] == len(scope.match_ids)
    forecasts = pd.read_parquet(run_dir / "artifacts" / "forecasts.parquet")
    assert list(forecasts.columns) == [
        "run_id",
        "match_id",
        "p_home",
        "p_draw",
        "p_away",
        "information_cutoff_date",
    ]


def test_records_contain_no_scores_or_per_match_rows(store):
    text = (store / "base-rate-1" / "run.json").read_text(encoding="utf-8")
    for forbidden in ("home_goals", "away_goals", "outcome", "per_match", "p_home"):
        assert forbidden not in text
    forecasts = pd.read_parquet(store / "base-rate-1" / "artifacts" / "forecasts.parquet")
    assert not {"home_goals", "away_goals", "outcome"} & set(forecasts.columns)


def test_index_is_rebuilt_from_records_in_creation_order(store):
    rows = read_index(store)
    assert [r["run_id"] for r in rows] == ["base-rate-1", "uniform-1"]
    assert list(rows[0]) == list(INDEX_COLUMNS)
    assert rows[1]["model_id"] == "uniform" and rows[1]["git_dirty"] == ""
    before = (store / "index.csv").read_bytes()
    rebuild_index(store)
    assert (store / "index.csv").read_bytes() == before


def test_duplicate_run_id_is_refused_and_existing_run_untouched(store, data, scope):
    before = (store / "base-rate-1" / "run.json").read_bytes()
    with pytest.raises(RunStoreError, match="already exists"):
        write_run(make_run(data, scope, UniformForecaster(), "base-rate-1"), store)
    assert (store / "base-rate-1" / "run.json").read_bytes() == before


def test_failed_write_leaves_nothing_behind(store, data, scope, monkeypatch):
    index_before = (store / "index.csv").read_bytes()

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", broken)
    with pytest.raises(OSError, match="disk full"):
        write_run(make_run(data, scope, run_id="run-z"), store)
    assert not (store / "run-z").exists()
    assert not [p for p in store.iterdir() if p.name.startswith(".tmp-")]
    assert (store / "index.csv").read_bytes() == index_before


def test_writing_into_a_store_with_a_corrupt_record_is_refused(store, data, scope):
    (store / "uniform-1" / "run.json").write_text("{", encoding="utf-8")
    with pytest.raises(RunStoreError, match="not valid JSON"):
        write_run(make_run(data, scope, run_id="run-z"), store)
    assert not (store / "run-z").exists()


# --- Verification ---


def test_clean_store_verifies(store):
    report = verify(store)
    assert report.ok and report.errors == [] and report.warnings == []


def edit_record(store, run_id, change):
    path = store / run_id / "run.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    change(record)
    path.write_bytes((store_module.canonical_json(record) + "\n").encode("utf-8"))


@pytest.mark.parametrize(
    ("corrupt", "message"),
    [
        (lambda p: p.write_text('{"a": 1', encoding="utf-8"), "not valid JSON"),
        (lambda p: p.write_text("", encoding="utf-8"), "not valid JSON"),
        (
            lambda p: p.write_text(
                json.dumps(json.loads(p.read_text(encoding="utf-8")), indent=2), encoding="utf-8"
            ),
            "canonical form",
        ),
        (lambda p: p.unlink(), "run.json is missing"),
    ],
)
def test_corrupted_records_are_reported(store, corrupt, message):
    corrupt(store / "uniform-1" / "run.json")
    report = verify(store)
    assert not report.ok
    assert any(message in e for e in report.errors)
    with pytest.raises(RunStoreError):
        rebuild_index(store)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r["evaluation"]["scope"].update(n_matches=1), "does not match the scope"),
        (lambda r: r["evaluation"]["manifest"].update(config_sha256="0" * 64), "invalid manifest"),
        (lambda r: r["evaluation"]["scope"].update(seasons=["2021-22"]), "validation seasons"),
        (lambda r: r.update(run_id="other-run"), "record run_id"),
        (lambda r: r["artifacts"]["forecasts"].update(path="../x.parquet"), "forecast path"),
    ],
)
def test_inconsistent_records_are_reported(store, change, message):
    edit_record(store, "uniform-1", change)
    report = verify(store)
    assert any(message in e for e in report.errors), report.errors


def test_edited_metrics_break_the_index(store):
    edit_record(store, "uniform-1", lambda r: r["evaluation"]["overall"].update(rps=0.0))
    report = verify(store)
    assert report.errors == ["index.csv does not match the run records"]


def test_index_drift_and_missing_index_are_reported(store):
    (store / "index.csv").write_text("run_id\n", encoding="utf-8")
    assert verify(store).errors == ["index.csv does not match the run records"]
    (store / "index.csv").unlink()
    assert verify(store).errors == ["index.csv is missing"]


def test_forecast_file_problems(store):
    path = store / "uniform-1" / "artifacts" / "forecasts.parquet"
    path.write_bytes(path.read_bytes() + b"x")
    assert any("recorded hash" in e for e in verify(store).errors)
    path.unlink()
    report = verify(store)
    assert report.ok and any("not available locally" in w for w in report.warnings)


def test_leftover_temporary_directory_is_a_warning(store):
    (store / ".tmp-run-x-123").mkdir()
    report = verify(store)
    assert report.ok and any("interrupted write" in w for w in report.warnings)


def test_forecast_files_are_ignored_by_git():
    for path in (
        "experiments/run-a/artifacts/forecasts.parquet",
        "experiments/.tmp-run-a-1/run.json",
    ):
        ignored = subprocess.run(
            ["git", "check-ignore", "--no-index", "-q", path], cwd=REPO_ROOT, check=False
        )
        assert ignored.returncode == 0, path
    for path in ("experiments/run-a/run.json", "experiments/index.csv"):
        ignored = subprocess.run(
            ["git", "check-ignore", "--no-index", "-q", path], cwd=REPO_ROOT, check=False
        )
        assert ignored.returncode == 1, path


def test_records_are_stored_byte_for_byte_by_git():
    # core.autocrlf would otherwise rewrite line endings on checkout and break canonical form.
    for path in ("experiments/run-a/run.json", "experiments/index.csv"):
        attr = subprocess.run(
            ["git", "check-attr", "text", "--", path],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert attr.stdout.strip().endswith("text: unset"), attr.stdout


# --- Re-scoring and comparing stored runs ---


def test_stored_runs_rescore_and_compare(store, data):
    a = load_run_result(store, "base-rate-1", data)
    b = load_run_result(store, "uniform-1", data)
    assert (
        encode_record_value(a.overall) == read_record(store, "base-rate-1")["evaluation"]["overall"]
    )
    comparison = compare(a, b)
    assert comparison.metric("log_loss").status == "comparable"


def test_rescoring_refuses_changed_data(store):
    matches, results, _ = league(seed=1)
    other = development_data_from_frames(matches, results)
    with pytest.raises(RunStoreError, match="development data has changed"):
        load_run_result(store, "uniform-1", other)


def test_rescoring_needs_the_local_forecast_file(store, data):
    (store / "uniform-1" / "artifacts" / "forecasts.parquet").unlink()
    with pytest.raises(RunStoreError, match="not available locally"):
        load_run_result(store, "uniform-1", data)


# --- Git state ---


def git(repo, *args):
    subprocess.run(
        ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args],
        cwd=repo,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / "code.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "experiments").mkdir()
    (repo / "experiments" / "README.md").write_text("runs\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "initial")
    return repo


def test_clean_repository(repo):
    state = read_git_state(repo)
    assert len(state.commit) == 40 and state.dirty is False and state.changed_paths == ()


def test_changes_outside_experiments_are_dirty(repo):
    (repo / "code.py").write_text("x = 2\n", encoding="utf-8")
    (repo / "new file.py").write_text("y = 1\n", encoding="utf-8")
    state = read_git_state(repo)
    assert state.dirty is True
    assert state.changed_paths == ("code.py", "new file.py")


def test_changes_under_experiments_are_ignored(repo):
    (repo / "experiments" / "run-a").mkdir()
    (repo / "experiments" / "run-a" / "run.json").write_text("{}\n", encoding="utf-8")
    (repo / "experiments" / "README.md").write_text("changed\n", encoding="utf-8")
    assert read_git_state(repo).dirty is False


def test_renamed_files_are_dirty(repo):
    git(repo, "mv", "code.py", "renamed.py")
    state = read_git_state(repo)
    assert state.dirty is True and state.changed_paths == ("renamed.py",)


def test_not_a_repository(tmp_path):
    with pytest.raises(GitStateError):
        read_git_state(tmp_path)
