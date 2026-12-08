"""Hardening of run storage (audit M3/L3, L1, L4): run ids, rollback, strict records, re-scoring.

Synthetic data only.
"""

import json

import numpy as np
import pytest
from league_helpers import VALIDATION, league

from pla.evaluation import build_scope, canonical_json, development_data_from_frames
from pla.evaluation.walk_forward import run_walk_forward
from pla.experiments import (
    RunStoreError,
    check_run_id,
    load_run_result,
    read_record,
    verify,
    write_run,
)
from pla.experiments import store as store_module
from pla.experiments.git_state import changed_source_paths
from pla.models import BaseRateForecaster, UniformForecaster

CREATED = "2026-12-08T00:00:00+00:00"


@pytest.fixture(scope="module")
def data():
    matches, results, _ = league()
    return development_data_from_frames(matches, results)


@pytest.fixture(scope="module")
def scope(data):
    return build_scope(data, list(VALIDATION))


def make_run(data, scope, model, run_id, created=CREATED):
    return run_walk_forward(model, data, scope, run_id=run_id, created_at_utc=created)


@pytest.fixture
def store(tmp_path, data, scope):
    directory = tmp_path / "experiments"
    write_run(make_run(data, scope, UniformForecaster(), "uniform-1"), directory)
    write_run(make_run(data, scope, BaseRateForecaster(), "base-rate-1"), directory)
    return directory


def edit_record(store, run_id, change):
    path = store / run_id / "run.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    change(record)
    path.write_bytes((canonical_json(record) + "\n").encode("utf-8"))


# --- Run ids (M3/L3) ---

BAD_IDS = [
    "abc.",
    "abc ",
    "../outside",
    "..",
    "a/b",
    "a\\b",
    "C:/x",
    "/abs/path",
    "\\\\server\\share",
    "CON",
    "con",
    "NUL",
    "nul",
    "AUX",
    "aux",
    "COM1",
    "com1",
    "LPT1",
    "lpt1",
    "prn",
    "con.txt",
    "nul.json",
    "com1.x",
    "lpt9.run",
    "abc..d",
    "-ab",
    "ab-",
    "ab_",
    "ab",
    "a" * 65,
    "",
    "Upper",
    "caf\u00e9",
    5,
    None,
]


@pytest.mark.parametrize("bad", BAD_IDS)
def test_unsafe_run_ids_are_rejected(bad):
    with pytest.raises(RunStoreError, match="invalid run id"):
        check_run_id(bad)


@pytest.mark.parametrize("good", ["abc", "base-rate-v1", "run.1", "a_b", "com10", "connect", "x1y"])
def test_safe_run_ids_are_accepted(good):
    assert check_run_id(good) == good


@pytest.mark.parametrize("bad", ["../outside", "..", "abc.", "con", "a/b", "/abs/path"])
def test_rejected_ids_never_reach_the_filesystem(tmp_path, monkeypatch, bad):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "run.json").write_text("{}", encoding="utf-8")
    experiments = tmp_path / "experiments"
    experiments.mkdir()
    touched = []
    original = store_module.Path.is_file

    def spy(self):
        touched.append(self)
        return original(self)

    monkeypatch.setattr(store_module.Path, "is_file", spy)
    with pytest.raises(RunStoreError, match="invalid run id"):
        read_record(experiments, bad)
    with pytest.raises(RunStoreError, match="invalid run id"):
        load_run_result(experiments, bad, None)
    assert touched == []


def test_writing_an_unsafe_run_id_creates_nothing(tmp_path, data, scope):
    experiments = tmp_path / "experiments"
    run = make_run(data, scope, UniformForecaster(), "abc.")  # valid for M2.2, unsafe here
    with pytest.raises(RunStoreError, match="invalid run id"):
        write_run(run, experiments)
    assert not experiments.exists()


def test_index_failure_after_rename_leaves_no_run(store, data, scope, monkeypatch):
    index_before = (store / "index.csv").read_bytes()

    def broken(directory):
        raise OSError("index write failed")

    monkeypatch.setattr(store_module, "rebuild_index", broken)
    with pytest.raises(OSError, match="index write failed"):
        write_run(make_run(data, scope, UniformForecaster(), "run-z"), store)
    assert not (store / "run-z").exists()
    assert not [p for p in store.iterdir() if p.name.startswith(".tmp-")]
    assert (store / "index.csv").read_bytes() == index_before
    monkeypatch.undo()
    assert verify(store).ok


# --- Strict record validation (L1) ---


def set_in(path, value):
    def change(record):
        target = record
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return change


EVAL = ("evaluation",)
WF = ("walk_forward",)
MALFORMED = [
    (EVAL + ("by_season", "2011-12"), "a string", "by_season 2011-12: summary must be an object"),
    (EVAL + ("by_season", "2011-12"), [1, 2], "by_season 2011-12: summary must be an object"),
    (EVAL + ("by_season",), {"2011-12": {}}, "one entry per scope season"),
    (EVAL + ("by_season", "2011-12", "n"), "30", "n must be a positive integer"),
    (EVAL + ("by_season", "2011-12", "n"), 29, "per-season counts do not add up"),
    (EVAL + ("by_season", "2011-12", "rps"), "0.2", "rps must be a number"),
    (EVAL + ("overall", "rps"), 1.5, "rps must be a number between 0 and 1"),
    (EVAL + ("overall", "brier"), -0.5, "brier must be a number between 0 and 2"),
    (EVAL + ("overall", "accuracy"), True, "accuracy must be a number"),
    (EVAL + ("overall", "log_loss"), -1.0, "log_loss must be a number >= 0"),
    (EVAL + ("overall", "log_loss"), "+inf", "log_loss must be a number"),
    (EVAL + ("overall", "n_log_loss_infinite"), 999, "between 0 and n"),
    (EVAL + ("overall", "metrics_version"), "0", "metrics_version differs"),
    (EVAL + ("infinite_log_loss_match_ids",), "none", "infinite_log_loss_match_ids"),
    (EVAL + ("infinite_log_loss_match_ids",), ["x"], "infinite_log_loss_match_ids"),
    (EVAL + ("data_snapshot_sha256",), "xyz", "invalid data_snapshot_sha256"),
    (EVAL + ("scope", "seasons"), ["2012-13", "2011-12"], "sorted list"),
    (EVAL + ("scope", "n_matches"), 60.0, "n_matches must be a positive integer"),
    (EVAL + ("scope", "scope_sha256"), 5, "invalid scope_sha256"),
    (WF + ("n_dates",), "many", "n_dates must be an integer"),
    (WF + ("n_dates",), 0, "n_dates must be an integer"),
    (WF + ("n_dates",), 10_000, "n_dates must be an integer"),
    (WF + ("first_date",), "2011-13-40", "first_date must be an ISO date"),
    (WF + ("first_date",), "20110814", "first_date must be"),
    (WF + ("first_date",), 20110814, "first_date must be an ISO date"),
    (WF + ("first_date",), "2099-01-01", "first_date is after last_date"),
    (WF + ("driver_version",), "2", "unknown driver_version"),
    (WF + ("cutoff_rule",), "same_day", "unknown cutoff_rule"),
    (WF + ("batching",), "match", "unknown batching"),
    (("artifacts", "forecasts", "rows"), "60", "forecast rows"),
    (("artifacts", "forecasts", "sha256"), None, "invalid forecast sha256"),
    (("artifacts", "forecasts", "path"), "../forecasts.parquet", "unexpected forecast path"),
    (EVAL + ("manifest", "created_at_utc"), "yesterday", "invalid manifest"),
]


@pytest.mark.parametrize(("path", "value", "message"), MALFORMED)
def test_malformed_nested_values_are_reported_not_raised(store, path, value, message):
    edit_record(store, "uniform-1", set_in(path, value))
    report = verify(store)  # must not raise
    assert not report.ok
    assert any(message in e for e in report.errors), report.errors
    with pytest.raises(RunStoreError):
        read_record(store, "uniform-1")
    with pytest.raises(RunStoreError):
        store_module.rebuild_index(store)


def test_unexpected_per_record_errors_are_reported_and_other_records_checked(store, monkeypatch):
    original = store_module.read_record

    def flaky(directory, run_id):
        if run_id == "base-rate-1":
            raise RuntimeError("disk error")
        return original(directory, run_id)

    monkeypatch.setattr(store_module, "read_record", flaky)
    (store / "uniform-1" / "artifacts" / "forecasts.parquet").write_bytes(b"x")
    report = verify(store)
    assert any(
        "base-rate-1: unexpected error (RuntimeError: disk error)" in e for e in report.errors
    )
    assert any("uniform-1: forecast file does not match" in e for e in report.errors)


def test_directory_with_an_unsafe_name_is_reported(store):
    (store / "CON-x").mkdir()
    report = verify(store)
    assert any("invalid run id 'CON-x'" in e for e in report.errors)


# --- Complete re-scoring comparison (L4) ---


class ZeroAway:
    """Gives away wins probability 0, so some log losses are infinite."""

    model_id = "zero-away"
    model_version = "1"

    def config(self):
        return {}

    def predict(self, history, targets):
        return np.tile([0.5, 0.5, 0.0], (len(targets), 1))


@pytest.mark.parametrize(
    ("change", "component"),
    [
        (set_in(EVAL + ("by_season", "2011-12", "rps"), 0.123), "by_season"),
        (set_in(EVAL + ("overall", "brier"), 1.234), "overall"),
        (set_in(EVAL + ("by_season", "2012-13", "accuracy"), 0.4321), "by_season"),
    ],
)
def test_rescoring_detects_altered_summaries(store, data, change, component):
    edit_record(store, "base-rate-1", change)
    with pytest.raises(RunStoreError, match=f"differs from the record in .*'{component}'"):
        load_run_result(store, "base-rate-1", data)


def test_rescoring_detects_altered_infinite_match_ids(tmp_path, data, scope):
    store = tmp_path / "experiments"
    write_run(make_run(data, scope, ZeroAway(), "zero-away-1"), store)
    record = read_record(store, "zero-away-1")
    infinite = record["evaluation"]["infinite_log_loss_match_ids"]
    assert infinite and record["evaluation"]["overall"]["log_loss"] == "+inf"
    assert load_run_result(store, "zero-away-1", data).infinite_log_loss_match_ids == tuple(
        infinite
    )
    other = next(m for m in scope.match_ids if m not in infinite)
    replaced = sorted([*infinite[1:], other])
    edit_record(store, "zero-away-1", set_in(EVAL + ("infinite_log_loss_match_ids",), replaced))
    with pytest.raises(RunStoreError, match="infinite_log_loss_match_ids"):
        load_run_result(store, "zero-away-1", data)


# --- Git status parsing (L5) ---


def test_git_status_parsing_handles_spaces_renames_untracked_and_experiments():
    status = (
        b" M src/pla/models/uniform.py\0"
        b"?? notes with spaces.md\0"
        b"R  new name.py\0old name.py\0"
        b"C  copy.py\0original.py\0"
        b" M experiments/index.csv\0"
        b"?? experiments/run-a/run.json\0"
    )
    assert changed_source_paths(status) == (
        "copy.py",
        "new name.py",
        "notes with spaces.md",
        "src/pla/models/uniform.py",
    )
    assert changed_source_paths(b"") == ()
    assert changed_source_paths(b" M experiments/README.md\0") == ()


def test_git_status_parsing_handles_paths_that_are_not_utf8():
    # Such paths cannot be created on NTFS, so the parser is tested with raw git output bytes.
    status = b"?? data\xff\xfefile.txt\0 M experiments/caf\xe9.json\0"
    paths = changed_source_paths(status)
    assert paths == ("data\\xff\\xfefile.txt",)
    assert all(p.isprintable() for p in paths)
    assert paths[0].encode("utf-8")  # printable and encodable for error messages
