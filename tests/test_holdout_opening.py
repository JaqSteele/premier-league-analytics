"""The one opening, the holdout loader and the command lock (D-060, D-068, D-069). Invented projects only."""

import inspect
import os
import signal
import subprocess
import sys

import pytest
from holdout_helpers import APPROVAL, MODEL_IDS, WHEN, git, refuses
from stage_c_helpers import file_hashes, load_json, protected_files, save_json

from pla import cli
from pla.experiments import holdout as h


@pytest.fixture
def project(holdout_at):
    return holdout_at("closed")


@pytest.fixture
def after_freeze(holdout_at):
    return holdout_at("frozen")


# --- Opening ---


def test_an_opening_names_the_published_freeze_and_reads_no_result(after_freeze):
    for path in protected_files(after_freeze.ws.processed):
        path.write_bytes(b"protected: must never be opened")
    after_freeze.open_unpublished()
    record = load_json(after_freeze.file(h.OPENING))
    assert record["freeze"]["sha256"] == after_freeze.hash(h.FREEZE)
    assert record["freeze"]["git_commit"] == git(after_freeze.root, "rev-parse", "HEAD")
    assert record["planned_run_ids"] == [f.holdout_run_id for f in h.PLAN.finalists]
    assert {k: record[k] for k in APPROVAL} == APPROVAL
    assert "holdout results read" not in after_freeze.journal()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"confirmation": "yes"}, "confirm with exactly"),
        ({"approved_by": " "}, "name the person"),
        ({"approval": ""}, "when and how"),
        ({"approval": "two\nlines"}, "when and how"),
        ({"freeze_sha256": "0" * 64}, "not the approved freeze"),
    ],
)
def test_an_opening_needs_an_explicit_approval(after_freeze, changes, message):
    refuses(lambda: after_freeze.open_unpublished(**changes), message)
    assert not after_freeze.file(h.OPENING).exists()


def test_an_opening_needs_a_published_freeze(project):
    refuses(project.open_unpublished, "freeze.json does not exist")
    h.create_freeze(project.ws, WHEN)
    refuses(project.open_unpublished, "not published")


def test_there_is_no_second_opening(after_freeze):
    after_freeze.open_unpublished()
    refuses(after_freeze.open_unpublished, "already opened: opening.json exists")
    path = after_freeze.file(h.OPENING)
    kept = path.read_bytes()
    path.unlink()
    refuses(after_freeze.open_unpublished, "already opened: see the journal")
    path.write_bytes(kept)
    after_freeze.publish()
    path.unlink()
    (after_freeze.ws.folder / h.LOCAL / "journal.jsonl").unlink()
    after_freeze.publish()
    refuses(after_freeze.open_unpublished, "already opened: opening.json is in the history")


@pytest.mark.parametrize("name", [h.FORECASTS_DIR, h.RESULT])
def test_later_records_also_count_as_an_opening(after_freeze, name):
    (after_freeze.ws.folder / name).mkdir()
    refuses(after_freeze.open_unpublished, "already opened")


@pytest.mark.parametrize("change", ["code", "data", "lock file"])
def test_nothing_may_change_between_freeze_and_opening(after_freeze, change):
    if change == "code":
        with (after_freeze.root / "src/pla/cli.py").open("a", encoding="utf-8") as handle:
            handle.write("# changed\n")
        after_freeze.publish()
        message = "changed since the freeze: .*src"
    elif change == "lock file":
        with (after_freeze.root / "uv.lock").open("a", encoding="utf-8") as handle:
            handle.write("# changed\n")
        after_freeze.publish()
        message = "changed since the freeze: .*uv.lock"
    else:
        manifest = after_freeze.ws.processed / "match_result_by_season" / "manifest.json"
        manifest.write_bytes(manifest.read_bytes() + b"\n")
        message = "no longer describes this project: .*data"
    refuses(after_freeze.open_unpublished, message)


def test_other_software_versions_are_refused(after_freeze, monkeypatch):
    monkeypatch.setattr("pla.experiments.records.np.__version__", "0.0")
    refuses(after_freeze.open_unpublished, "software versions differ")


# --- The loader ---


def test_the_loader_needs_a_verified_published_opening(after_freeze):
    refuses(lambda: h.load_holdout_data(after_freeze.ws), "verify_opening", TypeError)
    refuses(
        lambda: h.OpenedHoldout(after_freeze.ws, None, {}, {}), "with verify_opening", TypeError
    )
    refuses(lambda: h.verify_opening(after_freeze.ws, "0" * 64), "opening.json does not exist")
    after_freeze.open_unpublished()
    refuses(after_freeze.verified, "not published")
    refuses(after_freeze.forecast, "not published")
    assert "holdout results read" not in after_freeze.journal()
    after_freeze.publish()
    refuses(lambda: h.verify_opening(after_freeze.ws, "0" * 64), "not the approved opening")
    data, scope = h.load_holdout_data(after_freeze.verified())
    assert data.seasons == h.SEASONS and data.seasons[-1] == "2022-23"
    assert scope.seasons == ("2021-22", "2022-23") and len(scope.match_ids) == 24
    assert not data.locked_match_ids


def test_the_loader_never_opens_final_test_or_combined_results(after_freeze):
    after_freeze.open_unpublished()
    after_freeze.publish()
    holdout = {f"{s}.parquet" for s in h.HOLDOUT_SEASONS}
    locked = [p for p in protected_files(after_freeze.ws.processed) if p.name not in holdout]
    assert {p.name for p in locked} == {"match_result.parquet", "2023-24.parquet"}
    for path in locked:
        path.write_bytes(b"protected: must never be opened")
    assert set(after_freeze.forecast()) == set(MODEL_IDS)


def test_the_loader_refuses_changed_holdout_files(after_freeze):
    after_freeze.open_unpublished()
    after_freeze.publish()
    path = after_freeze.ws.processed / "match_result_by_season" / "2022-23.parquet"
    path.write_bytes(path.read_bytes() + b"x")
    refuses(after_freeze.forecast, "2022-23", Exception)
    assert not after_freeze.file(h.FORECASTS_DIR).exists()


def test_an_edited_opening_is_refused(after_freeze):
    after_freeze.open_unpublished()
    after_freeze.publish()
    record = load_json(after_freeze.file(h.OPENING))
    record["approved_by"] = "Somebody Else"
    save_json(after_freeze.file(h.OPENING), record)
    refuses(after_freeze.verified, "stored record was changed")
    after_freeze.publish()
    refuses(after_freeze.verified, "committed once and never changed")


# --- One command at a time ---

HOLD_LOCK = """
import os, sys, time
from pathlib import Path
from pla.experiments import holdout as h
with h._attempt(h.Workspace(Path(sys.argv[1])), "other"):
    print(os.getpid(), flush=True)
    time.sleep(60)
"""


def test_two_commands_cannot_run_together_and_a_dead_one_leaves_no_lock(project):
    other = subprocess.Popen(
        [sys.executable, "-c", HOLD_LOCK, str(project.root)], stdout=subprocess.PIPE, text=True
    )
    try:
        holder = int(other.stdout.readline())  # on Windows the started process is only a launcher
        refuses(lambda: h.create_freeze(project.ws), "another holdout command is running")
    finally:
        os.kill(holder, signal.SIGTERM)
        other.wait(timeout=30)
    h.create_freeze(project.ws, WHEN)
    assert "other: started" in project.journal() and "other: finished" not in project.journal()


# --- Nothing here is an ordinary run ---


def test_ordinary_run_commands_still_refuse_the_holdout(project, capsys):
    arguments = ["--processed-dir", str(project.ws.processed)]
    arguments += ["--experiments-dir", str(project.ws.experiments)]
    before = file_hashes(project.ws.experiments)
    code = cli.main(
        ["run", "--model", "elo", "--run-id", "x-holdout", "--seasons", "2021-22:2022-23"]
        + arguments
    )
    assert code == 1 and "holdout" in capsys.readouterr().err.lower()
    assert file_hashes(project.ws.experiments) == before
    assert "scope" not in inspect.signature(h.forecast_holdout).parameters
