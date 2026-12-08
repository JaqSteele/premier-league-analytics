"""`pla run` and `pla runs ...` against synthetic processed tables (D-035). No real data."""

import json

import pytest
from league_helpers import write_processed_league

from pla import cli
from pla.experiments import GitState, GitStateError, read_record
from pla.experiments import commands as commands_module

CLEAN = GitState(commit="0123456789abcdef0123456789abcdef01234567", dirty=False, changed_paths=())
DIRTY = GitState(commit=CLEAN.commit, dirty=True, changed_paths=("src/pla/models/uniform.py",))
SEASONS = "2011-12:2012-13"


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(commands_module, "read_git_state", lambda root: CLEAN)
    processed = write_processed_league(tmp_path / "processed")
    return processed, tmp_path / "experiments"


def run_cli(dirs, *args):
    processed, experiments = dirs
    return cli.main(
        [*args, "--processed-dir", str(processed), "--experiments-dir", str(experiments)]
    )


def runs_cli(dirs, *args, processed=False):
    _, experiments = dirs
    extra = ["--processed-dir", str(dirs[0])] if processed else []
    return cli.main(["runs", *args, "--experiments-dir", str(experiments), *extra])


def test_run_list_show_verify_compare(dirs, capsys):
    assert (
        run_cli(dirs, "run", "--model", "uniform", "--run-id", "uniform-1", "--seasons", SEASONS)
        == 0
    )
    out = capsys.readouterr().out
    assert "Run uniform-1: uniform, 60 matches" in out and "log loss 1.098612" in out
    assert (
        run_cli(dirs, "run", "--model", "base-rate", "--run-id", "base-1", "--seasons", SEASONS)
        == 0
    )
    capsys.readouterr()

    record = read_record(dirs[1], "base-1")
    assert record["evaluation"]["manifest"]["git_commit"] == CLEAN.commit
    assert record["evaluation"]["manifest"]["git_dirty"] is False

    assert runs_cli(dirs, "list") == 0
    listing = capsys.readouterr().out
    assert "uniform-1" in listing and "base-1" in listing

    assert runs_cli(dirs, "show", "base-1") == 0
    shown = capsys.readouterr().out
    assert "base-rate v1" in shown and "2011-12" in shown and "all" in shown

    assert runs_cli(dirs, "verify") == 0
    assert "OK" in capsys.readouterr().out

    assert runs_cli(dirs, "compare", "base-1", "uniform-1", processed=True) == 0
    compared = capsys.readouterr().out
    assert "log_loss (selection, lower is better)" in compared
    assert "rps (diagnostic" in compared


def test_default_seasons_are_the_validation_seasons():
    assert commands_module.DEFAULT_RUN_SEASONS == "2011-12:2020-21"


@pytest.mark.parametrize(
    ("seasons", "message"),
    [
        ("2021-22", "selection-holdout"),
        ("2010-11", "burn-in"),
        ("2010-11:2011-12", "burn-in"),
        ("2023-24", "final-test"),
    ],
)
def test_holdout_burn_in_and_final_test_are_refused(dirs, capsys, seasons, message):
    code = run_cli(dirs, "run", "--model", "uniform", "--run-id", "run-x", "--seasons", seasons)
    assert code == 1
    assert message in capsys.readouterr().err
    assert not (dirs[1] / "run-x").exists()


def test_dirty_tree_is_refused_unless_allowed(dirs, capsys, monkeypatch):
    monkeypatch.setattr(commands_module, "read_git_state", lambda root: DIRTY)
    args = ("run", "--model", "uniform", "--seasons", SEASONS)
    assert run_cli(dirs, *args, "--run-id", "dirty-1") == 1
    assert "uncommitted source changes (src/pla/models/uniform.py)" in capsys.readouterr().err
    assert not (dirs[1] / "dirty-1").exists()
    assert run_cli(dirs, *args, "--run-id", "dirty-2", "--allow-dirty") == 0
    assert read_record(dirs[1], "dirty-2")["evaluation"]["manifest"]["git_dirty"] is True


def test_unreadable_git_state_is_refused_unless_allowed(dirs, capsys, monkeypatch):
    def broken(root):
        raise GitStateError("not a repository")

    monkeypatch.setattr(commands_module, "read_git_state", broken)
    args = ("run", "--model", "uniform", "--seasons", SEASONS)
    assert run_cli(dirs, *args, "--run-id", "nogit-1") == 1
    assert run_cli(dirs, *args, "--run-id", "nogit-2", "--allow-dirty") == 0
    manifest = read_record(dirs[1], "nogit-2")["evaluation"]["manifest"]
    assert manifest["git_commit"] is None and manifest["git_dirty"] is None


def test_duplicate_run_id_is_refused(dirs, capsys):
    args = ("run", "--model", "uniform", "--run-id", "same", "--seasons", SEASONS)
    assert run_cli(dirs, *args) == 0
    assert run_cli(dirs, *args) == 1
    assert "already exists" in capsys.readouterr().err


def test_model_configuration_file(dirs, tmp_path, capsys):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"alpha": 1}), encoding="utf-8")
    args = ("run", "--model", "base-rate", "--run-id", "cfg-1", "--seasons", SEASONS)
    assert run_cli(dirs, *args, "--config", str(config)) == 1
    assert "fixed configuration" in capsys.readouterr().err


def test_verify_reports_a_corrupted_record(dirs, capsys):
    assert run_cli(dirs, "run", "--model", "uniform", "--run-id", "u-1", "--seasons", SEASONS) == 0
    (dirs[1] / "u-1" / "run.json").write_bytes(b"{}\n")
    capsys.readouterr()
    assert runs_cli(dirs, "verify") == 1
    captured = capsys.readouterr()
    assert "FAILED" in captured.out and "unexpected record keys" in captured.err


def test_empty_store_and_unknown_run(dirs, capsys):
    assert runs_cli(dirs, "list") == 0
    assert "No runs recorded." in capsys.readouterr().out
    assert runs_cli(dirs, "show", "missing-run") == 1
    assert "run.json is missing" in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["abc.", "../outside", "con", "a/b"])
def test_unsafe_run_ids_are_refused_by_every_command(dirs, capsys, bad):
    code = run_cli(dirs, "run", "--model", "uniform", "--run-id", bad, "--seasons", SEASONS)
    assert code == 1
    assert "invalid run id" in capsys.readouterr().err
    assert not dirs[1].exists() or not any(dirs[1].iterdir())
    assert runs_cli(dirs, "show", bad) == 1
    assert "invalid run id" in capsys.readouterr().err
    assert runs_cli(dirs, "compare", bad, "uniform-1", processed=True) == 1
    assert "invalid run id" in capsys.readouterr().err
