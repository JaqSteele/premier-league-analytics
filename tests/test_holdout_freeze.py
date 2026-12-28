"""The holdout plan and its freeze record (D-060, D-068, D-069). Invented projects only."""

import json
from dataclasses import replace

import pytest
from holdout_helpers import MODEL_IDS, WHEN, git, refuses
from stage_c_helpers import load_json, protected_files, save_json

from pla import cli, paths
from pla.experiments import holdout as h
from pla.experiments import holdout_commands
from pla.experiments.git_state import GitStateError
from pla.experiments.records import sha256
from pla.experiments.selections import read_selection
from pla.experiments.store import RECORD_FILE, RunStoreError, read_record, run_ids


@pytest.fixture
def project(holdout_at):
    return holdout_at("closed")


@pytest.fixture
def after_freeze(holdout_at):
    return holdout_at("frozen")


# --- The approved plan against the published evidence ---


def test_the_plan_names_the_published_finalists():
    """Reads only published selection and run records: no match data, nothing written."""
    store = paths.REPO_ROOT / "experiments"
    assert h.PLAN.model_ids == MODEL_IDS
    assert h.PLAN.matches_per_season == 380
    for finalist in h.PLAN.finalists:
        chosen = read_selection(store, finalist.selection_id)
        assert chosen["content_sha256"] == finalist.selection_sha256
        assert chosen["frozen"]["run_id"] == finalist.run_id
        assert chosen["frozen"]["parameters"] == finalist.parameters
        record = store / finalist.run_id / RECORD_FILE
        assert sha256(record.read_bytes()) == finalist.record_sha256
        manifest = read_record(store, finalist.run_id)["evaluation"]["manifest"]
        assert manifest["model_version"] == finalist.model_version == "1"
        assert finalist.holdout_run_id not in run_ids(store)
    assert h.PLAN.finalists[0].parameters == {"k": 20, "c": 1.0, "delta": -75}
    goals = {"half_life_days": 730, "sigma": 0.22, "delta": 0.1}
    assert [f.parameters for f in h.PLAN.finalists[1:]] == [goals, goals]


def test_the_commands_have_no_option_to_change_the_procedure(capsys):
    """No other folder, season, model, plan or dirty tree can be asked for."""
    for command in ("freeze", "open", "forecast", "score", "recheck", "verify", "show"):
        with pytest.raises(SystemExit) as stopped:
            cli.main(["holdout", command, "--help"])
        assert stopped.value.code == 0
        text = capsys.readouterr().out
        for word in (
            "--allow-dirty",
            "--processed-dir",
            "--experiments-dir",
            "--season",
            "--model",
        ):
            assert word not in text
    assert holdout_commands._workspace() == h.Workspace(paths.REPO_ROOT, h.PLAN)


# --- Freeze ---


def test_a_freeze_records_every_identity_and_opens_no_protected_file(project):
    for path in protected_files(project.ws.processed):
        path.write_bytes(b"protected: must never be opened")
    before = project.evidence()
    h.create_freeze(project.ws, WHEN)
    record = load_json(project.file(h.FREEZE))
    assert project.evidence() == before | {"holdout/freeze.json": project.hash(h.FREEZE)}
    assert [f["model_id"] for f in record["finalists"]] == list(MODEL_IDS)
    assert [f["tie_order"] for f in record["finalists"]] == [1, 2, 3]
    head = git(project.root, "rev-parse", "HEAD")
    assert record["code"]["git_commit"] == record["git_commit"] == head
    assert record["code"]["objects"]["src"] == git(project.root, "rev-parse", "HEAD:src")
    assert record["scope"]["n_matches"] == 24
    assert set(record["data"]["holdout_result_files"]) == {"2021-22", "2022-23"}
    assert "2023-24" not in json.dumps(record["data"])
    assert "infinite" in json.dumps(record["rule"])
    for finalist in record["finalists"]:
        assert len(finalist["model_config_sha256"]) == 64
        assert "src/pla/evaluation/metrics.py" in finalist["unchanged_files"]
        assert "src/pla/models/base.py" in finalist["unchanged_files"]
    assert project.ws.root.as_posix() not in json.dumps(record)


def test_a_second_freeze_is_refused_even_after_deletion(after_freeze):
    refuses(lambda: h.create_freeze(after_freeze.ws), "already frozen")
    git(after_freeze.root, "rm", "-q", "experiments/holdout/freeze.json")
    after_freeze.publish()
    refuses(lambda: h.create_freeze(after_freeze.ws), "already frozen.*history")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("source", "uncommitted source changes"),
        ("untracked", "uncommitted source changes"),
        ("hidden", "hidden from git status"),
        ("unpushed", "not the remote's main"),
        ("evidence", "stored record was changed"),
        ("extra record", "stored record was changed or added"),
        ("threads", "OPENBLAS_NUM_THREADS"),
        ("remote", "failed"),
    ],
)
def test_a_freeze_needs_a_clean_published_project(project, monkeypatch, change, message):
    root, error = project.root, RunStoreError
    if change == "source":
        (root / "src/pla/paths.py").write_text("changed = True\n", "utf-8")
    elif change == "untracked":
        (root / "src/pla/extra.py").write_text("extra = True\n", "utf-8")
    elif change == "hidden":
        git(root, "update-index", "--assume-unchanged", "src/pla/paths.py")
        (root / "src/pla/paths.py").write_text("changed = True\n", "utf-8")
    elif change == "unpushed":
        git(root, "commit", "-q", "--allow-empty", "-m", "not pushed")
    elif change == "evidence":
        (root / "experiments/index.csv").write_text("changed\n", "utf-8")
    elif change == "extra record":
        (root / "experiments/extra.json").write_text("{}\n", "utf-8")
    elif change == "threads":
        monkeypatch.delenv(h.THREADS[0])
    else:
        git(root, "remote", "remove", "origin")
        error = GitStateError
    refuses(lambda: h.create_freeze(project.ws), message, error)
    assert not project.file(h.FREEZE).exists()


@pytest.mark.parametrize("path", ["src/pla/models/goals_core.py", "src/pla/evaluation/metrics.py"])
def test_a_model_or_metric_changed_since_validation_cannot_be_frozen(project, path):
    with (project.root / path).open("a", encoding="utf-8") as handle:
        handle.write("# changed\n")
    project.publish()
    refuses(lambda: h.create_freeze(project.ws), "changed since the validation run")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("selection_sha256", "0" * 64, "not the approved selection"),
        ("record_sha256", "0" * 64, "not the approved validation run"),
        ("run_id", "elo-00", "chose another configuration"),
        ("parameters", {"k": 40, "c": 1.0, "delta": -75}, "chose another configuration"),
        ("model_version", "2", "differs from the plan"),
        ("selection_id", "poisson-selection-v1", "not the approved selection"),
    ],
)
def test_another_finalist_cannot_be_frozen(project, field, value, message):
    first, *rest = project.ws.plan.finalists
    plan = replace(project.ws.plan, finalists=(replace(first, **{field: value}), *rest))
    refuses(lambda: h.create_freeze(h.Workspace(project.root, plan)), message)


def test_tampered_evidence_cannot_be_frozen(project):
    """An edited and republished validation record, with its own hashes made to fit."""
    run_id = project.ws.plan.finalists[1].run_id
    path = project.ws.experiments / run_id / RECORD_FILE
    record = load_json(path)
    record["evaluation"]["overall"]["log_loss"] -= 0.01
    save_json(path, record)
    project.publish()
    refuses(lambda: h.create_freeze(project.ws), "does not verify")


def test_the_freeze_covers_the_data(project):
    history = project.ws.processed / "match_result_by_season" / "2015-16.parquet"
    original = history.read_bytes()
    history.write_bytes(original + b"x")
    refuses(lambda: h.create_freeze(project.ws), "hash", Exception)
    history.write_bytes(original)
    wrong = h.Workspace(project.root, h.HoldoutPlan(project.ws.plan.finalists, 380))
    refuses(lambda: h.create_freeze(wrong), "expected 380 results")


@pytest.mark.parametrize("target", ["finalist", "rule", "data", "code"])
def test_an_edited_freeze_is_refused_even_with_a_matching_hash(after_freeze, target):
    path = after_freeze.file(h.FREEZE)
    record = load_json(path)
    if target == "finalist":
        record["finalists"][0]["selection"]["tuning_score"] = 0.5
    elif target == "rule":
        record["rule"]["exact_ties"] = "the last finalist"
    elif target == "data":
        record["data"]["manifest_sha256"] = "0" * 64
    else:
        record["code"]["objects"]["src"] = "0" * 40
    save_json(path, record)
    after_freeze.publish()
    refuses(after_freeze.open_unpublished, "no longer describes|not the approved")
