"""No score before all three forecasts exist, are published and are verified (D-060, D-068).

Invented projects only. "Tampering" edits a stored file and, where possible, makes its own hashes
fit again, as a careful editor would.
"""

import shutil

import pandas as pd
import pytest
from holdout_helpers import MODEL_IDS, git, refuses
from stage_c_helpers import load_json, save_json

from pla.evaluation.forecasts import forecast_content_sha256, validate_forecast_table
from pla.experiments import holdout as h
from pla.experiments.records import sha256

ELO, POISSON, DIXON_COLES = MODEL_IDS


# --- No score before all three forecasts are published and verified ---


@pytest.mark.parametrize("missing", MODEL_IDS)
def test_two_of_three_forecasts_are_never_scored(holdout_at, monkeypatch, missing):
    project = holdout_at("opened")
    project.forecast()
    shutil.rmtree(project.record_path(missing).parent)
    project.publish()
    monkeypatch.setattr(h, "evaluate", None)  # must not be called
    refuses(project.score, f"{missing}.*record is missing")
    assert "holdout results read" not in project.journal().split("score: started")[1]
    assert not project.file(h.RESULT).exists()


def test_unpublished_forecasts_are_not_scored(holdout_at, monkeypatch):
    project = holdout_at("opened")
    project.forecast()
    monkeypatch.setattr(h, "evaluate", None)
    refuses(project.score, "not published on main")


def rewrite_table(project, model_id, change):
    """Change a forecast table and make its record fit, hashes included."""
    path, record_path = project.table_path(model_id), project.record_path(model_id)
    frame = change(pd.read_parquet(path))
    frame.to_parquet(path, index=False)
    record = load_json(record_path)
    record["forecasts"]["sha256"] = sha256(path.read_bytes())
    try:
        table = validate_forecast_table(pd.read_parquet(path))
        record["forecasts"]["content_sha256"] = forecast_content_sha256(table)
    except ValueError:
        pass  # refused later, when the table is read
    save_json(record_path, record)


def swap(frame):
    frame.loc[0, ["p_home", "p_away"]] = frame.loc[0, ["p_away", "p_home"]].tolist()
    return frame


def same_day_cutoff(frame):
    frame["information_cutoff_date"] = frame["information_cutoff_date"].map(
        lambda d: d + pd.Timedelta(days=1).to_pytimedelta()
    )
    return frame


def early_cutoff(frame):
    frame["information_cutoff_date"] = frame["information_cutoff_date"].map(
        lambda d: d - pd.Timedelta(days=1).to_pytimedelta()
    )
    return frame


def bad_sum(frame):
    frame.loc[0, "p_home"] -= 0.01
    return frame


def other_match(frame):
    frame.loc[0, "match_id"] = "not-a-holdout-match"
    return frame


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_a_changed_forecast_file_is_never_scored(holdout_at, monkeypatch, model_id):
    project = holdout_at("forecast")
    path = project.table_path(model_id)
    swap(pd.read_parquet(path)).to_parquet(path, index=False)
    monkeypatch.setattr(h, "evaluate", None)
    refuses(project.score, f"{model_id}: forecast file does not match")


def test_a_republished_forecast_with_fitting_hashes_is_never_scored(holdout_at, monkeypatch):
    project = holdout_at("forecast")
    rewrite_table(project, DIXON_COLES, swap)
    monkeypatch.setattr(h, "evaluate", None)
    refuses(project.score, "stored record was changed")
    project.publish()
    refuses(project.score, "committed once and never changed")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (same_day_cutoff, "cutoff"),
        (early_cutoff, "cutoff is not the day before"),
        (bad_sum, "sum"),
        (other_match, "match"),
        (lambda f: f.iloc[1:], "do not match their record"),
        (lambda f: pd.concat([f, f.iloc[:1]]), "duplicate"),
        (lambda f: f.assign(run_id="other-run"), "do not match their record"),
    ],
    ids=["same-day cutoff", "early cutoff", "sum", "match", "missing", "duplicate", "run"],
)
def test_invalid_forecasts_are_never_scored(holdout_at, monkeypatch, change, message):
    """Published once with fitting hashes, so only the content checks can refuse them."""
    project = holdout_at("opened")
    project.forecast()
    rewrite_table(project, POISSON, change)
    project.publish()
    monkeypatch.setattr(h, "evaluate", None)
    refuses(project.score, message, ValueError)


@pytest.mark.parametrize(
    ("field", "message"),
    [
        ("config", "not the frozen model"),
        ("model", "not the frozen model"),
        ("opening", "another freeze or opening"),
        ("commit", "other code"),
        ("scope", "other matches"),
        ("snapshot", "other data"),
        ("environment", "software versions"),
        ("dirty", "clean working tree"),
        ("dates", "other forecast dates"),
        ("scored", "no scores"),
    ],
)
def test_a_forecast_record_with_another_identity_is_never_scored(
    holdout_at, monkeypatch, field, message
):
    project = holdout_at("opened")
    if field == "commit":  # a published commit whose source differs from the freeze
        with (project.root / "src/pla/cli.py").open("a", encoding="utf-8") as handle:
            handle.write("# other code\n")
        other_code = project.publish()
        git(project.root, "revert", "--no-edit", "HEAD")
        git(project.root, "push", "-q", "origin", "main")
    project.forecast()
    path = project.record_path(ELO)
    record = load_json(path)
    manifest = record["manifest"]
    if field == "config":
        manifest["config"]["model"]["k"] = 40
        manifest["config_sha256"] = h.config_sha256(manifest["config"])
    elif field == "model":
        manifest["model_id"] = POISSON
    elif field == "opening":
        record["opening"]["sha256"] = "0" * 64
    elif field == "commit":
        manifest["git_commit"] = other_code
    elif field == "scope":
        record["scope"]["scope_sha256"] = "0" * 64
    elif field == "snapshot":
        manifest["data_snapshot_sha256"] = "0" * 64
    elif field == "environment":
        manifest["numpy_version"] = "0.0"
    elif field == "dirty":
        manifest["git_dirty"] = True
    elif field == "dates":
        record["walk_forward"]["n_dates"] -= 1
    else:
        record["scored"] = True
    save_json(path, record)
    project.publish()
    monkeypatch.setattr(h, "evaluate", None)
    refuses(project.score, message, Exception)
