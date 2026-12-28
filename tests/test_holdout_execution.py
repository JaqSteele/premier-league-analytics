"""Holdout forecasts, interruption and recovery (D-060, D-068, D-069). Invented projects only."""

import shutil

import numpy as np
import pandas as pd
import pytest
from holdout_helpers import MODEL_IDS, refuses
from stage_c_helpers import load_json

from pla.evaluation import history_before, make_targets
from pla.evaluation.forecasts import validate_forecast_table
from pla.experiments import holdout as h
from pla.models import create_model
from pla.store.partitions import publish_results_by_season

ELO, POISSON, DIXON_COLES = MODEL_IDS


# --- Forecasts ---


def test_forecasting_writes_three_records_and_no_score(holdout_at):
    project = holdout_at("opened")
    before = project.evidence()
    assert project.forecast() == dict.fromkeys(MODEL_IDS, "forecast")
    added = set(project.evidence()) - set(before)
    assert added == {
        f"holdout/forecasts/{m}/{f}"
        for m in MODEL_IDS
        for f in ("forecast.json", "artifacts/forecasts.parquet")
    }
    assert {k: v for k, v in project.evidence().items() if k in before} == before
    for model_id in MODEL_IDS:
        text = project.record_path(model_id).read_text("utf-8")
        assert not any(w in text for w in ("log_loss", "rps", "brier", "accuracy"))
        assert load_json(project.record_path(model_id))["scored"] is False
        table = pd.read_parquet(project.table_path(model_id))
        assert len(table) == 24 and set(table.columns) == {
            "run_id", "match_id", "p_home", "p_draw", "p_away", "information_cutoff_date",
        }  # fmt: skip
    assert "log_loss" not in project.journal()
    assert not project.file(h.RESULT).exists()


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_forecasts_use_exactly_the_history_before_each_date(holdout_at, model_id):
    """Each stored forecast equals a direct call of the frozen model for its date, and earlier
    holdout results are part of that history."""
    project = holdout_at("forecast")
    data, scope = h.load_holdout_data(project.verified())
    fixtures = data.matches().set_index("match_id").loc[list(scope.match_ids)]
    finalist = next(f for f in h.PLAN.finalists if f.model_id == model_id)
    table = pd.read_parquet(project.table_path(model_id)).set_index("match_id")
    model = create_model(model_id, finalist.parameters)
    earlier_holdout = 0
    for day, group in fixtures.groupby("match_date"):
        history = history_before(data, day)
        earlier_holdout += int(history.matches()["season"].isin(h.HOLDOUT_SEASONS).sum())
        targets = make_targets(data, list(group.index), day)
        stored = table.loc[list(targets.match_ids), ["p_home", "p_draw", "p_away"]].to_numpy()
        np.testing.assert_array_equal(stored, model.predict(history, targets))
    assert earlier_holdout > 0


def test_later_holdout_results_change_only_later_forecasts(holdout_at):
    """The whole procedure on two worlds that differ only in the results after one date."""
    first, second = holdout_at("closed"), holdout_at("closed")
    processed = second.ws.processed
    combined = pd.read_parquet(processed / "match_result.parquet")
    matches = pd.read_parquet(processed / "match.parquet")
    dates = matches.set_index("match_id")["match_date"]
    holdout = matches[matches["season"].isin(h.HOLDOUT_SEASONS)]
    split = sorted(set(holdout["match_date"]))[4]
    later = combined["match_id"].map(dates) > split
    combined.loc[later, "home_goals"] += 5
    shutil.rmtree(processed / "match_result_by_season")
    publish_results_by_season(combined, matches, processed)
    for project in (first, second):
        project.open()
        project.forecast()
    for model_id in MODEL_IDS:
        a, b = (
            pd.read_parquet(p.table_path(model_id)).set_index("match_id")["p_home"]
            for p in (first, second)
        )
        early = a.index.map(dates) <= split
        assert early.any() and (a[early] == b[early]).all()
        assert (a[~early] != b[~early]).any()


# --- Interruption and recovery ---


class Interrupted(BaseException):
    """Stands for Ctrl-C or a stopped process: not an ordinary error."""


def test_an_interrupted_run_resumes_with_only_the_missing_forecasts(holdout_at, monkeypatch):
    whole = holdout_at("forecast")
    project = holdout_at("opened")
    real, calls = h.forecast_by_date, []

    def stop_at_poisson(model, *args):
        calls.append(model.model_id)
        if model.model_id == POISSON:
            raise Interrupted
        return real(model, *args)

    monkeypatch.setattr(h, "forecast_by_date", stop_at_poisson)
    with pytest.raises(Interrupted):
        project.forecast()
    assert calls == [ELO, POISSON]
    assert project.record_path(ELO).exists() and not project.record_path(POISSON).exists()
    assert not list(project.ws.experiments.glob(".tmp-*"))
    kept = project.evidence()
    refuses(project.score, "forecast.json: record is missing|not published")

    calls.clear()
    monkeypatch.setattr(
        h, "forecast_by_date", lambda m, *a: (calls.append(m.model_id), real(m, *a))[1]
    )
    assert project.forecast() == {
        ELO: "already complete",
        POISSON: "forecast",
        DIXON_COLES: "forecast",
    }
    assert calls == [POISSON, DIXON_COLES]
    after = project.evidence()
    assert {k: after[k] for k in kept} == kept
    for model_id in MODEL_IDS:  # the same forecasts as a run that was never interrupted
        assert project.table_path(model_id).read_bytes() == whole.table_path(model_id).read_bytes()
    assert '"error": "Interrupted"' in project.journal()


def test_an_interrupted_write_leaves_no_partial_forecast(holdout_at, monkeypatch):
    project = holdout_at("opened")
    real = h.os.rename

    def fail(source, target):
        if str(target).endswith(ELO):
            raise OSError("disk full")
        return real(source, target)

    monkeypatch.setattr(h.os, "rename", fail)
    refuses(project.forecast, "disk full", OSError)
    monkeypatch.setattr(h.os, "rename", real)
    assert not project.record_path(ELO).parent.exists()
    assert project.forecast()[ELO] == "forecast"


def test_running_again_changes_nothing(holdout_at, monkeypatch):
    project = holdout_at("forecast")
    before = project.evidence()
    monkeypatch.setattr(h, "forecast_by_date", None)  # must not be called
    assert project.forecast() == dict.fromkeys(MODEL_IDS, "already complete")
    assert project.evidence() == before


def test_a_lost_forecast_file_is_restored_only_if_identical(holdout_at, monkeypatch):
    project = holdout_at("forecast")
    before = project.evidence()
    project.table_path(POISSON).unlink()
    refuses(project.score, "forecast file is missing")
    assert project.forecast()[POISSON] == "file restored, identical to the record"
    assert project.evidence() == before

    project.table_path(POISSON).unlink()
    without = project.evidence()
    real = h.forecast_by_date

    def altered(model, *args):
        table, dates = real(model, *args)
        frame = table.frame()
        frame.loc[0, ["p_home", "p_away"]] = frame.loc[0, ["p_away", "p_home"]].tolist()
        return validate_forecast_table(frame), dates

    monkeypatch.setattr(h, "forecast_by_date", altered)
    refuses(project.forecast, "the procedure ends here")
    assert project.evidence() == without


@pytest.mark.parametrize("change", ["code", "data", "model output"])
def test_a_change_during_an_interruption_ends_the_procedure(holdout_at, change):
    project = holdout_at("opened")
    if change == "code":
        with (project.root / "src/pla/models/elo.py").open("a", encoding="utf-8") as handle:
            handle.write("# changed\n")
        project.publish()
        message = "changed since the freeze"
    elif change == "data":
        path = project.ws.processed / "match.parquet"
        path.write_bytes(path.read_bytes() + b"x")
        message = "does not match"
    else:
        project.forecast()
        path = project.table_path(ELO)
        path.write_bytes(path.read_bytes()[:-1] + b"x")
        message = "does not match its recorded hash"
    refuses(project.forecast, message)
