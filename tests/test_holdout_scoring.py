"""The holdout's rule, joint scoring, report, verification and commands (D-060, D-068, D-069).

Invented projects only.
"""

import math
import shutil

import numpy as np
import pandas as pd
import pytest
from holdout_helpers import MODEL_IDS, refuses
from stage_c_helpers import load_json, save_json

from pla import cli
from pla.evaluation import build_scope, evaluate, run_walk_forward
from pla.evaluation.forecasts import validate_forecast_table
from pla.experiments import holdout as h
from pla.experiments import holdout_commands, load_validation_data, verify
from pla.models import create_model

ELO, POISSON, DIXON_COLES = MODEL_IDS


class Interrupted(BaseException):
    """Stands for Ctrl-C or a stopped process: not an ordinary error."""


def results_of(project):
    folder = project.ws.processed / "match_result_by_season"
    return pd.concat([pd.read_parquet(folder / f"{s}.parquet") for s in h.SEASONS])


# --- The rule ---


@pytest.mark.parametrize(
    ("losses", "status", "chosen", "tied"),
    [
        ((0.99, 0.98, 0.97), "chosen", DIXON_COLES, []),
        ((0.97, 0.98, 0.99), "chosen", ELO, []),
        ((0.98, 0.98, 0.98), "chosen", ELO, list(MODEL_IDS)),
        ((0.99, 0.98, 0.98), "chosen", POISSON, [POISSON, DIXON_COLES]),
        ((0.98, 0.99, 0.98), "chosen", ELO, [ELO, DIXON_COLES]),
        ((0.98, math.nextafter(0.98, 0), 0.98), "chosen", POISSON, []),  # no rounding
        ((math.inf, 0.99, 0.98), "chosen", DIXON_COLES, []),
        ((0.99, math.inf, math.inf), "chosen", ELO, []),
        ((math.inf, 0.98, 0.98), "chosen", POISSON, [POISSON, DIXON_COLES]),
        ((math.inf,) * 3, "no_model_chosen", None, []),
    ],
)
def test_the_frozen_rule(losses, status, chosen, tied):
    result = h.choose(list(zip(MODEL_IDS, losses, strict=True)))
    assert result == {"status": status, "model_id": chosen, "tied_model_ids": tied}


@pytest.mark.parametrize("losses", [(), (math.nan, 1.0, 1.0), (-1.0, 1.0, 1.0), (1, 1.0, 1.0)])
def test_the_rule_refuses_values_that_are_not_scores(losses):
    refuses(lambda: h.choose([(m, v) for m, v in zip(MODEL_IDS, losses, strict=False)]), "log loss")


def replace_forecasts(monkeypatch, project, make):
    """Run the real procedure with invented probabilities: `make(model_id, outcome)`."""
    real = h.forecast_by_date
    outcome = results_of(project).set_index("match_id")
    codes = np.sign(outcome["away_goals"].astype(int) - outcome["home_goals"].astype(int)) + 1

    def invented(model, *args):
        table, dates = real(model, *args)
        frame = table.frame()
        rows = [make(model.model_id, int(codes[m]), i) for i, m in enumerate(frame["match_id"])]
        frame[["p_home", "p_draw", "p_away"]] = np.asarray(rows, dtype=np.float64)
        return validate_forecast_table(frame), dates

    monkeypatch.setattr(h, "forecast_by_date", invented)


def certain_miss(outcome):
    row = [0.5, 0.5, 0.5]
    row[outcome] = 0.0
    return row


UNIFORM = [1 / 3, 1 / 3, 1 / 3]


@pytest.mark.parametrize(
    ("infinite", "chosen"),
    [((), ELO), ((ELO,), POISSON), ((ELO, POISSON), DIXON_COLES), (MODEL_IDS, None)],
    ids=["exact tie", "first infinite", "two infinite", "all infinite"],
)
def test_ties_and_infinite_losses_through_the_whole_procedure(
    holdout_at, monkeypatch, infinite, chosen
):
    project = holdout_at("opened")
    replace_forecasts(
        monkeypatch,
        project,
        lambda m, outcome, i: certain_miss(outcome) if m in infinite and i == 3 else UNIFORM,
    )
    project.forecast()
    project.publish()
    project.score()
    record = load_json(project.file(h.RESULT))
    assert record["choice"]["model_id"] == chosen
    assert record["choice"]["status"] == ("no_model_chosen" if chosen is None else "chosen")
    finite = [m for m in MODEL_IDS if m not in infinite]
    assert record["choice"]["tied_model_ids"] == (finite if len(finite) > 1 else [])
    for model_id in infinite:
        evaluation = record["evaluations"][model_id]
        assert evaluation["overall"]["log_loss"] == "+inf"
        assert len(evaluation["infinite_log_loss_match_ids"]) == 1
    for d in record["differences"]:
        expected = "not_comparable" if {d["first"], d["second"]} & set(infinite) else "comparable"
        assert d["metrics"]["log_loss"]["status"] == expected
        assert d["metrics"]["rps"]["status"] == "comparable"
    assert h.verify_holdout(project.ws.experiments).ok
    text = h.holdout_report(project.ws.experiments)
    assert ("No model was chosen" in text) == (chosen is None)
    assert ("not comparable" in text) == bool(infinite)
    project.publish()
    h.recheck_holdout(project.ws, project.hash(h.OPENING))


# --- Scoring once, reporting and verification ---


def test_scores_equal_an_independent_calculation(holdout_at):
    project = holdout_at("scored")
    record = load_json(project.file(h.RESULT))
    outcome = results_of(project).set_index("match_id")
    losses = {}
    for model_id in MODEL_IDS:
        table = pd.read_parquet(project.table_path(model_id)).set_index("match_id")
        values = []
        for match_id, row in table.iterrows():
            home, away = outcome.loc[match_id, ["home_goals", "away_goals"]].astype(int)
            column = "p_home" if home > away else "p_draw" if home == away else "p_away"
            values.append(-math.log(row[column]))
        losses[model_id] = math.fsum(values) / 24
        stored = record["evaluations"][model_id]["overall"]["log_loss"]
        assert stored == pytest.approx(losses[model_id], abs=1e-12)
    assert record["choice"]["model_id"] == min(losses, key=losses.get)
    assert len(record["differences"]) == 3
    for d in record["differences"]:
        expected = losses[d["first"]] - losses[d["second"]]
        assert d["metrics"]["log_loss"]["mean_difference"] == pytest.approx(expected, abs=1e-12)
        assert set(d["metrics"]["log_loss"]["by_season"]) == set(h.HOLDOUT_SEASONS)
    assert "interval" not in str(record["differences"])
    assert "not show that the chosen model is truly best" in record["meaning"]


def test_scoring_happens_once(holdout_at):
    project = holdout_at("scored")
    before = project.evidence()
    refuses(project.score, "already scored")
    refuses(project.forecast, "already scored")
    project.file(h.RESULT).unlink()
    project.publish()
    refuses(project.score, "already completed.*result.json is in the history")
    assert set(before) - set(project.evidence()) == {"holdout/result.json"}


def test_an_interrupted_scoring_can_be_repeated(holdout_at, monkeypatch):
    project, whole = holdout_at("forecast"), holdout_at("scored")
    real = h.write_new
    monkeypatch.setattr(h, "write_new", lambda *a: (_ for _ in ()).throw(Interrupted))
    with pytest.raises(Interrupted):
        project.score()
    assert not project.file(h.RESULT).exists()
    monkeypatch.setattr(h, "write_new", real)
    project.score()
    a, b = load_json(project.file(h.RESULT)), load_json(whole.file(h.RESULT))
    assert a["choice"] == b["choice"]
    for model_id in MODEL_IDS:
        assert a["evaluations"][model_id]["overall"] == b["evaluations"][model_id]["overall"]


def test_recheck_reproduces_everything_and_writes_no_record(holdout_at):
    project = holdout_at("scored")
    before = project.evidence()
    h.recheck_holdout(project.ws, project.hash(h.OPENING))
    assert project.evidence() == before


def change_result(record, target):
    evaluations = record["evaluations"]
    if target == "choice":
        others = [m for m in MODEL_IDS if m != record["choice"]["model_id"]]
        record["choice"]["model_id"] = others[0]
    elif target == "overall":
        evaluations[ELO]["overall"]["log_loss"] -= 0.5
    elif target == "difference":
        record["differences"][0]["metrics"]["log_loss"]["mean_difference"] += 0.1
    elif target == "pair":
        record["differences"].pop()
    elif target == "season":
        del evaluations[ELO]["by_season"]["2022-23"]
    elif target == "rule":
        record["rule"]["choose"] = "highest"
    elif target == "meaning":
        record["meaning"] = "The chosen model is the best."
    else:
        record["forecast_records"][ELO] = "0" * 64


@pytest.mark.parametrize(
    "target",
    ["choice", "overall", "difference", "pair", "season", "rule", "meaning", "forecast record"],
)
def test_verify_finds_an_inconsistent_result(holdout_at, target):
    project = holdout_at("scored")
    record = load_json(project.file(h.RESULT))
    change_result(record, target)
    save_json(project.file(h.RESULT), record)
    report = h.verify_holdout(project.ws.experiments)
    assert report.errors and all(e.startswith("holdout: ") for e in report.errors)
    refuses(lambda: h.holdout_report(project.ws.experiments), "do not verify")


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("freeze", "without a freeze"),
        ("opening", "without an opening"),
        ("forecast", "without all forecast records"),
        ("table", "does not match its recorded hash"),
        ("evidence", "evidence behind the freeze has changed"),
        ("extra", "unexpected entry"),
        ("fourth", "not a finalist"),
        ("not json", "not valid JSON"),
    ],
)
def test_verify_finds_damaged_stores(holdout_at, damage, message):
    project = holdout_at("scored")
    folder = project.ws.folder
    if damage in ("freeze", "opening"):
        (folder / f"{damage}.json").unlink()
    elif damage == "forecast":
        shutil.rmtree(project.record_path(ELO).parent)
    elif damage == "table":
        project.table_path(ELO).write_bytes(b"x")
    elif damage == "evidence":
        path = project.ws.experiments / "selections" / "elo-selection-v1.json"
        path.write_bytes(path.read_bytes() + b"\n")
    elif damage == "extra":
        (folder / "notes.txt").write_text("x", "utf-8")
    elif damage == "fourth":
        shutil.copytree(folder / "forecasts" / ELO, folder / "forecasts" / "base-rate")
    else:
        (folder / "freeze.json").write_text("{", "utf-8")
    errors = h.verify_holdout(project.ws.experiments).errors
    assert any(message in e for e in errors), errors


def test_verify_works_without_the_local_forecast_files(holdout_at):
    """As in a fresh clone, where only the committed records exist."""
    project = holdout_at("scored")
    for model_id in MODEL_IDS:
        project.table_path(model_id).unlink()
    report = h.verify_holdout(project.ws.experiments)
    assert report.ok and len(report.warnings) == 3


# --- Commands ---


def test_the_commands_from_freeze_to_result(holdout_at, monkeypatch, capsys):
    project = holdout_at("closed")
    monkeypatch.setattr(holdout_commands, "_workspace", lambda: project.ws)

    def run(*arguments, code=0):
        assert cli.main(["holdout", *arguments]) == code
        captured = capsys.readouterr()
        return captured.out if code == 0 else captured.err

    before = project.evidence()
    assert "closed" in run("verify")
    assert "Not published yet" in run("freeze")
    approval = ["--approved-by", "Invented Owner", "--approval", "invented"]
    frozen = ["--freeze-sha256", project.hash(h.FREEZE)]
    confirm = ["--confirm", h.CONFIRMATION]
    assert "not published" in run("open", *frozen, *approval, *confirm, code=1)
    project.publish()
    assert "confirm with exactly" in run("open", *frozen, *approval, "--confirm", "y", code=1)
    run("open", *frozen, *approval, *confirm)
    project.publish()
    assert "already opened" in run("open", *frozen, *approval, *confirm, code=1)
    opened = ["--opening-sha256", project.hash(h.OPENING)]
    text = run("forecast", *opened)
    assert "Nothing was scored" in text and "loss" not in text
    assert "0 of 3" not in run("verify")
    assert "not published" in run("score", *opened, code=1)
    assert "no result yet" in run("show", code=1)
    project.publish()
    assert "Chosen by the frozen rule" in run("score", *opened)
    project.publish()
    assert "reproduced exactly" in run("recheck", *opened)
    assert "| both |" in run("show")
    text = run("verify")
    assert "Stage: scored" in text and "still describes" in text and "OK" in text
    store = ["--experiments-dir", str(project.ws.experiments)]
    assert cli.main(["runs", "verify", *store]) == 0
    capsys.readouterr()
    save_json(project.file(h.RESULT), {"broken": True})
    assert cli.main(["runs", "verify", *store]) == 1
    assert "holdout: result.json" in capsys.readouterr().err
    after = project.evidence()
    assert {k: after[k] for k in before} == before


def test_the_holdout_records_are_not_ordinary_runs(holdout_at):
    project = holdout_at("scored")
    report = verify(project.ws.experiments)
    assert report.ok, report.errors
    assert "holdout" not in (project.ws.experiments / "index.csv").read_text("utf-8")


# --- The extracted forecasting step ---


@pytest.mark.parametrize("model_id", MODEL_IDS)
def test_the_driver_still_gives_the_same_run(holdout_at, model_id):
    """`run_walk_forward` equals its forecasting step plus the unchanged scoring functions."""
    data = load_validation_data(holdout_at("closed").ws.processed)
    scope = build_scope(data, ["2011-12", "2012-13"])
    model = create_model(model_id, None)
    run = run_walk_forward(model, data, scope, run_id="same-run")
    table, dates = h.forecast_by_date(model, data, scope, "same-run")
    pd.testing.assert_frame_equal(run.forecasts.frame(), table.frame())
    assert run.dates == dates
    again = evaluate(h.align(table, scope, data), data, manifest=run.manifest)
    assert again.to_record() == run.result.to_record()
