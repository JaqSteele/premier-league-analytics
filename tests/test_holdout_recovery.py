"""Rechecking only the published result, and the states of scoring (D-060, D-070).

Invented projects only. The recovery tests stop scoring at every point where a crash would leave
different files behind.
"""

import argparse
import json

import pytest
from holdout_helpers import git, refuses
from stage_c_helpers import load_json, save_json

from pla import cli
from pla.experiments import holdout as h
from pla.experiments import holdout_commands


class Crash(BaseException):
    """Stands for a stopped process: not an ordinary error."""


def recheck(project):
    return h.recheck_holdout(project.ws, project.hash(h.OPENING))


def state(project):
    return h.scoring_state(project.ws.folder)


def prepared(project):
    return project.ws.folder / h.LOCAL / h.PREPARED


def edit_result(project, change=0.01):
    """Move one metric consistently, so that only the hashes or a recalculation can show it."""
    record = load_json(project.file(h.RESULT))
    evaluation = record["evaluations"]["elo"]
    for part in (evaluation["overall"], *evaluation["by_season"].values()):
        part["accuracy"] -= change
    for d in record["differences"]:
        if d["first"] == "elo":
            d["metrics"]["accuracy"]["mean_difference"] -= change
    save_json(project.file(h.RESULT), record)


def no_scoring(monkeypatch):
    monkeypatch.setattr(h, "evaluate", None)  # must not be called
    monkeypatch.setattr(h, "load_holdout_data", None)


# --- Recheck: only a result on the remote's main, unchanged, committed exactly once ---


def test_a_published_result_can_be_rechecked_repeatedly(holdout_at):
    project = holdout_at("scored")
    before = project.evidence()
    assert recheck(project)["choice"] == recheck(project)["choice"]
    assert project.evidence() == before


def test_an_unpublished_result_is_not_rechecked(holdout_at, monkeypatch):
    project = holdout_at("forecast")
    refuses(lambda: recheck(project), "result.json does not exist")
    project.score()
    no_scoring(monkeypatch)
    refuses(lambda: recheck(project), "result.json is not published on main")
    git(project.root, "add", "-A")
    git(project.root, "commit", "-q", "-m", "result, not pushed")
    refuses(lambda: recheck(project), "not the remote's main")
    git(project.root, "push", "-q", "origin", "main")
    monkeypatch.undo()
    monkeypatch.setenv(*h.THREADS)
    recheck(project)


@pytest.mark.parametrize("publish", [False, True], ids=["local", "published"])
def test_a_modified_result_is_not_rechecked(holdout_at, monkeypatch, publish):
    project = holdout_at("scored")
    edit_result(project)
    if publish:
        project.publish()
    no_scoring(monkeypatch)
    message = "committed once and never changed" if publish else "stored record was changed"
    refuses(lambda: recheck(project), message)


def test_a_result_deleted_and_restored_in_the_history_is_not_rechecked(holdout_at, monkeypatch):
    project = holdout_at("scored")
    kept = project.file(h.RESULT).read_bytes()
    project.file(h.RESULT).unlink()
    no_scoring(monkeypatch)
    refuses(lambda: recheck(project), "stored record was changed")
    project.publish()
    refuses(lambda: recheck(project), "result.json does not exist")
    project.file(h.RESULT).write_bytes(kept)
    project.publish()
    refuses(lambda: recheck(project), "committed once and never changed")


def test_a_result_replaced_before_its_only_publication_is_not_rechecked(holdout_at, monkeypatch):
    """Git sees one ordinary commit here; the journal knows the original result."""
    project = holdout_at("forecast")
    project.score()
    edit_result(project)
    assert state(project) == "evidence missing"
    assert any("result is missing or changed" in e for e in verify_errors(project))
    project.publish()
    no_scoring(monkeypatch)
    refuses(lambda: recheck(project), "result is missing or changed")


def test_without_the_journal_a_recalculation_finds_the_replaced_result(holdout_at):
    """As in another clone, where the local journal does not exist."""
    project = holdout_at("forecast")
    project.score()
    edit_result(project)
    (project.ws.folder / h.LOCAL / h.JOURNAL).unlink()
    assert not verify_errors(project)
    project.publish()
    refuses(lambda: recheck(project), "recalculated values differ: .*evaluations")


def test_a_result_of_other_records_is_not_rechecked(holdout_at, monkeypatch):
    project = holdout_at("forecast")
    project.score()
    record = load_json(project.file(h.RESULT))
    record["opening"]["sha256"] = "0" * 64
    save_json(project.file(h.RESULT), record)
    (project.ws.folder / h.LOCAL / h.JOURNAL).unlink()
    project.publish()
    no_scoring(monkeypatch)
    refuses(lambda: recheck(project), "result of other records")


def verify_errors(project):
    return h.verify_holdout(project.ws.experiments).errors


# --- State "interrupted": no result was ready, so scoring may run again ---


def test_scoring_stopped_during_the_calculation_can_run_again(holdout_at, monkeypatch):
    project, whole = holdout_at("forecast"), holdout_at("scored")
    assert state(project) == "not started"
    real = h.evaluate

    def crash(*args, **kwargs):
        raise Crash

    monkeypatch.setattr(h, "evaluate", crash)
    with pytest.raises(Crash):
        project.score()
    assert state(project) == "interrupted" and not prepared(project).exists()
    monkeypatch.setattr(h, "evaluate", real)
    project.score()
    a, b = load_json(project.file(h.RESULT)), load_json(whole.file(h.RESULT))
    assert {k: a[k] for k in ("choice", "evaluations", "differences")} == {
        k: b[k] for k in ("choice", "evaluations", "differences")
    }
    assert state(project) == "scored"


def stop_journal_at(monkeypatch, event):
    real = h._journal

    def journal(ws, name, **facts):
        if name == event:
            raise Crash
        real(ws, name, **facts)

    monkeypatch.setattr(h, "_journal", journal)
    return real


def test_a_crash_before_the_journal_entry_is_an_interruption(holdout_at, monkeypatch):
    project = holdout_at("forecast")
    real = stop_journal_at(monkeypatch, h.RESULT_READY)
    with pytest.raises(Crash):
        project.score()
    monkeypatch.setattr(h, "_journal", real)
    assert prepared(project).exists() and not project.file(h.RESULT).exists()
    assert state(project) == "interrupted"
    project.score()
    assert state(project) == "scored" and not prepared(project).exists()


def test_other_scores_from_an_interrupted_attempt_stop_the_procedure(holdout_at, monkeypatch):
    project = holdout_at("forecast")
    real = stop_journal_at(monkeypatch, h.RESULT_READY)
    with pytest.raises(Crash):
        project.score()
    monkeypatch.setattr(h, "_journal", real)
    prepared(project).rename(project.file(h.RESULT))
    edit_result(project)
    project.file(h.RESULT).rename(prepared(project))
    kept = prepared(project).read_bytes()
    refuses(project.score, "interrupted attempt had other scores")
    assert prepared(project).read_bytes() == kept and not project.file(h.RESULT).exists()


# --- State "result ready": the saved result is completed, and nothing is scored again ---


def stop_before_the_move(project, monkeypatch):
    real = h.os.rename

    def rename(source, target):
        if str(target) == str(project.file(h.RESULT)):
            raise Crash
        return real(source, target)

    monkeypatch.setattr(h.os, "rename", rename)
    with pytest.raises(Crash):
        project.score()
    monkeypatch.setattr(h.os, "rename", real)


def test_a_ready_result_is_completed_without_scoring_again(holdout_at, monkeypatch):
    project = holdout_at("forecast")
    stop_before_the_move(project, monkeypatch)
    assert state(project) == "result ready"
    ready = prepared(project).read_bytes()
    report = h.verify_holdout(project.ws.experiments)
    assert report.ok and any("complete the saved result" in w for w in report.warnings)
    refuses(project.forecast, "run score to complete")
    no_scoring(monkeypatch)
    project.score()
    assert project.file(h.RESULT).read_bytes() == ready and state(project) == "scored"
    assert project.journal().count(h.RESULT_READY) == 1


@pytest.mark.parametrize("damage", ["deleted", "changed"])
def test_a_damaged_ready_result_is_never_recalculated(holdout_at, monkeypatch, damage):
    project = holdout_at("forecast")
    stop_before_the_move(project, monkeypatch)
    if damage == "deleted":
        prepared(project).unlink()
    else:
        prepared(project).write_bytes(prepared(project).read_bytes() + b"\n")
    assert state(project) == "evidence missing"
    no_scoring(monkeypatch)
    refuses(project.score, "already completed, but its original result is missing")
    refuses(project.forecast, "already completed")


# --- State "scored", then "evidence missing": never scored again ---


@pytest.mark.parametrize("finished", [True, False], ids=["finished", "stopped after the move"])
def test_a_deleted_unpublished_result_is_never_scored_again(holdout_at, monkeypatch, finished):
    project = holdout_at("forecast")
    if finished:
        project.score()
    else:
        real = stop_journal_at(monkeypatch, "score: finished")
        with pytest.raises(Crash):
            project.score()
        monkeypatch.setattr(h, "_journal", real)
    refuses(project.score, "already scored")
    kept = project.file(h.RESULT).read_bytes()
    project.file(h.RESULT).unlink()
    assert state(project) == "evidence missing"
    assert "evidence missing" in h.holdout_stage(project.ws.experiments)
    assert any("original result is missing" in e for e in verify_errors(project))
    reads = project.journal().count(h.RESULTS_READ)
    for action in (project.score, project.forecast, project.score):  # a refusal changes nothing
        refuses(action, "already completed, but its original result is missing")
    refuses(lambda: recheck(project), "does not exist")
    assert project.journal().count(h.RESULTS_READ) == reads
    # The exact original file may come back, for example from a backup, and is then published once.
    project.file(h.RESULT).write_bytes(kept)
    assert state(project) == "scored" and not verify_errors(project)
    project.publish()
    recheck(project)


def test_a_lost_journal_does_not_open_a_silent_second_scoring(holdout_at, monkeypatch):
    project = holdout_at("forecast")
    project.score()
    project.file(h.RESULT).unlink()
    (project.ws.folder / h.LOCAL / h.JOURNAL).unlink()
    no_scoring(monkeypatch)
    refuses(project.score, "earlier scoring cannot be ruled out")


def test_reading_the_holdout_also_rules_out_a_new_opening(holdout_at):
    """Even if the opening's own journal line is lost."""
    project = holdout_at("forecast")
    journal = project.ws.folder / h.LOCAL / h.JOURNAL
    lines = [x for x in journal.read_text("utf-8").splitlines() if "open: finished" not in x]
    journal.write_text("\n".join(lines) + "\n", "utf-8")
    refuses(lambda: h._no_evidence(project.ws, (h.OPENING,), "opened"), "opened")
    project.file(h.OPENING).unlink()
    seen = {json.loads(x)["event"] for x in lines}
    assert h.RESULTS_READ in seen and "open: finished" not in seen
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(h, "commits_touching", lambda *_: ())
        refuses(lambda: h._no_evidence(project.ws, (h.OPENING,), "opened"), "see the journal")


def test_a_line_cut_off_by_a_crash_does_not_damage_the_journal(holdout_at):
    project = holdout_at("forecast")
    path = project.ws.folder / h.LOCAL / h.JOURNAL
    before = h._events(project.ws.folder)
    path.write_bytes(path.read_bytes() + b'{"event": "score: res')
    assert h._events(project.ws.folder) == before
    h._journal(project.ws, "next")
    assert [e["event"] for e in h._events(project.ws.folder)][-1] == "next"
    assert len(h._events(project.ws.folder)) == len(before) + 1


# --- The approval chain on the command line ---

APPROVED_HASH = {
    "freeze": set(),
    "open": {"--freeze-sha256", "--approved-by", "--approval", "--confirm"},
    "forecast": {"--opening-sha256"},
    "score": {"--opening-sha256"},
    "recheck": {"--opening-sha256"},
    "verify": set(),
    "show": set(),
}


def test_each_command_requires_exactly_its_documented_approval(holdout_at, monkeypatch, capsys):
    parser = argparse.ArgumentParser()
    holdout_commands.add_parsers(parser.add_subparsers())
    group = parser._subparsers._group_actions[0].choices["holdout"]
    found = {
        name: {o for a in p._actions if a.required for o in a.option_strings}
        for name, p in group._subparsers._group_actions[0].choices.items()
    }
    assert found == APPROVED_HASH
    project = holdout_at("forecast")
    monkeypatch.setattr(holdout_commands, "_workspace", lambda: project.ws)
    wrong = ["--opening-sha256", project.hash(h.FREEZE)]  # the freeze hash is not enough
    for command in ("forecast", "score"):
        assert cli.main(["holdout", command, *wrong]) == 1
        assert "not the approved opening record" in capsys.readouterr().err
    assert not project.file(h.RESULT).exists()
