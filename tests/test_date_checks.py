"""Structural date checks (decision D-022), on synthetic seasons only."""

from datetime import date, timedelta

import pandas as pd
import yaml
from conftest import round_robin

from pla import paths
from pla.validation.dates import check_season

TEAMS8 = [f"Team{c} FC" for c in "ABCDEFGH"]  # 14 rounds, enough for the far-early check


def frame(doc, season="2020-21"):
    rows = [
        {
            "match_id": f"m{i}",
            "match_date": date.fromisoformat(m["date"]),
            "round": m["round"],
            "home_key": m["team1"],
            "away_key": m["team2"],
        }
        for i, m in enumerate(doc["matches"])
    ]
    return pd.DataFrame(rows)


def findings(doc, season="2020-21", config=None):
    return check_season(frame(doc, season), season, config or {})


def by_level(fs, level):
    return {f.check for f in fs if f.level == level}


def move(doc, index, new_date):
    doc["matches"][index]["date"] = new_date.isoformat()
    return doc


def test_clean_synthetic_season_has_no_errors_or_warnings():
    fs = findings(round_robin())
    assert by_level(fs, "error") == set() and by_level(fs, "warning") == set()


def test_block_of_rounds_dated_a_year_early_is_an_error():
    doc = round_robin("2019-20")
    for m in doc["matches"]:
        if m["round"] in ("Matchday 5", "Matchday 6"):
            m["date"] = (date.fromisoformat(m["date"]) - timedelta(days=366)).isoformat()
    fs = findings(doc, "2019-20")
    errors = by_level(fs, "error")
    assert {"season_window", "before_opening_round", "after_final_round"} <= errors
    window = next(f for f in fs if f.check == "season_window")
    assert len(window.match_ids) == 4


def test_isolated_postponed_fixture_is_only_a_note():
    doc = round_robin(teams=TEAMS8)
    # A round-2 fixture played five weeks late, still before the final round.
    m = doc["matches"][5]
    assert m["round"] == "Matchday 2"
    move(doc, 5, date.fromisoformat(m["date"]) + timedelta(days=38))
    fs = findings(doc)
    assert by_level(fs, "error") == set() and by_level(fs, "warning") == set()
    note = next(f for f in fs if f.check == "rearranged")
    assert note.match_ids == ["m5"]


def test_fixture_brought_forward_many_rounds_is_a_warning():
    doc = round_robin(teams=TEAMS8)
    idx = next(i for i, m in enumerate(doc["matches"]) if m["round"] == "Matchday 13")
    # Dated in the week of round 2: before every match of rounds 1..3.
    move(doc, idx, date(2020, 8, 19))
    fs = findings(doc)
    assert "round_far_early" in by_level(fs, "warning")
    assert by_level(fs, "error") == set()  # brought forward, but not impossible


def test_same_day_clash_is_an_error():
    doc = round_robin()
    first = doc["matches"][0]
    other = next(
        i
        for i, m in enumerate(doc["matches"])
        if first["team1"] in (m["team1"], m["team2"]) and m["round"] == "Matchday 2"
    )
    move(doc, other, date.fromisoformat(first["date"]))
    fs = findings(doc)
    clash = [f for f in fs if f.check == "same_day_clash"]
    assert clash and clash[0].level == "error"
    assert sorted(clash[0].match_ids) == sorted(["m0", f"m{other}"])


def test_consecutive_days_is_a_warning_not_an_error():
    doc = round_robin()
    first = doc["matches"][0]
    other = next(
        i
        for i, m in enumerate(doc["matches"])
        if first["team1"] in (m["team1"], m["team2"]) and m["round"] == "Matchday 2"
    )
    move(doc, other, date.fromisoformat(first["date"]) + timedelta(days=1))
    fs = findings(doc)
    assert "consecutive_days" in by_level(fs, "warning")
    assert "same_day_clash" not in by_level(fs, "error")


def gap_season():
    """Rounds 4-6 played 80 days after round 3 (like the 2020 suspension)."""
    doc = round_robin()
    for m in doc["matches"]:
        if int(m["round"].split()[-1]) >= 4:
            m["date"] = (date.fromisoformat(m["date"]) + timedelta(days=80)).isoformat()
    return doc


def test_long_gap_is_a_warning():
    fs = findings(gap_season())
    gap = [f for f in fs if f.check == "long_gap"]
    assert len(gap) == 1 and gap[0].level == "warning" and "87 days" in gap[0].message
    assert by_level(fs, "error") == set()


def test_documented_long_gap_exception_silences_only_that_gap():
    config = {
        "date_checks": {
            "long_gap_exceptions": {"2020-21": [{"from": "2020-08-29", "to": "2020-11-24"}]}
        }
    }
    assert "long_gap" not in by_level(findings(gap_season(), config=config), "warning")
    # The same exception on a season without that gap is reported as stale.
    stale = findings(round_robin(), config=config)
    assert any("does not match a gap" in f.message for f in stale if f.check == "long_gap")


def test_match_after_the_final_round_is_an_error():
    doc = round_robin()
    move(doc, 0, date(2020, 10, 10))  # a round-1 fixture played after round 6 (19 Sept)
    fs = findings(doc)
    assert "after_final_round" in by_level(fs, "error")
    final = next(f for f in fs if f.check == "after_final_round")
    assert "m0" in final.match_ids


def test_missing_round_numbers_skip_round_checks_with_a_warning():
    doc = round_robin()
    doc["matches"][0]["round"] = "Play-off"
    fs = findings(doc)
    assert "round_unparsed" in by_level(fs, "warning")


def test_project_config_documents_the_2019_20_suspension():
    cfg = yaml.safe_load((paths.CONFIGS / "competition.yaml").read_text("utf-8"))
    exc = cfg["date_checks"]["long_gap_exceptions"]["2019-20"]
    assert [(str(e["from"]), str(e["to"])) for e in exc] == [("2020-03-09", "2020-06-17")]
    assert all(e.get("reason") for e in exc)


def round_dates(doc, rnd):
    return [i for i, m in enumerate(doc["matches"]) if m["round"] == f"Matchday {rnd}"]


def test_wholly_postponed_mid_season_round_is_only_rearranged():
    """Like 2022-23 Matchweek 7: every fixture of one round played weeks later, midweek."""
    doc = round_robin(teams=TEAMS8)  # 14 weekly rounds from Saturday 15 August 2020
    for i in round_dates(doc, 7):
        # Wednesday of round 11's week: at least three days from any other match.
        move(doc, i, date(2020, 10, 24) + timedelta(days=4))
    fs = findings(doc)
    assert by_level(fs, "error") == set() and by_level(fs, "warning") == set()
    # Known limitation: the round's median moves with it, so the "rearranged" note (which
    # measures distance from the round's own median) does not list a wholly moved round.
    assert not any(f.check == "rearranged" for f in fs)


def test_wholly_postponed_opening_round_does_not_flag_the_season():
    doc = round_robin()  # 6 weekly rounds from Saturday 15 August 2020
    for i in round_dates(doc, 1):
        move(doc, i, date(2020, 9, 2))  # Wednesday between rounds 3 and 4
    fs = findings(doc)
    assert by_level(fs, "error") == set() and by_level(fs, "warning") == set()


def test_early_block_still_caught_when_opening_round_is_postponed():
    doc = round_robin("2019-20")
    for i in round_dates(doc, 1):
        move(doc, i, date(2019, 9, 4))  # round 1 played late
    for i in round_dates(doc, 6):  # final round dated a year early
        move(doc, i, date(2018, 9, 21))
    fs = findings(doc, "2019-20")
    assert {"season_window", "before_opening_round", "after_final_round"} <= by_level(fs, "error")
    early = next(f for f in fs if f.check == "before_opening_round")
    assert sorted(early.match_ids) == sorted(f"m{i}" for i in round_dates(doc, 6))


def test_unparseable_round_label_skips_only_that_row():
    doc = round_robin()
    doc["matches"][2]["round"] = "Play-off"
    move(doc, 0, date(2020, 10, 10))  # a round-1 fixture after the final round
    fs = findings(doc)
    unparsed = next(f for f in fs if f.check == "round_unparsed")
    assert unparsed.match_ids == ["m2"] and "Play-off" in unparsed.message
    assert "after_final_round" in by_level(fs, "error")  # still checked for other rows


def test_season_window_default_and_override():
    doc = round_robin(start=date(2020, 7, 18))  # season starts in July
    default = next(f for f in findings(doc) if f.check == "season_window")
    assert default.level == "error" and len(default.match_ids) == 4
    config = {"date_checks": {"season_window_overrides": {"2020-21": {"start": "07-15"}}}}
    assert "season_window" not in by_level(findings(doc, config=config), "error")
    # The override applies only to its season; the default still governs others.
    other = round_robin("2021-22", start=date(2021, 7, 18))
    assert "season_window" in by_level(findings(other, "2021-22", config=config), "error")
