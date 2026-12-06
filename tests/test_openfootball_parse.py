import json

import pandas as pd
import pytest
from conftest import round_robin

from pla.ingest.base import IngestError, RawFile
from pla.ingest.openfootball import OpenFootballAdapter, make_match_id, season_range
from pla.teams import load_aliases


def parse(doc, configs, season="2020-21"):
    raw = RawFile(
        "openfootball", season, "http://x", json.dumps(doc).encode(), "2026-01-01T00:00:00+00:00"
    )
    return OpenFootballAdapter().parse(raw, load_aliases(configs / "team_aliases.csv"))


def test_complete_round_robin_parses(configs):
    p = parse(round_robin(), configs)
    assert len(p.matches) == 12 and len(p.results) == 12
    assert p.matches["home_team_id"].notna().all()
    assert set(p.matches["status"]) == {"finished"}


def test_scores_are_not_in_match_table(configs):
    p = parse(round_robin(), configs)
    assert not any("goal" in c for c in p.matches.columns)


def test_timestamps_are_never_invented(configs):
    p = parse(round_robin(), configs)
    assert p.matches["kickoff_local_time"].eq("15:00").all()
    assert p.matches["kickoff_timezone"].isna().all()
    assert p.matches["kickoff_utc"].isna().all()
    assert p.results["result_known_at_utc"].isna().all()


def test_missing_time_stays_missing(configs):
    doc = round_robin()
    del doc["matches"][0]["time"]
    p = parse(doc, configs)
    assert p.matches["kickoff_local_time"].isna().sum() == 1


def test_bare_list_score_is_full_time_only(configs):
    doc = round_robin()
    doc["matches"][0]["score"] = [2, 1]
    r = parse(doc, configs).results.iloc[0]
    assert (r.home_goals, r.away_goals) == (2, 1)
    assert pd.isna(r.ht_home_goals) and pd.isna(r.ht_away_goals)


def test_missing_half_time_is_null(configs):
    doc = round_robin()
    doc["matches"][0]["score"] = {"ft": [1, 0]}
    assert pd.isna(parse(doc, configs).results.iloc[0].ht_home_goals)


def test_unplayed_match_is_scheduled_without_result(configs):
    doc = round_robin()
    doc["matches"][0].pop("score")
    p = parse(doc, configs)
    assert (p.matches["status"] == "scheduled").sum() == 1
    assert len(p.results) == 11


def test_unknown_team_name_is_left_unresolved_not_guessed(configs):
    doc = round_robin()
    doc["matches"][0]["team1"] = "Mystery Rovers"
    p = parse(doc, configs)
    assert p.matches["home_team_id"].isna().sum() == 1


@pytest.mark.parametrize(
    "score, message",
    [
        ({"ft": [-1, 0]}, "negative"),
        ({"ft": [1, 0], "ht": [2, 0]}, "exceed"),
        ({"ht": [0, 0]}, "without full-time"),
        ({"ft": [1]}, "two integers"),
        ("1-0", "unrecognised"),
    ],
)
def test_impossible_scores_raise(configs, score, message):
    doc = round_robin()
    doc["matches"][0]["score"] = score
    with pytest.raises(IngestError, match=message):
        parse(doc, configs)


def test_team_playing_itself_raises(configs):
    doc = round_robin()
    doc["matches"][0]["team2"] = doc["matches"][0]["team1"]
    with pytest.raises(IngestError, match="itself"):
        parse(doc, configs)


def test_bad_date_raises(configs):
    doc = round_robin()
    doc["matches"][0]["date"] = "15/08/2020"
    with pytest.raises(IngestError, match="date"):
        parse(doc, configs)


def test_match_id_is_stable():
    a = make_match_id("2020-21", "2020-08-15", "A", "B")
    assert a == make_match_id("2020-21", "2020-08-15", "A", "B")
    assert a != make_match_id("2020-21", "2020-08-15", "B", "A")


def test_season_range():
    assert season_range("2018-19:2020-21") == ["2018-19", "2019-20", "2020-21"]
    assert season_range("1999-00") == ["1999-00"]
    with pytest.raises(ValueError):
        season_range("2020-22")
    with pytest.raises(ValueError):
        season_range("2021-22:2019-20")
