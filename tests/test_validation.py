import json

import yaml
from conftest import round_robin

from pla.ingest.base import RawFile
from pla.ingest.openfootball import OpenFootballAdapter
from pla.teams import load_aliases
from pla.validation.report import to_markdown, validate


def run(doc, configs):
    raw = RawFile("openfootball", "2020-21", "http://x", json.dumps(doc).encode(), "t")
    p = OpenFootballAdapter().parse(raw, load_aliases(configs / "team_aliases.csv"))
    cfg = yaml.safe_load((configs / "competition.yaml").read_text())
    return validate(p.matches, p.results, cfg).seasons[0]


def test_complete_season_has_no_issues(configs):
    s = run(round_robin(), configs)
    assert s.issues == []


def test_missing_fixture_is_reported(configs):
    doc = round_robin()
    dropped = doc["matches"].pop(0)
    s = run(doc, configs)
    assert s.matches_found == 11
    assert s.missing_fixtures == [
        f"{dropped['team1'].split()[0].lower()} v {dropped['team2'].split()[0].lower()}"
    ]
    assert any("11 matches found, 12 expected" in i for i in s.issues)


def test_duplicate_fixture_is_reported(configs):
    doc = round_robin()
    extra = dict(doc["matches"][0], date="2021-05-01")
    doc["matches"].append(extra)
    s = run(doc, configs)
    assert len(s.duplicate_fixtures) == 1 and s.matches_found == 13


def test_unresolved_name_is_reported_and_counted_as_a_team(configs):
    doc = round_robin()
    doc["matches"][0]["team1"] = "Mystery Rovers"
    s = run(doc, configs)
    assert s.unresolved_team_names == ["Mystery Rovers"]
    assert s.teams_found == 5  # the unknown name shows up as an extra team, not hidden


def test_missing_half_time_and_kickoff_counted(configs):
    doc = round_robin()
    doc["matches"][0]["score"] = [1, 1]
    del doc["matches"][1]["time"]
    s = run(doc, configs)
    assert s.missing_half_time == 1 and s.missing_kickoff_time == 1


def test_markdown_report_lists_issues(configs):
    doc = round_robin()
    doc["matches"].pop(0)
    raw = RawFile("openfootball", "2020-21", "http://x", json.dumps(doc).encode(), "t")
    p = OpenFootballAdapter().parse(raw, load_aliases(configs / "team_aliases.csv"))
    cfg = yaml.safe_load((configs / "competition.yaml").read_text())
    md = to_markdown(validate(p.matches, p.results, cfg))
    assert "missing fixtures" in md and "| 2020-21 | 11 / 12 |" in md
