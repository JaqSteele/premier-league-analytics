"""Tests for scripts/validate_m1a_results.py using synthetic rows only (no network)."""

import csv
import hashlib
import importlib.util
import json
import sys

import pytest

from pla import paths

_spec = importlib.util.spec_from_file_location(
    "validate_m1a_results", paths.REPO_ROOT / "scripts" / "validate_m1a_results.py"
)
v = importlib.util.module_from_spec(_spec)
sys.modules["validate_m1a_results"] = v
_spec.loader.exec_module(v)

PL_URL = "https://www.premierleague.com/match/12345"
WIKI_URL = "https://en.wikipedia.org/w/index.php?title=2010%E2%80%9311_Premier_League&oldid=123"
SAMPLE_HEADER = ["sample_no", "match_id", *v.SAMPLE_FACT_COLUMNS, "verification_status"]


def sample_row(n, home="Wolverhampton Wanderers", away="Arsenal FC", score=(2, 1)):
    return {
        "sample_no": str(n),
        "match_id": f"m_{n:012d}",
        "season": "2010-11",
        "match_date": "2011-01-15",
        "home_team_raw": home,
        "away_team_raw": away,
        "home_team_id": "wolves",
        "away_team_id": "arsenal",
        "ft_home_goals": str(score[0]),
        "ft_away_goals": str(score[1]),
        "verification_status": "pending",
    }


def pending(n):
    row = dict.fromkeys(v.RESULTS_COLUMNS, "")
    row.update(sample_no=str(n), match_id=f"m_{n:012d}", verification_status="pending")
    return row


def confirmed(n, **changes):
    row = pending(n)
    row.update(
        verification_status="confirmed",
        primary_source="premierleague.com",
        primary_source_url=PL_URL,
        ref_match_date="2011-01-15",
        ref_home_team="Wolverhampton Wanderers FC",
        ref_away_team="Arsenal",
        ref_ft_home_goals="2",
        ref_ft_away_goals="1",
        checked_by="JS",
        checked_on="2026-12-07",
    )
    row.update(changes)
    return row


ALIASES = {}  # the default reference names match the sample's names after normalisation


def check(results, sample=None, expected_rows=None):
    sample = sample or [sample_row(i + 1) for i in range(len(results))]
    n = expected_rows if expected_rows is not None else len(sample)
    return v.validate(SAMPLE_HEADER, sample, v.RESULTS_COLUMNS, results, ALIASES, n)


def test_all_pending_is_valid():
    assert check([pending(1), pending(2), pending(3)]) == []


def test_confirmed_row_is_valid():
    assert check([confirmed(1), pending(2)]) == []


def test_discrepancy_with_correct_fields_is_valid():
    row = confirmed(
        1,
        verification_status="discrepancy",
        ref_ft_home_goals="3",
        ref_match_date="2011-01-16",
        discrepancy_fields="match_date;ft_home_goals",
        notes="Rearranged fixture; page shows the played date.",
    )
    assert check([row]) == []


def test_discrepancy_fields_must_match_actual_differences():
    row = confirmed(
        1, verification_status="discrepancy", ref_ft_home_goals="3", discrepancy_fields="match_date"
    )
    problems = check([row])
    assert any("do not match the actual differences ['ft_home_goals']" in p for p in problems)


def test_confirmed_with_a_difference_is_rejected():
    problems = check([confirmed(1, ref_ft_away_goals="0")])
    assert any("confirmed but reference values differ" in p for p in problems)


def test_discrepancy_without_any_difference_is_rejected():
    problems = check([confirmed(1, verification_status="discrepancy")])
    assert any("no reference value differs" in p for p in problems)


def test_swapped_home_and_away_is_a_discrepancy():
    swapped = {"ref_home_team": "Arsenal", "ref_away_team": "Wolverhampton Wanderers"}
    problems = check([confirmed(1, **swapped)])
    assert any(
        "confirmed but reference values differ: ['away_team', 'home_team']" in p for p in problems
    )
    row = confirmed(
        1, verification_status="discrepancy", discrepancy_fields="home_team;away_team", **swapped
    )
    assert check([row]) == []


def test_a_different_club_from_the_sample_is_a_discrepancy():
    sample = [sample_row(1), sample_row(2, away="Chelsea FC")]
    sample[1]["away_team_id"] = "chelsea"
    row = confirmed(1, ref_away_team="Chelsea")  # a real club, but not the one in row 1
    problems = check([row, pending(2)], sample=sample)
    assert any("differ: ['away_team']" in p for p in problems)


@pytest.mark.parametrize(
    "displayed",
    ["WOLVERHAMPTON WANDERERS", "Wolverhampton Wanderers F.C.", "wolverhampton-wanderers"],
)
def test_spelling_variants_resolve_to_the_same_club(displayed):
    assert check([confirmed(1, ref_home_team=displayed)]) == []


def test_ampersand_and_and_are_equivalent():
    sample = [sample_row(1, home="Brighton & Hove Albion FC")]
    sample[0]["home_team_id"] = "brighton"
    for displayed in ("Brighton and Hove Albion", "Brighton & Hove Albion", "Brighton &amp Hove"):
        row = confirmed(1, ref_home_team=displayed)
        ok = check([row], sample=sample) == []
        assert ok is (displayed != "Brighton &amp Hove")  # a different string is not guessed


def test_team_id_is_not_accepted_as_a_reference_name():
    problems = check([confirmed(1, ref_home_team="wolves")])
    assert any("'wolves' is a team_id; record the name exactly as" in p for p in problems)


def test_unknown_name_is_rejected_until_explicitly_aliased():
    row = confirmed(1, ref_home_team="Wolves")  # a real short name, but not in the sample
    assert any("'Wolves' is not recognised" in p for p in check([row]))
    aliased = v.validate(
        SAMPLE_HEADER, [sample_row(1)], v.RESULTS_COLUMNS, [row], {"wolves": "wolves"}, 1
    )
    assert aliased == []


def test_alias_must_point_at_a_club_in_the_sample():
    problems = v.validate(
        SAMPLE_HEADER, [sample_row(1)], v.RESULTS_COLUMNS, [pending(1)], {"spurs": "tottenham"}, 1
    )
    assert any("'tottenham', which is not a club in the sample" in p for p in problems)


def test_alias_cannot_reassign_a_name_the_sample_uses_for_another_club():
    aliases = {"arsenal": "wolves"}
    problems = v.validate(
        SAMPLE_HEADER, [sample_row(1)], v.RESULTS_COLUMNS, [pending(1)], aliases, 1
    )
    assert any("the sample uses that name for 'arsenal'" in p for p in problems)


def test_clubs_that_normalise_alike_are_reported_not_merged():
    sample = [sample_row(1, home="Foo FC", away="AFC Foo")]
    sample[0]["home_team_id"], sample[0]["away_team_id"] = "foo", "foo-afc"
    problems = check([pending(1)], sample=sample)
    assert any("is shared by clubs 'foo' and 'foo-afc'" in p for p in problems)


def test_conflicting_alias_file_entries_are_reported(tmp_path):
    path = tmp_path / "aliases.csv"
    path.write_bytes(b"reference_name,team_id,notes\nWolves,wolves,\nWOLVES,arsenal,\n")
    aliases, problems = v.load_aliases(path)
    assert aliases == {"wolves": "wolves"}
    assert any("maps to two clubs" in p for p in problems)


def test_unable_to_verify_requires_notes():
    row = pending(1)
    row.update(verification_status="unable_to_verify", checked_by="JS", checked_on="2026-12-07")
    assert any("requires notes" in p for p in check([row]))
    row["notes"] = "No match page on premierleague.com; Wikipedia grid has no date."
    assert check([row]) == []


def test_missing_source_url_is_rejected():
    row = confirmed(1, primary_source="", primary_source_url="")
    problems = check([row])
    assert any("needs a source URL" in p for p in problems)
    assert any("why the primary source was not used" in p for p in problems)


def test_primary_url_must_be_on_premierleague_com():
    problems = check([confirmed(1, primary_source_url="https://example.com/match/1")])
    assert any("not on premierleague.com" in p for p in problems)


def test_wikipedia_needs_permanent_link_and_notes():
    row = confirmed(
        1, secondary_source="wikipedia", secondary_source_url="https://en.wikipedia.org/wiki/X"
    )
    problems = check([row])
    assert any("permanent revision link" in p for p in problems)
    assert any("which facts came from Wikipedia" in p for p in problems)
    row.update(secondary_source_url=WIKI_URL, notes="Date from Wikipedia; PL page omits it.")
    assert check([row]) == []


def test_wikipedia_alone_can_confirm_only_with_explanation():
    row = confirmed(
        1,
        primary_source="",
        primary_source_url="",
        secondary_source="wikipedia",
        secondary_source_url=WIKI_URL,
    )
    problems = check([row])
    assert any("why the primary source was not used" in p for p in problems)
    assert any("which facts came from Wikipedia" in p for p in problems)
    row["notes"] = "No PL match page for this fixture; all five facts from the Wikipedia revision."
    assert check([row]) == []


def test_pending_row_may_hold_notes_only():
    row = pending(1)
    row["notes"] = "premierleague.com unavailable on first attempt; retry."
    assert check([row]) == []
    row["checked_by"] = "JS"
    assert any("pending row has completed fields ['checked_by']" in p for p in check([row]))


def test_unable_to_verify_records_a_visited_url_but_does_not_require_one():
    row = pending(1)
    row.update(
        verification_status="unable_to_verify",
        checked_by="JS",
        checked_on="2026-12-07",
        notes="PL page shows the score but no date; no Wikipedia page gives the date.",
        primary_source="premierleague.com",
        primary_source_url=PL_URL,
        ref_ft_home_goals="2",
        ref_ft_away_goals="1",
    )
    assert check([row]) == []
    row["ref_ft_home_goals"] = "3"  # an established fact that differs must still be listed
    assert any("do not match the actual differences ['ft_home_goals']" in p for p in check([row]))


def test_secondary_url_without_source_name_is_rejected():
    row = confirmed(1, secondary_source_url=WIKI_URL, notes="x")
    assert any("filled together" in p for p in check([row]))


def test_pending_row_with_values_is_rejected():
    row = pending(1)
    row["ref_ft_home_goals"] = "2"
    assert any("pending row has completed fields" in p for p in check([row]))


def test_invalid_status_is_rejected():
    row = pending(1)
    row["verification_status"] = "match"
    assert any("invalid verification_status 'match'" in p for p in check([row]))


def test_duplicate_and_unknown_match_ids_are_rejected():
    results = [pending(1), pending(1), pending(9)]
    problems = check(results, sample=[sample_row(1), sample_row(2), sample_row(3)])
    assert any("appears 2 times" in p for p in problems)
    assert any("m_000000000009 is not in the sample" in p for p in problems)
    assert any("m_000000000002 is missing" in p for p in problems)


def test_sample_no_must_match():
    row = pending(1)
    row["sample_no"] = "7"
    assert any("does not match the sample" in p for p in check([row]))


def test_row_counts_are_enforced():
    problems = check([pending(1)], expected_rows=80)
    assert "sample has 1 rows, expected 80" in problems
    assert "results file has 1 rows, expected 80" in problems


def test_results_must_not_duplicate_sample_facts():
    header = [*v.RESULTS_COLUMNS, "match_date", "ft_home_goals"]
    problems = v.validate(SAMPLE_HEADER, [sample_row(1)], header, [pending(1)], {}, 1)
    assert any(
        "duplicates sample fact columns ['ft_home_goals', 'match_date']" in p for p in problems
    )


def test_invalid_formats_are_rejected():
    row = confirmed(1, ref_match_date="15/01/2011", ref_ft_home_goals="two", checked_on="today")
    problems = check([row])
    assert any("ref_match_date '15/01/2011' is not YYYY-MM-DD" in p for p in problems)
    assert any("ref_ft_home_goals 'two'" in p for p in problems)
    assert any("checked_on 'today'" in p for p in problems)


# ---------------------------------------------------------------- whole files


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=header, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def make_files(tmp_path, results):
    sample, meta, res, aliases = (tmp_path / n for n in ("s.csv", "m.json", "r.csv", "a.csv"))
    write_csv(sample, SAMPLE_HEADER, [sample_row(i + 1) for i in range(len(results))])
    digest = hashlib.sha256(sample.read_bytes()).hexdigest()
    meta.write_text(json.dumps({"sample": {"csv_sha256": digest}}), encoding="utf-8")
    write_csv(res, v.RESULTS_COLUMNS, results)
    aliases.write_text("reference_name,team_id,notes\n", encoding="utf-8")
    return sample, meta, res, aliases


def test_run_reads_files_without_modifying_them(tmp_path, monkeypatch):
    monkeypatch.setattr(v, "EXPECTED_ROWS", 2)
    files = make_files(tmp_path, [confirmed(1), pending(2)])
    before = [f.read_bytes() for f in files]
    problems, summary = v.run(*files)
    assert problems == [] and summary == {"confirmed": 1, "pending": 1}
    assert [f.read_bytes() for f in files] == before


def test_run_detects_a_changed_sample(tmp_path, monkeypatch):
    monkeypatch.setattr(v, "EXPECTED_ROWS", 1)
    sample, meta, res, aliases = make_files(tmp_path, [pending(1)])
    changed = sample.read_bytes().replace(b"2011-01-15", b"2011-01-16")
    sample.write_bytes(changed)
    problems, _ = v.run(sample, meta, res, aliases)
    assert any("the immutable sample has changed" in p for p in problems)


@pytest.mark.parametrize("name", ["Manchester City FC", "manchester city", "Manchester City"])
def test_team_normalisation(name):
    assert v.normalise_team(name) == "manchester city"
    assert v.normalise_team("Brighton & Hove Albion FC") == v.normalise_team(
        "Brighton and Hove Albion"
    )
