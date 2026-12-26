"""Date overrides (decision D-021). Synthetic data only, plus a structural check of the
project's own override file (no provider data, no network)."""

import csv
import json

import pandas as pd
import pytest
from conftest import round_robin

from pla import paths
from pla.corrections import (
    DATE_OVERRIDE_COLUMNS,
    OverrideError,
    apply_date_overrides,
    load_date_overrides,
)
from pla.ingest.base import RawFile
from pla.ingest.openfootball import OpenFootballAdapter
from pla.pipeline import DateIntegrityError, ingest, validate_and_publish
from pla.teams import load_aliases


def parsed(doc, configs, season="2020-21"):
    raw = RawFile("openfootball", season, "http://x", json.dumps(doc).encode(), "t")
    return raw, OpenFootballAdapter().parse(raw, load_aliases(configs / "team_aliases.csv"))


def override_for(row, raw_sha, corrected, **changes):
    ov = {
        "match_id": row["match_id"],
        "provider": "openfootball",
        "season": row["season"],
        "source_record_id": row["source_record_id"],
        "home_team_name_raw": row["home_team_name_raw"],
        "away_team_name_raw": row["away_team_name_raw"],
        "raw_file_sha256": raw_sha,
        "original_date": str(row["match_date"]),
        "corrected_date": corrected,
        "source_url": "https://example.org/match/1",
        "verification_note": "synthetic",
        "verified_on": "2026-12-06",
        "checked_by": "Tester",
    }
    ov.update(changes)
    return pd.DataFrame([ov], columns=list(DATE_OVERRIDE_COLUMNS))


def apply(matches, overrides, raw):
    return apply_date_overrides(
        matches, overrides, provider="openfootball", season=raw.season, raw_sha256=raw.sha256
    )


def test_only_the_listed_date_changes(configs):
    raw, p = parsed(round_robin(), configs)
    target = p.matches.iloc[3]
    out, applied = apply(p.matches, override_for(target, raw.sha256, "2020-08-30"), raw)

    assert applied == [target["match_id"]]
    assert list(out["match_id"]) == list(p.matches["match_id"])  # every id unchanged
    changed = out["match_date"].astype(str) != p.matches["match_date"].astype(str)
    assert list(out.loc[changed, "match_id"]) == [target["match_id"]]
    assert str(out.loc[changed, "match_date"].iloc[0]) == "2020-08-30"
    # The source value is kept, and the flag marks exactly the corrected row.
    assert list(out["match_date_source"].astype(str)) == list(p.matches["match_date"].astype(str))
    assert list(out.loc[out["date_override_applied"], "match_id"]) == [target["match_id"]]
    # Every other column of every row is identical.
    same = out.drop(columns=["match_date", "match_date_source", "date_override_applied"])
    pd.testing.assert_frame_equal(same, p.matches.drop(columns=["match_date"]))
    pd.testing.assert_frame_equal(out[~changed][p.matches.columns], p.matches[~changed])


def test_no_overrides_adds_columns_and_changes_nothing(configs):
    raw, p = parsed(round_robin(), configs)
    out, applied = apply(p.matches, load_date_overrides(configs / "absent.csv"), raw)
    assert applied == [] and not out["date_override_applied"].any()
    pd.testing.assert_frame_equal(out[p.matches.columns], p.matches)


def test_overrides_for_other_seasons_or_providers_are_ignored(configs):
    raw, p = parsed(round_robin(), configs)
    ov = override_for(p.matches.iloc[0], raw.sha256, "2020-08-30", season="2021-22")
    ov = pd.concat([ov, override_for(p.matches.iloc[1], raw.sha256, "2020-08-30", provider="x")])
    _, applied = apply(p.matches, ov, raw)
    assert applied == []


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"raw_file_sha256": "0" * 64}, "source file has changed"),
        ({"original_date": "2020-08-16"}, "override was written for 2020-08-16"),
        ({"home_team_name_raw": "Someone Else"}, "home_team_name_raw"),
        ({"away_team_name_raw": "Someone Else"}, "away_team_name_raw"),
        ({"source_record_id": "2020-21/99"}, "source_record_id"),
        ({"match_id": "m_000000000000"}, "match_id not found"),
    ],
)
def test_override_that_no_longer_matches_its_source_is_refused(configs, changes, message):
    raw, p = parsed(round_robin(), configs)
    with pytest.raises(OverrideError, match=message):
        apply(p.matches, override_for(p.matches.iloc[0], raw.sha256, "2020-08-30", **changes), raw)


def test_obsolete_override_is_refused_with_reason(configs):
    raw, p = parsed(round_robin(), configs)
    row = p.matches.iloc[0]
    ov = override_for(row, raw.sha256, str(row["match_date"]), original_date="2019-08-15")
    with pytest.raises(OverrideError, match="obsolete"):
        apply(p.matches, ov, raw)


def write_overrides(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(DATE_OVERRIDE_COLUMNS)
        w.writerows(rows)


GOOD = [
    "m_1",
    "openfootball",
    "2020-21",
    "2020-21/0",
    "A",
    "B",
    "a" * 64,
    "2019-08-15",
    "2020-08-15",
    "https://example.org/1",
    "note",
    "2026-12-06",
    "Tester",
]


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ({6: "abc123"}, "full 64-character SHA-256"),
        ({8: "2019-08-15"}, "corrected_date equals original_date"),
        ({8: "15/08/2020"}, "not a YYYY-MM-DD date"),
        ({10: " "}, "empty"),
        ({9: "http://example.org"}, "https://"),
    ],
)
def test_malformed_override_file_is_refused(tmp_path, bad, message):
    row = list(GOOD)
    for i, v in bad.items():
        row[i] = v
    write_overrides(tmp_path / "o.csv", [row])
    with pytest.raises(OverrideError, match=message):
        load_date_overrides(tmp_path / "o.csv")


def test_duplicate_override_is_refused(tmp_path):
    write_overrides(tmp_path / "o.csv", [GOOD, GOOD])
    with pytest.raises(OverrideError, match="more than once"):
        load_date_overrides(tmp_path / "o.csv")


def test_wrong_columns_are_refused(tmp_path):
    (tmp_path / "o.csv").write_text("match_id,corrected_date\nm_1,2020-01-01\n", encoding="utf-8")
    with pytest.raises(OverrideError, match="columns must be exactly"):
        load_date_overrides(tmp_path / "o.csv")


def shifted_block_season(season="2019-20"):
    """A season whose last two rounds are dated a year early, like the 2019/20 source."""
    doc = round_robin(season)
    for m in doc["matches"]:
        if m["round"] in ("Matchday 5", "Matchday 6"):
            y, rest = m["date"].split("-", 1)
            m["date"] = f"{int(y) - 1}-{rest}"
    return doc


def test_block_error_stops_publication_until_overrides_fix_it(tmp_path, configs, fake_fetcher):
    doc = shifted_block_season()
    data = tmp_path / "data"
    fetch = fake_fetcher({"2019-20": doc})
    ingest("openfootball", ["2019-20"], fetcher=fetch, data_dir=data, configs=configs)
    with pytest.raises(DateIntegrityError, match="date errors"):
        validate_and_publish("openfootball", data_dir=data, configs=configs)
    report = json.loads((data / "processed" / "validation_report.json").read_text("utf-8"))
    checks = {f["check"] for f in report["seasons"][0]["date_findings"] if f["level"] == "error"}
    assert {"season_window", "before_opening_round", "after_final_round"} <= checks
    assert not (data / "processed" / "match.parquet").exists()

    # Write overrides for the four shifted matches, verified against the cached raw file.
    interim = pd.read_parquet(data / "interim" / "openfootball_match.parquet")
    raw_sha = interim["raw_file_hash"].iloc[0]
    rows = []
    for _, r in interim[interim["round"].isin(["Matchday 5", "Matchday 6"])].iterrows():
        src = str(r["match_date"])
        rows.append(
            [r["match_id"], "openfootball", "2019-20", r["source_record_id"],
             r["home_team_name_raw"], r["away_team_name_raw"], raw_sha, src,
             f"{int(src[:4]) + 1}{src[4:]}", "https://example.org/m", "synthetic",
             "2026-12-06", "Tester"]
        )  # fmt: skip
    write_overrides(configs / "date_overrides.csv", rows)
    before = interim.set_index("match_id")

    summary = ingest("openfootball", ["2019-20"], fetcher=fetch, data_dir=data, configs=configs)
    assert summary.date_overrides_applied == 4 and summary.downloaded == []
    report = validate_and_publish("openfootball", data_dir=data, configs=configs)
    assert report.totals["date_errors"] == 0 and report.totals["date_overrides_applied"] == 4
    after = pd.read_parquet(data / "processed" / "match.parquet").set_index("match_id")
    assert sorted(after.index) == sorted(before.index)  # same ids, nothing added or lost
    changed = after.index[after["date_override_applied"]]
    assert sorted(changed) == sorted(r[0] for r in rows)
    assert (after.loc[changed, "match_date_source"].astype(str) == before.loc[changed, "match_date"]
            .astype(str)).all()  # fmt: skip
    unchanged = after.index.difference(changed)
    # ingested_at_utc records when each ingest ran, so it may differ between the two.
    cols = [c for c in before.columns if c not in ("match_date", "ingested_at_utc")]
    pd.testing.assert_frame_equal(
        after.loc[unchanged, cols].sort_index(), before.loc[unchanged, cols].sort_index()
    )
    assert (
        after.loc[unchanged, "match_date"].astype(str)
        == before.loc[unchanged, "match_date"].astype(str)
    ).all()


def test_project_override_file_is_complete_and_consistent():
    """The committed override file: 66 documented 2019/20 corrections, one source file."""
    ov = load_date_overrides(paths.CONFIGS / "date_overrides.csv")
    assert len(ov) == 66 and ov["match_id"].is_unique
    assert set(ov["provider"]) == {"openfootball"} and set(ov["season"]) == {"2019-20"}
    assert ov["raw_file_sha256"].nunique() == 1 and len(ov["raw_file_sha256"].iloc[0]) == 64
    assert ov["original_date"].str.startswith("2019-07-").all()
    assert ov["corrected_date"].str.startswith("2020-07-").all()
    assert ov["source_url"].str.startswith("https://www.premierleague.com/en/match/").all()
    assert ov["source_url"].is_unique
    assert set(ov["checked_by"]) == {"Jaq Steele"} and set(ov["verified_on"]) == {"2026-12-06"}
    assert (ov["source_record_id"].str.split("/").str[1].astype(int).between(314, 379)).all()


def test_reverification_record_agrees_with_override_file():
    """The 2026-12-06 re-check of every override, kept in docs/verification/."""
    from datetime import datetime

    ov = load_date_overrides(paths.CONFIGS / "date_overrides.csv").set_index("match_id")
    rec = pd.read_csv(
        paths.REPO_ROOT / "docs" / "verification" / "2026-12-06_2019-20_date_reverification.csv",
        dtype=str,
        keep_default_na=False,
    ).set_index("match_id")
    assert sorted(rec.index) == sorted(ov.index) and rec.index.is_unique
    assert set(rec["result"]) == {"verified"} and set(rec["bare_url_http_status"]) == {"200"}
    assert set(rec["official_season"]) == {"2019/2020"}
    for mid, row in rec.iterrows():
        shown = datetime.strptime(row["match_info_kickoff_displayed"].split(", ")[0], "%a %d %B %Y")
        assert shown.date().isoformat() == ov.loc[mid, "corrected_date"], mid
        assert f"/match/{row['official_match_id']}/" in ov.loc[mid, "source_url"], mid
        assert f"Matchweek {row['official_matchweek']})" in ov.loc[mid, "verification_note"], mid
