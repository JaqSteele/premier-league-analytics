"""Per-season result publication (D-036). Synthetic data only."""

import json

import pandas as pd
import pytest
from conftest import round_robin
from league_helpers import league

from pla.pipeline import ingest, validate_and_publish
from pla.schema import TABLES
from pla.store import partitions
from pla.store.partitions import (
    BY_SEASON_DIR,
    PartitionError,
    publish_results_by_season,
    read_manifest,
    season_file,
)


def frames():
    """All-season matches and all results (including locked seasons), as `pla validate` has."""
    matches, dev_results, final_results = league()
    results = pd.concat([dev_results, final_results], ignore_index=True)
    results = results.assign(ht_home_goals=0, ht_away_goals=0, source="synthetic")
    return matches, results


@pytest.fixture
def processed(tmp_path):
    directory = tmp_path / "processed"
    directory.mkdir()
    matches, _ = frames()
    matches.to_parquet(directory / "match.parquet", index=False)
    return directory


def test_one_file_per_season_with_the_combined_schema(processed):
    matches, results = frames()
    directory = publish_results_by_season(results, matches, processed)
    assert directory == processed / BY_SEASON_DIR
    seasons = sorted(set(matches["season"]))
    assert sorted(p.name for p in directory.glob("*.parquet")) == [f"{s}.parquet" for s in seasons]
    season_of = matches.set_index("match_id")["season"]
    seen = []
    for season in seasons:
        part = pd.read_parquet(season_file(directory, season))
        assert list(part.columns) == list(results.columns)
        assert set(part["match_id"].map(season_of)) <= {season}
        assert list(part["match_id"]) == sorted(part["match_id"])
        seen.extend(part["match_id"])
    assert sorted(seen) == sorted(results["match_id"])


def test_manifest_records_rows_hashes_and_the_match_table(processed):
    matches, results = frames()
    directory = publish_results_by_season(results, matches, processed)
    manifest = read_manifest(directory)
    assert manifest["format"] == "pla.results-by-season/1"
    assert manifest["columns"] == list(results.columns)
    assert manifest["match_table_sha256"] == partitions.sha256_file(processed / "match.parquet")
    for season, entry in manifest["seasons"].items():
        path = season_file(directory, season)
        assert entry == {
            "file": path.name,
            "rows": len(pd.read_parquet(path)),
            "sha256": partitions.sha256_file(path),
        }


def test_seasons_without_results_get_an_empty_file(processed):
    matches, results = frames()
    first = matches["season"].min()
    ids = set(matches.loc[matches["season"] == first, "match_id"])
    directory = publish_results_by_season(
        results[~results["match_id"].isin(ids)], matches, processed
    )
    assert read_manifest(directory)["seasons"][first]["rows"] == 0
    assert pd.read_parquet(season_file(directory, first)).empty


def test_publication_is_deterministic(processed):
    matches, results = frames()
    first = read_manifest(publish_results_by_season(results, matches, processed))
    second = read_manifest(
        publish_results_by_season(results.sample(frac=1, random_state=1), matches, processed)
    )
    assert first == second


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda m, r: (m, pd.concat([r, r.iloc[:1]])), "duplicate result rows"),
        (lambda m, r: (pd.concat([m, m.iloc[:1]]), r), "duplicate match_id"),
        (lambda m, r: (m, pd.concat([r, r.iloc[:1].assign(match_id="ghost")])), "without a match"),
    ],
)
def test_invalid_inputs_are_refused_and_nothing_is_published(processed, change, message):
    matches, results = change(*frames())
    with pytest.raises(PartitionError, match=message):
        publish_results_by_season(results, matches, processed)
    assert not (processed / BY_SEASON_DIR).exists()
    assert not [p for p in processed.iterdir() if p.name.startswith((".tmp-", ".old-"))]


def test_match_table_must_be_published_first(tmp_path):
    matches, results = frames()
    with pytest.raises(PartitionError, match="must be published before"):
        publish_results_by_season(results, matches, tmp_path)


def test_failure_keeps_the_previous_set_and_leaves_no_temporary_files(processed, monkeypatch):
    matches, results = frames()
    directory = publish_results_by_season(results, matches, processed)
    before = {p.name: p.read_bytes() for p in directory.iterdir()}
    calls = {"n": 0}
    original = pd.DataFrame.to_parquet

    def failing(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("disk full")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_parquet", failing)
    changed = results.assign(home_goals=results["home_goals"] + 1)
    with pytest.raises(OSError, match="disk full"):
        publish_results_by_season(changed, matches, processed)
    assert {p.name: p.read_bytes() for p in directory.iterdir()} == before
    assert not [p for p in processed.iterdir() if p.name.startswith((".tmp-", ".old-"))]


def test_a_partitioning_error_found_on_read_back_is_refused(processed, monkeypatch):
    matches, results = frames()
    real = partitions.season_file

    def misplaced(directory, season):  # write every season into the same file
        return real(directory, min(matches["season"]))

    monkeypatch.setattr(partitions, "season_file", misplaced)
    with pytest.raises(PartitionError):
        publish_results_by_season(results, matches, processed)
    assert not (processed / BY_SEASON_DIR).exists()


def test_republication_replaces_the_set(processed):
    matches, results = frames()
    publish_results_by_season(results, matches, processed)
    changed = results.assign(home_goals=results["home_goals"] + 1)
    directory = publish_results_by_season(changed, matches, processed)
    season = sorted(set(matches["season"]))[1]
    part = pd.read_parquet(season_file(directory, season)).set_index("match_id")
    original = changed.set_index("match_id").loc[part.index, "home_goals"]
    assert part["home_goals"].equals(original)


@pytest.mark.parametrize(
    "manifest",
    [
        "{",
        json.dumps({"format": "other"}),
        json.dumps(
            {
                "format": "pla.results-by-season/1",
                "columns": [],
                "match_table_sha256": "x",
                "seasons": {"2011-12": {"file": "../x.parquet", "rows": 1, "sha256": "y"}},
            }
        ),
    ],
)
def test_malformed_manifests_are_refused(tmp_path, manifest):
    (tmp_path / "manifest.json").write_text(manifest, encoding="utf-8")
    with pytest.raises(PartitionError):
        read_manifest(tmp_path)


def test_season_labels_are_checked():
    with pytest.raises(PartitionError, match="invalid season label"):
        season_file(partitions.Path("x"), "../2011-12")


def test_pla_validate_publishes_consistent_per_season_files(tmp_path, configs, fake_fetcher):
    fetch = fake_fetcher({"2020-21": round_robin("2020-21"), "2021-22": round_robin("2021-22")})
    data = tmp_path / "data"
    ingest("openfootball", ["2020-21", "2021-22"], fetcher=fetch, data_dir=data, configs=configs)
    validate_and_publish("openfootball", data_dir=data, configs=configs)
    processed = data / "processed"
    combined = pd.read_parquet(processed / "match_result.parquet")
    manifest = read_manifest(processed / BY_SEASON_DIR)
    assert sorted(manifest["seasons"]) == ["2020-21", "2021-22"]
    assert manifest["columns"] == list(TABLES["match_result"].columns)
    parts = pd.concat(
        [pd.read_parquet(season_file(processed / BY_SEASON_DIR, s)) for s in manifest["seasons"]]
    )
    assert sorted(parts["match_id"]) == sorted(combined["match_id"])
