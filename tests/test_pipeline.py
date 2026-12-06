import pandas as pd
import pytest
from conftest import round_robin

from pla.pipeline import ingest, validate_and_publish
from pla.schema import TABLES, check_columns


def test_end_to_end_with_cache(tmp_path, configs, fake_fetcher):
    fetch = fake_fetcher({"2020-21": round_robin("2020-21"), "2021-22": round_robin("2021-22")})
    data = tmp_path / "data"
    s1 = ingest(
        "openfootball", ["2020-21", "2021-22"], fetcher=fetch, data_dir=data, configs=configs
    )
    assert s1.downloaded == ["2020-21", "2021-22"] and s1.matches == 24
    s2 = ingest(
        "openfootball", ["2020-21", "2021-22"], fetcher=fetch, data_dir=data, configs=configs
    )
    assert s2.cached == ["2020-21", "2021-22"] and len(fetch.calls) == 2  # no second download

    report = validate_and_publish("openfootball", data_dir=data, configs=configs)
    assert report.totals["seasons_with_issues"] == []
    match = pd.read_parquet(data / "processed" / "match.parquet")
    assert check_columns(match, TABLES["match"]) == []
    assert (data / "processed" / "validation_report.md").exists()
    assert (data / "raw" / "openfootball" / "manifest.json").exists()


def test_tampered_cache_is_detected(tmp_path, configs, fake_fetcher):
    fetch = fake_fetcher({"2020-21": round_robin()})
    data = tmp_path / "data"
    ingest("openfootball", ["2020-21"], fetcher=fetch, data_dir=data, configs=configs)
    (data / "raw" / "openfootball" / "2020-21.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest hash"):
        ingest("openfootball", ["2020-21"], fetcher=fetch, data_dir=data, configs=configs)


def test_unresolved_rows_excluded_from_processed_but_counted(tmp_path, configs, fake_fetcher):
    doc = round_robin()
    doc["matches"][0]["team1"] = "Mystery Rovers"
    data = tmp_path / "data"
    ingest(
        "openfootball",
        ["2020-21"],
        fetcher=fake_fetcher({"2020-21": doc}),
        data_dir=data,
        configs=configs,
    )
    report = validate_and_publish("openfootball", data_dir=data, configs=configs)
    assert report.totals["excluded_unresolved_rows"] == 1
    assert len(pd.read_parquet(data / "processed" / "match.parquet")) == 11


def test_disabled_source_is_refused(tmp_path, configs, fake_fetcher):
    (configs / "sources.yaml").write_text(
        "sources:\n  openfootball:\n    enabled: false\n    tier: public_domain\n", encoding="utf-8"
    )
    with pytest.raises(PermissionError, match="licence gate"):
        ingest(
            "openfootball",
            ["2020-21"],
            fetcher=fake_fetcher({}),
            data_dir=tmp_path,
            configs=configs,
        )


def test_repo_configs_are_consistent():
    """The real alias file maps each team_id to exactly one canonical name."""
    from pla.teams import load_aliases, team_table

    teams = team_table(load_aliases())
    assert teams["team_id"].is_unique
