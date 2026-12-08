"""Development data boundary and evaluation scope (synthetic data only, D-020)."""

import ast
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from eval_helpers import DEV_IDS, FINAL_IDS, ROWS, dev_tables, tables, write_processed

from pla.evaluation import (
    FINAL_TEST_SEASONS,
    DataContractError,
    DevelopmentData,
    EvaluationScope,
    FinalTestLockError,
    ScopeError,
    build_scope,
    data_snapshot_sha256,
    development_data_from_frames,
    load_development_data,
)
from pla.evaluation.data import _development_results

EVALUATION_SRC = Path(__file__).resolve().parents[1] / "src" / "pla" / "evaluation"


def data_from_frames():
    return development_data_from_frames(*dev_tables())


# --- Final-test boundary ---


def test_final_test_seasons_match_decision_d014():
    assert FINAL_TEST_SEASONS == ("2023-24", "2024-25", "2025-26")


def test_loading_from_parquet_never_returns_final_test_results(tmp_path):
    data = load_development_data(write_processed(tmp_path / "processed"))
    results = _development_results(data)
    assert sorted(results["match_id"]) == sorted(DEV_IDS)
    assert not set(results["match_id"]) & set(FINAL_IDS)
    assert data.locked_match_ids == frozenset(FINAL_IDS)
    assert set(data.matches()["match_id"]) == set(DEV_IDS)
    assert data.seasons == ("2021-22", "2022-23")
    assert list(results.columns) == ["match_id", "home_goals", "away_goals"]


def test_loaded_and_in_memory_data_have_the_same_snapshot(tmp_path):
    loaded = load_development_data(write_processed(tmp_path / "processed"))
    assert loaded.snapshot_sha256 == data_from_frames().snapshot_sha256


def test_snapshot_excludes_final_test_data(tmp_path):
    reference = data_from_frames().snapshot_sha256
    changed = [r if r[0] != "f1a" else (*r[:5], 0, 9) for r in ROWS]
    assert development_data_from_frames(*dev_tables(changed)).snapshot_sha256 == reference
    loaded = load_development_data(write_processed(tmp_path / "p", changed))
    assert loaded.snapshot_sha256 == reference


def test_later_seasons_are_locked_too():
    rows = [*ROWS, ("x1", "2026-27", date(2026, 8, 15), "t1", "t2", 1, 0)]
    matches, results = tables(rows)
    with pytest.raises(FinalTestLockError, match="locked"):
        development_data_from_frames(matches, results[results["match_id"] != "f1a"])
    data = development_data_from_frames(matches, results[results["match_id"].isin(DEV_IDS)])
    assert "x1" in data.locked_match_ids


def test_in_memory_final_test_results_are_refused_not_dropped():
    matches, results = tables()
    with pytest.raises(FinalTestLockError, match="results supplied for locked"):
        development_data_from_frames(matches, results)


def test_missing_processed_tables(tmp_path):
    with pytest.raises(FileNotFoundError, match="pla validate"):
        load_development_data(tmp_path)


def test_missing_parquet_column_is_a_contract_error(tmp_path):
    directory = write_processed(tmp_path / "p")
    pd.read_parquet(directory / "match.parquet").drop(columns="status").to_parquet(
        directory / "match.parquet", index=False
    )
    with pytest.raises(DataContractError, match="required match columns"):
        load_development_data(directory)


def test_loader_rejects_orphan_result_rows_in_the_file(tmp_path):
    # Audit D3: a result row whose match_id is in no match table must not vanish in the filter.
    directory = write_processed(tmp_path / "p")
    results = pd.read_parquet(directory / "match_result.parquet")
    orphan = results.iloc[:1].assign(match_id="ghost")
    pd.concat([results, orphan]).to_parquet(directory / "match_result.parquet", index=False)
    with pytest.raises(
        DataContractError, match=r"result rows without a match; 1 affected: \[ghost\]"
    ):
        load_development_data(directory)


def test_loader_does_not_read_or_validate_locked_goal_values(tmp_path):
    # Locked results are excluded before goals are read: an impossible final-test score in the
    # file is neither returned nor checked, while their identifiers still count as known matches.
    directory = write_processed(tmp_path / "p")
    results = pd.read_parquet(directory / "match_result.parquet")
    results.loc[results["match_id"] == "f1a", "home_goals"] = -5
    results.to_parquet(directory / "match_result.parquet", index=False)
    data = load_development_data(directory)
    assert not set(_development_results(data)["match_id"]) & set(FINAL_IDS)
    assert -5 not in set(_development_results(data)["home_goals"])


def test_development_data_cannot_be_constructed_directly():
    matches, results = dev_tables()
    with pytest.raises(TypeError, match="load_development_data"):
        DevelopmentData(matches, results, frozenset(), ("2021-22",), "0" * 64)
    with pytest.raises(TypeError, match="build_scope"):
        EvaluationScope(("d1a",), ("2021-22",), "0" * 64, "0" * 64)


def test_development_data_returns_copies_and_hides_results():
    data = data_from_frames()
    returned = data.matches()
    returned.loc[0, "home_team_id"] = "changed"
    assert "changed" not in set(data.matches()["home_team_id"])
    results = _development_results(data)
    results.loc[0, "home_goals"] = 99
    assert 99 not in set(_development_results(data)["home_goals"])
    public = [n for n in dir(data) if not n.startswith("_")]
    assert "results" not in public and not any("result" in n for n in public)
    with pytest.raises(AttributeError):
        data.seasons = ()


def test_only_the_data_module_reads_files():
    readers = {"read_parquet", "read_table", "pyarrow", "read_csv", "open"}
    for path in EVALUATION_SRC.glob("*.py"):
        if path.name == "data.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        names |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert not readers & names, f"{path.name} uses {readers & names}"


# --- Data contract ---


def with_change(table, row, column, value):
    matches, results = dev_tables()
    frame = matches if table == "matches" else results
    frame[column] = frame[column].astype(object)
    frame.loc[row, column] = value
    return matches, results


@pytest.mark.parametrize(
    ("table", "column", "value", "message"),
    [
        ("matches", "match_id", None, "has nulls"),
        ("matches", "match_id", "", "must not be empty"),
        ("matches", "match_id", "a\tb", "must not contain"),
        ("matches", "match_id", 7, "must be a string"),
        ("matches", "season", "2021-2022", "season must look like"),
        ("matches", "season", "2021-23", "season must look like"),
        ("matches", "match_date", datetime(2021, 8, 14), "datetime.date"),
        ("matches", "match_date", "2021-08-14", "datetime.date"),
        ("matches", "status", "postponed", "status must be one of"),
        ("matches", "home_team_id", "", "must not be empty"),
        ("matches", "away_team_id", "t\n2", "must not contain"),
        ("matches", "away_team_id", "t1", "cannot play itself"),
        ("results", "match_id", "", "must not be empty"),
        ("results", "home_goals", None, "both be present or both absent"),
        ("results", "home_goals", -1, "whole numbers >= 0"),
        ("results", "home_goals", 1.5, "whole numbers >= 0"),
        ("results", "away_goals", True, "whole numbers >= 0"),
        ("results", "away_goals", "2", "whole numbers >= 0"),
    ],
)
def test_contract_violations_are_rejected(table, column, value, message):
    matches, results = with_change(table, 0, column, value)
    with pytest.raises(DataContractError, match=message):
        development_data_from_frames(matches, results)


def test_results_with_both_goals_missing_are_rejected():
    matches, results = with_change("results", 0, "home_goals", None)
    results["away_goals"] = results["away_goals"].astype(object)
    results.loc[0, "away_goals"] = None
    with pytest.raises(DataContractError, match="must contain goals"):
        development_data_from_frames(matches, results)


def test_duplicate_and_orphan_rows_are_rejected():
    matches, results = dev_tables()
    with pytest.raises(DataContractError, match="duplicate match_id"):
        development_data_from_frames(pd.concat([matches, matches.iloc[:1]]), results)
    with pytest.raises(DataContractError, match="duplicate result rows"):
        development_data_from_frames(matches, pd.concat([results, results.iloc[:1]]))
    orphan = pd.DataFrame({"match_id": ["zz"], "home_goals": [1], "away_goals": [0]})
    with pytest.raises(DataContractError, match="without a development match"):
        development_data_from_frames(matches, pd.concat([results, orphan]))


def test_result_rows_only_for_finished_matches_and_finished_matches_need_one():
    matches, results = dev_tables()
    matches.loc[matches["match_id"] == "d2d", "status"] = "scheduled"
    with pytest.raises(DataContractError, match="only for finished matches"):
        development_data_from_frames(matches, results)
    matches, results = dev_tables()
    with pytest.raises(DataContractError, match="finished matches without a result row"):
        development_data_from_frames(matches, results[results["match_id"] != "d2d"])


def test_scheduled_matches_without_results_are_valid():
    rows = [*ROWS, ("d2e", "2022-23", date(2023, 5, 28), "t2", "t4", None, None)]
    data = development_data_from_frames(*dev_tables(rows))
    assert "d2e" in set(data.matches()["match_id"])


def test_wrong_columns_are_rejected():
    matches, results = dev_tables()
    with pytest.raises(DataContractError, match="unexpected"):
        development_data_from_frames(matches.assign(home_goals=1), results)
    with pytest.raises(DataContractError, match="missing"):
        development_data_from_frames(matches.drop(columns="status"), results)
    with pytest.raises(DataContractError, match="unexpected"):
        development_data_from_frames(matches, results.assign(ht_home_goals=0))
    with pytest.raises(DataContractError, match="DataFrame"):
        development_data_from_frames(matches.to_dict(), results)


def test_empty_and_development_free_tables_are_rejected():
    matches, results = dev_tables()
    with pytest.raises(DataContractError, match="empty"):
        development_data_from_frames(matches.iloc[0:0], results.iloc[0:0])
    final_only = [r for r in ROWS if r[0] in FINAL_IDS]
    m, r = tables(final_only)
    with pytest.raises(DataContractError, match="no development-season matches"):
        development_data_from_frames(m, r.iloc[0:0])


def test_goals_are_normalised_to_int64():
    matches, results = dev_tables()
    data = development_data_from_frames(matches, results.astype({"home_goals": float}))
    assert _development_results(data)["home_goals"].dtype == np.int64


@pytest.mark.parametrize("value", [2**63, 2**70, 1e30])
def test_goals_beyond_int64_are_a_contract_error(value):
    # Audit D4: previously a raw OverflowError.
    matches, results = with_change("results", 0, "home_goals", value)
    with pytest.raises(DataContractError, match="exceeds the supported int64 range"):
        development_data_from_frames(matches, results)


def test_largest_int64_goal_is_accepted():
    matches, results = with_change("results", 0, "home_goals", 2**63 - 1)
    data = development_data_from_frames(matches, results)
    assert int(_development_results(data)["home_goals"].max()) == 2**63 - 1


def test_inputs_are_not_modified():
    matches, results = dev_tables()
    before = (matches.copy(), results.copy())
    development_data_from_frames(matches, results)
    pd.testing.assert_frame_equal(matches, before[0])
    pd.testing.assert_frame_equal(results, before[1])


def test_snapshot_uses_the_documented_hash():
    data = data_from_frames()
    matches, results = dev_tables()
    dev = matches[matches["match_id"].isin(DEV_IDS)]
    assert data.snapshot_sha256 == data_snapshot_sha256(dev, results)


# --- Evaluation scope ---


def test_whole_season_scope():
    scope = build_scope(data_from_frames(), ["2022-23"])
    assert scope.match_ids == ("d2a", "d2b", "d2c", "d2d")
    assert scope.seasons == ("2022-23",)
    assert scope.data_snapshot_sha256 == data_from_frames().snapshot_sha256


def test_explicit_match_scope():
    scope = build_scope(data_from_frames(), ["2021-22", "2022-23"], match_ids=["d2b", "d1a"])
    assert scope.match_ids == ("d1a", "d2b")


@pytest.mark.parametrize("seasons", [["2023-24"], ["2021-22", "2025-26"], ["2030-31"]])
def test_final_test_and_later_seasons_are_locked(seasons):
    with pytest.raises(FinalTestLockError, match="final-test seasons"):
        build_scope(data_from_frames(), seasons)


def test_final_test_match_ids_are_locked():
    with pytest.raises(FinalTestLockError, match="final-test matches"):
        build_scope(data_from_frames(), ["2021-22"], match_ids=["d1a", "f1a"])


@pytest.mark.parametrize(
    ("seasons", "match_ids", "message"),
    [
        ([], None, "must not be empty"),
        ("2021-22", None, "must be a list"),
        (["2021-22", "2021-22"], None, "duplicate seasons"),
        (["2019-20"], None, "not in the development data"),
        (["2021-22"], [], "must not be empty"),
        (["2021-22"], ["d1a", "d1a"], "duplicate match_ids"),
        (["2021-22"], ["d2a"], "not in the requested development seasons"),
        (["2021-22"], ["nope"], "not in the requested development seasons"),
        (["2021-22"], "d1a", "must be a list"),
    ],
)
def test_invalid_scopes(seasons, match_ids, message):
    with pytest.raises(ScopeError, match=message):
        build_scope(data_from_frames(), seasons, match_ids=match_ids)


def test_unfinished_matches_block_a_whole_season_scope_but_not_an_explicit_one():
    rows = [*ROWS, ("d2e", "2022-23", date(2023, 5, 28), "t2", "t4", None, None)]
    data = development_data_from_frames(*dev_tables(rows))
    with pytest.raises(ScopeError, match="without results"):
        build_scope(data, ["2022-23"])
    with pytest.raises(ScopeError, match="match_ids without results"):
        build_scope(data, ["2022-23"], match_ids=["d2e"])
    assert build_scope(data, ["2022-23"], match_ids=["d2a"]).match_ids == ("d2a",)
