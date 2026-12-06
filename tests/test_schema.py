import pandas as pd

from pla.schema import TABLES, check_columns


def test_check_columns_flags_missing_extra_null_and_duplicates():
    spec = TABLES["team"]
    df = pd.DataFrame({"team_id": ["a", "a"], "canonical_name": [None, "A"], "colour": ["r", "b"]})
    problems = " ".join(check_columns(df, spec))
    assert "unexpected columns" in problems
    assert "nulls" in problems
    assert "duplicate keys" in problems


def test_result_table_is_separate_from_match_table():
    assert not set(TABLES["match"].columns) & {"home_goals", "away_goals"}
