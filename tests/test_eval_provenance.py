"""Canonical hashes, record encoding and run manifests (synthetic values only, D-020)."""

import json
import math
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest
from eval_helpers import dev_tables

from pla.evaluation import (
    HASH_SCHEME,
    METRICS_VERSION,
    ProvenanceError,
    RunManifest,
    canonical_json,
    config_sha256,
    data_snapshot_sha256,
    scope_sha256,
)
from pla.evaluation.provenance import encode_record_value

SHA = "a" * 64


def two_rows():
    matches = pd.DataFrame(
        {
            "match_id": ["m_a", "m_b"],
            "season": ["2021-22", "2021-22"],
            "match_date": [date(2021, 8, 14), date(2021, 8, 21)],
            "status": ["finished", "scheduled"],
            "home_team_id": ["alpha", "beta"],
            "away_team_id": ["beta", "alpha"],
        }
    )
    results = pd.DataFrame({"match_id": ["m_a"], "home_goals": [2], "away_goals": [1]})
    return matches, results


# --- Reference values from the approved plan ---


def test_snapshot_reference_value():
    matches, results = two_rows()
    assert (
        data_snapshot_sha256(matches, results)
        == "f5d6c7a6adb4b6014254755d34e547c88785dbf80680454cedb80aff984bea02"
    )


def test_config_reference_value():
    config = {"b": [1, 2.5, None], "a": "x", "c": {"z": True, "y": "é"}}
    assert canonical_json(config) == '{"a":"x","b":[1,2.5,null],"c":{"y":"é","z":true}}'
    assert len(canonical_json(config).encode("utf-8")) == 50
    assert (
        config_sha256(config) == "d998a9d948915b008f83946ba327344349015174f475798eee341697e885cf46"
    )


def test_scope_reference_value():
    assert (
        scope_sha256(["m_b", "m_a"])
        == "5941dd3df83f23c4eb726d67338fc5c86b8431e8977820d4bfaf143b2e08b79a"
    )


# --- Snapshot properties ---


def test_snapshot_ignores_row_order():
    matches, results = dev_tables()
    reference = data_snapshot_sha256(matches, results)
    shuffled = data_snapshot_sha256(
        matches.sample(frac=1, random_state=3), results.sample(frac=1, random_state=4)
    )
    assert shuffled == reference


@pytest.mark.parametrize(
    ("table", "column", "value"),
    [
        ("results", "home_goals", 9),
        ("results", "away_goals", 9),
        ("matches", "match_date", date(2021, 8, 15)),
        ("matches", "status", "postponed"),
        ("matches", "season", "2020-21"),
        ("matches", "home_team_id", "t9"),
        ("matches", "away_team_id", "t9"),
    ],
)
def test_snapshot_changes_with_any_included_field(table, column, value):
    matches, results = dev_tables()
    reference = data_snapshot_sha256(matches, results)
    frame = matches if table == "matches" else results
    frame.loc[0, column] = value
    assert data_snapshot_sha256(matches, results) != reference


def test_snapshot_changes_when_a_result_is_removed():
    matches, results = dev_tables()
    reference = data_snapshot_sha256(matches, results)
    # A match without a result is valid input for the hash (both goal fields empty).
    assert data_snapshot_sha256(matches, results.iloc[1:]) != reference


@pytest.mark.parametrize("bad", ["a\tb", "a\nb", "a\rb", ""])
@pytest.mark.parametrize("column", ["match_id", "season", "status", "home_team_id"])
def test_snapshot_rejects_ambiguous_identifiers(column, bad):
    matches, results = two_rows()
    matches.loc[1, column] = bad
    with pytest.raises(ProvenanceError, match="must not"):
        data_snapshot_sha256(matches, results)


def test_snapshot_rejects_one_missing_goal():
    matches, _ = two_rows()
    results = pd.DataFrame({"match_id": ["m_a"], "home_goals": [2], "away_goals": [None]})
    with pytest.raises(ProvenanceError, match="both be present or both absent"):
        data_snapshot_sha256(matches, results)


@pytest.mark.parametrize("goal", [1.5, -1, True, "2", math.inf])
def test_snapshot_rejects_invalid_goals(goal):
    matches, _ = two_rows()
    results = pd.DataFrame({"match_id": ["m_a"], "home_goals": [goal], "away_goals": [1]})
    with pytest.raises(ProvenanceError):
        data_snapshot_sha256(matches, results)


def test_snapshot_encodes_whole_float_goals_as_integers():
    matches, results = two_rows()
    as_float = results.astype({"home_goals": float, "away_goals": float})
    assert data_snapshot_sha256(matches, as_float) == data_snapshot_sha256(matches, results)


@pytest.mark.parametrize("value", [datetime(2021, 8, 14), "2021-08-14", pd.Timestamp("2021-08-14")])
def test_snapshot_rejects_non_date_values(value):
    matches, results = two_rows()
    matches["match_date"] = matches["match_date"].astype(object)
    matches.loc[0, "match_date"] = value
    with pytest.raises(ProvenanceError, match="datetime.date"):
        data_snapshot_sha256(matches, results)


def test_snapshot_rejects_duplicates_and_orphans():
    matches, results = two_rows()
    with pytest.raises(ProvenanceError, match="duplicate match rows"):
        data_snapshot_sha256(pd.concat([matches, matches.iloc[:1]]), results)
    with pytest.raises(ProvenanceError, match="duplicate result rows"):
        data_snapshot_sha256(matches, pd.concat([results, results]))
    orphan = pd.DataFrame({"match_id": ["zz"], "home_goals": [1], "away_goals": [0]})
    with pytest.raises(ProvenanceError, match="without a match"):
        data_snapshot_sha256(matches, pd.concat([results, orphan]))


# --- Canonical JSON and configuration hash ---


def test_config_hash_ignores_key_order_but_not_types():
    assert config_sha256({"a": 1, "b": 2}) == config_sha256({"b": 2, "a": 1})
    assert config_sha256({"a": 1}) != config_sha256({"a": 1.0})
    assert canonical_json({"a": [1, {"c": None}]}) == '{"a":[1,{"c":null}]}'


@pytest.mark.parametrize(
    "value",
    [
        {"a": (1, 2)},
        {"a": {1, 2}},
        {"a": date(2021, 1, 1)},
        {"a": np.float64(1.0)},
        {"a": np.int64(1)},
        {1: "x"},
        {"a": math.nan},
        {"a": math.inf},
        {"a": -math.inf},
    ],
)
def test_canonical_json_rejects_unsupported_values(value):
    with pytest.raises(ProvenanceError):
        canonical_json(value)


@pytest.mark.parametrize("config", [[1, 2], "x", None])
def test_config_must_be_a_dict(config):
    with pytest.raises(ProvenanceError, match="config must be a dict"):
        config_sha256(config)


def test_scope_hash_rejects_duplicates_and_separators():
    with pytest.raises(ProvenanceError, match="duplicate scope match_ids"):
        scope_sha256(["a", "a"])
    with pytest.raises(ProvenanceError, match="must not contain"):
        scope_sha256(["a\nb"])


# --- Record encoding ---


def test_records_encode_positive_infinity_only():
    assert encode_record_value({"x": [math.inf, 1.5], "y": "z"}) == {"x": ["+inf", 1.5], "y": "z"}
    for bad in (math.nan, -math.inf):
        with pytest.raises(ProvenanceError, match="cannot contain"):
            encode_record_value({"x": bad})


# --- Run manifest ---


def manifest(**overrides):
    values = {
        "run_id": "run-a",
        "model_id": "uniform",
        "model_version": "1",
        "config": {"alpha": 0.5},
        "data_snapshot_sha256": SHA,
        "created_at_utc": "2026-12-07T12:00:00+00:00",
    }
    values.update(overrides)
    return RunManifest.create(**values)


def test_manifest_fills_versions_and_hashes():
    m = manifest()
    assert m.config == {"alpha": 0.5}
    assert m.config_sha256 == config_sha256({"alpha": 0.5})
    assert m.metrics_version == METRICS_VERSION
    assert m.hash_scheme == HASH_SCHEME
    assert m.numpy_version == np.__version__ and m.pandas_version == pd.__version__
    assert m.git_commit is None and m.git_dirty is None
    record = m.to_dict()
    assert record["config"] == {"alpha": 0.5}
    assert json.loads(canonical_json(record)) == record


def test_manifest_config_cannot_be_changed_through_the_returned_copy():
    m = manifest()
    m.config["alpha"] = 99
    assert m.config == {"alpha": 0.5}


def test_manifest_default_creation_time_is_utc():
    created = datetime.fromisoformat(
        RunManifest.create(
            run_id="run-a",
            model_id="m",
            model_version="1",
            config={},
            data_snapshot_sha256=SHA,
        ).created_at_utc
    )
    assert created.utcoffset().total_seconds() == 0


def test_manifest_rejects_a_config_hash_that_does_not_match():
    m = manifest()
    values = {**m.__dict__, "config_sha256": "0" * 64}
    with pytest.raises(ProvenanceError, match="does not match the canonical configuration"):
        RunManifest(**values)


def test_manifest_rejects_non_canonical_config_text():
    m = manifest()
    text = '{"alpha": 0.5}'
    import hashlib

    values = {
        **m.__dict__,
        "config_json": text,
        "config_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    with pytest.raises(ProvenanceError, match="canonical form"):
        RunManifest(**values)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("run_id", "Run A", "run_id must match"),
        ("run_id", "ab", "run_id must match"),
        ("run_id", "run\ta", "must not contain"),
        ("model_id", "", "must not be empty"),
        ("model_version", "v\n1", "must not contain"),
        ("created_at_utc", "2026-12-07T12:00:00", "must be in UTC"),
        ("created_at_utc", "2026-12-07T12:00:00+01:00", "must be in UTC"),
        ("created_at_utc", "yesterday", "ISO 8601"),
        ("git_commit", "abc", "40 lowercase hex"),
        ("git_dirty", "no", "bool or None"),
        ("data_snapshot_sha256", "xyz", "64 lowercase hex"),
        ("hash_scheme", "other", "hash_scheme"),
    ],
)
def test_manifest_rejects_invalid_fields(field, value, message):
    values = {**manifest().__dict__, field: value}
    with pytest.raises(ProvenanceError, match=message):
        RunManifest(**values)


def test_manifest_accepts_git_state():
    m = manifest(git_commit="0123456789abcdef0123456789abcdef01234567", git_dirty=False)
    assert m.git_dirty is False


# --- Text that cannot be encoded as UTF-8 (audit D4) ---

LONE_SURROGATE = chr(0xD800)


def test_lone_surrogate_in_config_is_a_provenance_error():
    with pytest.raises(ProvenanceError, match="cannot be encoded as UTF-8"):
        config_sha256({"a": LONE_SURROGATE})
    with pytest.raises(ProvenanceError, match="cannot be encoded as UTF-8"):
        manifest(config={"a": LONE_SURROGATE})


def test_lone_surrogate_in_snapshot_or_scope_is_a_provenance_error():
    matches, results = two_rows()
    # pandas' default string dtype (Arrow-backed) cannot hold a lone surrogate; use object.
    matches["home_team_id"] = matches["home_team_id"].astype(object)
    matches.loc[1, "home_team_id"] = LONE_SURROGATE
    with pytest.raises(ProvenanceError, match="cannot be encoded as UTF-8"):
        data_snapshot_sha256(matches, results)
    with pytest.raises(ProvenanceError, match="cannot be encoded as UTF-8"):
        scope_sha256(["m_a", LONE_SURROGATE])
