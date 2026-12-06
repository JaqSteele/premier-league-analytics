"""Tests for scripts/m1a_sample.py using synthetic data only (no provider data, no network)."""

import importlib.util
import inspect
import json
import shutil
import subprocess
import sys

import pandas as pd
import pytest
from conftest import round_robin

from pla import paths
from pla.pipeline import ingest, validate_and_publish

_spec = importlib.util.spec_from_file_location(
    "m1a_sample", paths.REPO_ROOT / "scripts" / "m1a_sample.py"
)
m1a = importlib.util.module_from_spec(_spec)
sys.modules["m1a_sample"] = m1a
_spec.loader.exec_module(m1a)

# Synthetic seasons are 4-team double round robins: 12 matches each. Tests pass this count
# explicitly; production runs keep the default of 380.
SYNTHETIC_PER_SEASON = 12


def build_data(tmp_path, configs, fake_fetcher, docs=None):
    """Ingest and validate 16 synthetic seasons (12 matches each) into tmp_path/data."""
    docs = docs or {s: round_robin(s) for s in m1a.SEASONS}
    data = tmp_path / "data"
    fetch = fake_fetcher(docs)
    ingest("openfootball", list(m1a.SEASONS), fetcher=fetch, data_dir=data, configs=configs)
    validate_and_publish("openfootball", data_dir=data, configs=configs)
    return data


def run_synthetic(data, out, force=False):
    return m1a.run(data, out, force=force, expected_per_season=SYNTHETIC_PER_SEASON)


def production_inputs(per_season=None):
    """A minimal dataset, validation report and raw snapshot shaped like the real M1-A data:
    16 seasons x 380 matches, unless per_season overrides a season's row count."""
    counts = {s: m1a.EXPECTED_MATCHES_PER_SEASON for s in m1a.SEASONS} | (per_season or {})
    df = pd.DataFrame(
        [
            {"match_id": f"m_{season}_{i:03d}", "season": season, "raw_file_hash": f"h{season}"}
            for season, n in counts.items()
            for i in range(n)
        ]
    )
    report = {
        "totals": {"matches": len(df), "excluded_unresolved_rows": 0},
        "seasons": [
            {
                "season": s,
                "matches_found": counts[s],
                "matches_expected": m1a.EXPECTED_MATCHES_PER_SEASON,
                "unresolved_team_names": [],
            }
            for s in m1a.SEASONS
        ],
    }
    snapshot = {"files": {s: {"sha256": f"h{s}"} for s in m1a.SEASONS}}
    return df, report, snapshot


def test_sample_meets_every_requirement(tmp_path, configs, fake_fetcher):
    data = build_data(tmp_path, configs, fake_fetcher)
    csv_path, meta_path = run_synthetic(data, tmp_path / "out")

    sample = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    assert list(sample.columns) == m1a.CSV_COLUMNS
    assert len(sample) == 80 and sample["match_id"].is_unique
    assert sample.groupby("season").size().to_dict() == {s: 5 for s in m1a.SEASONS}
    assert set(sample["selection_reason"]) == {"seeded_rank"}
    assert set(sample["verification_status"]) == {"pending"}
    assert (sample[m1a.REFERENCE_COLUMNS] == "").all().all()
    assert sample["sample_no"].tolist() == [str(i) for i in range(1, 81)]

    # Dataset values are copied unchanged.
    source = m1a.load_dataset(data / "processed").set_index("match_id")
    for col in ("match_date", "home_team_raw", "away_team_raw", "ft_home_goals", "ft_away_goals"):
        assert sample[col].tolist() == source.loc[sample["match_id"], col].astype(str).tolist()

    # The five per season are the five smallest SHA-256 keys.
    for season, g in source.reset_index().groupby("season"):
        keys = sorted(m1a.rank_key(m1a.SEED, m) for m in g["match_id"])[:5]
        assert sorted(sample.loc[sample["season"] == season, "rank_key_sha256"]) == keys

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["protocol"]["seed"] == 20261206
    assert "not a mathematically guaranteed random sample" in meta["protocol"]["method"]
    assert (
        meta["dataset"]["raw_snapshot"]["combined_sha256"]
        == m1a.raw_snapshot(data / "raw" / "openfootball", m1a.SEASONS)["combined_sha256"]
    )
    assert meta["sample"]["csv_sha256"] == m1a.sha256_file(csv_path)
    git = meta["environment"]["git"]
    for key in (
        "head_commit_at_start",
        "working_tree_clean_at_start",
        "changes_at_start",
        "script_matches_commit",
        "changes_after_csv_written",
    ):
        assert key in git


def test_outputs_are_utf8_with_lf_line_endings(tmp_path, configs, fake_fetcher):
    data = build_data(tmp_path, configs, fake_fetcher)
    csv_path, meta_path = run_synthetic(data, tmp_path / "out")

    meta_bytes = meta_path.read_bytes()
    assert b"\r" not in meta_bytes
    assert meta_bytes.endswith(b"}\n")
    meta = json.loads(meta_bytes.decode("utf-8"))  # valid UTF-8 and valid JSON
    assert meta["protocol"]["seed"] == m1a.SEED
    assert meta["sample"]["rows"] == 80
    assert "script_matches_commit" in meta["environment"]["git"]

    csv_bytes = csv_path.read_bytes()
    assert b"\r" not in csv_bytes
    assert csv_bytes.count(b"\n") == 81  # header + 80 rows
    assert meta["sample"]["csv_sha256"] == m1a.sha256_file(csv_path)


def test_write_json_uses_lf_for_any_content(tmp_path):
    path = tmp_path / "x.json"
    data = {"text": "line one\nline two", "name": "Bournemouth é"}
    m1a.write_json(data, path)
    raw = path.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    assert json.loads(raw.decode("utf-8")) == data


def test_selection_ignores_row_order_and_reruns_identically(tmp_path, configs, fake_fetcher):
    data = build_data(tmp_path, configs, fake_fetcher)
    df = m1a.load_dataset(data / "processed")
    shuffled = df.sample(frac=1, random_state=1).reset_index(drop=True)
    a = m1a.select(df, m1a.SEED, 5, set())
    b = m1a.select(shuffled, m1a.SEED, 5, set())
    pd.testing.assert_frame_equal(a, b)

    first, _ = run_synthetic(data, tmp_path / "out")
    content = first.read_bytes()
    second, _ = run_synthetic(data, tmp_path / "out", force=True)
    assert second.read_bytes() == content


def test_existing_sample_is_not_overwritten(tmp_path, configs, fake_fetcher):
    data = build_data(tmp_path, configs, fake_fetcher)
    run_synthetic(data, tmp_path / "out")
    with pytest.raises(m1a.SamplingError, match="--force"):
        run_synthetic(data, tmp_path / "out")


def test_tampered_raw_file_stops_sampling(tmp_path, configs, fake_fetcher):
    data = build_data(tmp_path, configs, fake_fetcher)
    (data / "raw" / "openfootball" / "2015-16.json").write_text("{}", encoding="utf-8")
    with pytest.raises(m1a.SamplingError, match="manifest hash"):
        run_synthetic(data, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_duplicate_fixture_matches_are_added(tmp_path, configs, fake_fetcher):
    # Keep the season at its expected size: one fixture repeated, another one missing.
    docs = {s: round_robin(s) for s in m1a.SEASONS}
    matches = docs["2012-13"]["matches"]
    missing = matches.pop(5)
    # Dated inside the synthetic season (before its final round, on no other match day for
    # these teams), so the structural date checks (D-022) still pass and only the duplicate
    # is flagged.
    matches.append(dict(matches[0], date="2012-09-01"))
    data = build_data(tmp_path, configs, fake_fetcher, docs)
    csv_path, meta_path = run_synthetic(data, tmp_path / "out")

    sample = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    flagged = sample[sample["selection_reason"].str.contains("validation_flag")]
    assert len(flagged) == 2 and set(flagged["season"]) == {"2012-13"}
    seeded = sample[sample["selection_reason"].str.startswith("seeded_rank")]
    assert seeded.groupby("season").size().to_dict() == {s: 5 for s in m1a.SEASONS}
    assert sample["match_id"].is_unique
    listed = json.loads(meta_path.read_text(encoding="utf-8"))["sample"][
        "missing_fixtures_to_look_up"
    ]
    assert len(listed) == 1 and listed[0].startswith("2012-13: ")
    assert missing["team1"].split()[0].lower() in listed[0]


def test_altered_dataset_value_is_caught(tmp_path, configs, fake_fetcher):
    data = build_data(tmp_path, configs, fake_fetcher)
    df = m1a.load_dataset(data / "processed")
    sample = m1a.select(df, m1a.SEED, 5, set())
    sample.loc[0, "ft_home_goals"] = sample.loc[0, "ft_home_goals"] + 1
    with pytest.raises(m1a.SamplingError, match="ft_home_goals differs"):
        m1a.check_sample(sample, df, m1a.SEASONS, 5, set())


# ---------------------------------------------------------------- production count checks


def test_production_defaults_expect_380_per_season():
    assert m1a.EXPECTED_MATCHES_PER_SEASON == 380
    assert len(m1a.SEASONS) * m1a.EXPECTED_MATCHES_PER_SEASON == 6080
    for func in (m1a.run, m1a.check_inputs):
        default = inspect.signature(func).parameters["expected_per_season"].default
        assert default == 380


def test_production_checks_accept_the_expected_dataset():
    m1a.check_inputs(*production_inputs(), m1a.SEASONS)  # 6,080 rows: no error


def test_production_checks_reject_a_short_season():
    df, report, snapshot = production_inputs({"2017-18": 379})
    with pytest.raises(m1a.SamplingError) as exc:
        m1a.check_inputs(df, report, snapshot, m1a.SEASONS)
    message = str(exc.value)
    assert "2017-18: data has 379 matches, expected 380" in message
    assert "2017-18: validation report matches_found is 379, expected 380" in message


def test_production_checks_reject_an_incorrect_total():
    df, report, snapshot = production_inputs({"2020-21": 381})
    with pytest.raises(m1a.SamplingError) as exc:
        m1a.check_inputs(df, report, snapshot, m1a.SEASONS)
    message = str(exc.value)
    assert "data has 6081 matches in total, expected 6080" in message
    assert "validation report counts 6081 matches in total, expected 6080" in message


def test_production_checks_reject_a_report_with_the_wrong_expected_count():
    df, report, snapshot = production_inputs()
    report["seasons"][0]["matches_expected"] = 462
    with pytest.raises(m1a.SamplingError, match="matches_expected is 462, expected 380"):
        m1a.check_inputs(df, report, snapshot, m1a.SEASONS)


def test_synthetic_data_is_rejected_at_production_defaults(tmp_path, configs, fake_fetcher):
    data = build_data(tmp_path, configs, fake_fetcher)
    with pytest.raises(m1a.SamplingError, match="expected 380"):
        m1a.run(data, tmp_path / "out", force=False)
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------- git state at run start

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def make_repo(tmp_path):
    """A throwaway Git repository holding a committed copy of the sampler script."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    script = repo / "scripts" / "m1a_sample.py"
    script.write_bytes((paths.REPO_ROOT / "scripts" / "m1a_sample.py").read_bytes())

    def git(*args):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    git("init", "-q")
    git("add", "scripts/m1a_sample.py")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-q", "-m", "x")
    outputs = [
        repo / "docs" / "verification" / m1a.CSV_NAME,
        repo / "docs" / "verification" / m1a.META_NAME,
    ]
    return repo, script, outputs


@needs_git
def test_git_state_clean_starting_tree(tmp_path):
    repo, script, outputs = make_repo(tmp_path)
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()
    state = m1a.git_state_at_start(repo, script, outputs)
    assert state["head_commit_at_start"] == head
    assert state["working_tree_clean_at_start"] is True
    assert state["changes_at_start"] == []
    assert state["script_path"] == "scripts/m1a_sample.py"
    assert state["script_matches_commit"] is True


@needs_git
def test_git_state_dirty_starting_tree(tmp_path):
    repo, script, outputs = make_repo(tmp_path)
    (repo / "notes.txt").write_text("uncommitted\n", encoding="utf-8")
    state = m1a.git_state_at_start(repo, script, outputs)
    assert state["working_tree_clean_at_start"] is False
    assert state["changes_at_start"] == ["?? notes.txt"]
    assert state["script_matches_commit"] is True


@needs_git
def test_git_state_ignores_the_samplers_own_outputs(tmp_path):
    repo, script, outputs = make_repo(tmp_path)
    for path in outputs:  # an earlier sample being replaced with --force
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("old\n", encoding="utf-8")
    state = m1a.git_state_at_start(repo, script, outputs)
    assert state["working_tree_clean_at_start"] is True
    expected = sorted(f"docs/verification/{name}" for name in (m1a.CSV_NAME, m1a.META_NAME))
    assert state["outputs_excluded_from_check"] == expected
    assert m1a.working_tree_changes(repo, set()) == [f"?? {path}" for path in expected]


@needs_git
def test_git_state_script_differs_from_commit(tmp_path):
    repo, script, outputs = make_repo(tmp_path)
    with script.open("a", encoding="utf-8") as fh:
        fh.write("# local edit\n")
    state = m1a.git_state_at_start(repo, script, outputs)
    assert state["script_matches_commit"] is False
    assert state["script_blob_running"] != state["script_blob_in_head"]
    assert state["working_tree_clean_at_start"] is False
    assert state["changes_at_start"] == [" M scripts/m1a_sample.py"]


@needs_git
def test_new_csv_in_untracked_folder_is_listed_by_file(tmp_path):
    # Mirrors the production run: only the CSV exists, in a folder Git has never seen.
    repo, _, outputs = make_repo(tmp_path)
    csv_path = outputs[0]
    csv_path.parent.mkdir(parents=True)
    csv_path.write_text("sample\n", encoding="utf-8")
    assert m1a.working_tree_changes(repo, set()) == [f"?? docs/verification/{m1a.CSV_NAME}"]
