"""The restricted M2.3 loader opens only burn-in and validation result files (D-036).

Synthetic data only. These tests prove that protected files are not opened (file-access recording,
and protected files that are absent, unreadable or invalid), not merely that protected results are
not scored.
"""

import builtins
import io
import json
import pathlib
from contextlib import ExitStack
from datetime import timedelta
from unittest import mock

import pandas as pd
import pyarrow.parquet
import pytest
from league_helpers import PROTECTED_SEASONS, write_processed_league

import pla.evaluation
import pla.evaluation.data
from pla import cli
from pla.evaluation import (
    DataContractError,
    ScopeError,
    build_scope,
    history_before,
    load_development_data,
    run_walk_forward,
)
from pla.evaluation.data import _development_results
from pla.evaluation.periods import VALIDATION_SEASONS
from pla.experiments import GitState
from pla.experiments import commands as commands_module
from pla.experiments.data_access import EXPERIMENT_SEASONS, load_validation_data
from pla.models import BaseRateForecaster
from pla.store.partitions import BY_SEASON_DIR, MANIFEST_FILE, sha256_file

CREATED = "2026-12-08T00:00:00+00:00"


@pytest.fixture
def processed(tmp_path):
    return write_processed_league(tmp_path / "processed")


def protected_files(processed):
    return [processed / "match_result.parquet"] + [
        processed / BY_SEASON_DIR / f"{s}.parquet" for s in PROTECTED_SEASONS
    ]


def allowed_files(processed):
    by_season = processed / BY_SEASON_DIR
    return {processed / "match.parquet", by_season / MANIFEST_FILE} | {
        by_season / f"{s}.parquet" for s in EXPERIMENT_SEASONS
    }


def load_recording_files(processed):
    """Run the loader while recording every path passed to common file-opening functions."""
    opened = []

    def recorder(original):
        def wrapper(*args, **kwargs):
            target = args[0] if args else kwargs.get("path", kwargs.get("source"))
            if isinstance(target, (str, pathlib.PurePath)):
                opened.append(pathlib.Path(target).resolve())
            return original(*args, **kwargs)

        return wrapper

    routes = [
        (pd, "read_parquet"),
        (pyarrow.parquet, "read_table"),
        (pyarrow.parquet, "ParquetFile"),
        (builtins, "open"),
        (io, "open"),
        (pathlib.Path, "read_bytes"),
        (pathlib.Path, "read_text"),
        (pathlib.Path, "open"),
    ]
    with ExitStack() as stack:
        for owner, name in routes:
            stack.enter_context(mock.patch.object(owner, name, recorder(getattr(owner, name))))
        data = load_validation_data(processed)
    return data, set(opened)


# --- Which files are opened ---


def test_loader_opens_exactly_the_permitted_files(processed):
    _, opened = load_recording_files(processed)
    allowed = {p.resolve() for p in allowed_files(processed)}
    assert opened <= allowed, sorted(opened - allowed)
    season_files = {p for p in opened if p.parent.name == BY_SEASON_DIR and p.suffix == ".parquet"}
    assert sorted(p.stem for p in season_files) == list(EXPERIMENT_SEASONS)
    assert len(season_files) == 11


def test_loader_never_opens_combined_holdout_or_final_test_results(processed):
    _, opened = load_recording_files(processed)
    for path in protected_files(processed):
        assert path.resolve() not in opened


@pytest.mark.parametrize("state", ["absent", "unreadable", "invalid"])
def test_protected_files_do_not_affect_a_validation_load(processed, state):
    reference = load_validation_data(processed)
    for path in protected_files(processed):
        if state == "absent":
            path.unlink()
        elif state == "unreadable":
            path.write_bytes(b"not a parquet file")
        else:  # a readable Parquet file with impossible results
            pd.DataFrame({"match_id": ["x"], "home_goals": [-99], "away_goals": [-99]}).to_parquet(
                path, index=False
            )
    data = load_validation_data(processed)
    assert data.snapshot_sha256 == reference.snapshot_sha256


# --- What the data contains ---


def test_protected_ids_and_results_are_absent(processed):
    data = load_validation_data(processed)
    matches = pd.read_parquet(processed / "match.parquet")
    protected_ids = set(matches.loc[matches["season"].isin(PROTECTED_SEASONS), "match_id"])
    assert data.seasons == EXPERIMENT_SEASONS
    assert set(data.matches()["season"]) == set(EXPERIMENT_SEASONS)
    assert not set(data.matches()["match_id"]) & protected_ids
    assert not set(_development_results(data)["match_id"]) & protected_ids
    assert data.locked_match_ids == frozenset()
    far_future = history_before(data, matches["match_date"].max() + timedelta(days=1))
    assert not set(far_future.results()["match_id"]) & protected_ids


def test_burn_in_is_history_but_cannot_be_scored(processed):
    data = load_validation_data(processed)
    matches = data.matches()
    first_validation = matches.loc[matches["season"] == "2011-12", "match_date"].min()
    history = history_before(data, first_validation)
    burn_in = set(matches.loc[matches["season"] == "2010-11", "match_id"])
    assert set(history.results()["match_id"]) == burn_in
    with pytest.raises(ScopeError, match="burn-in"):
        run_walk_forward(
            BaseRateForecaster(), data, build_scope(data, ["2010-11"]), run_id="burn-in-1"
        )


def test_holdout_and_final_test_seasons_cannot_be_scoped(processed):
    data = load_validation_data(processed)
    for season in PROTECTED_SEASONS:
        with pytest.raises(Exception, match="not in the development data|final-test"):
            build_scope(data, [season])


# --- Same validation results as the old full loader; only the snapshot identity differs ---


def test_validation_results_match_the_full_loader(processed):
    restricted = load_validation_data(processed)
    full = load_development_data(processed)  # M2.2 loader: also loads holdout results
    assert set(full.seasons) - set(restricted.seasons) == {"2021-22", "2022-23"}

    def run(data):
        scope = build_scope(data, list(VALIDATION_SEASONS))
        return run_walk_forward(
            BaseRateForecaster(), data, scope, run_id="equivalence", created_at_utc=CREATED
        )

    a, b = run(restricted), run(full)
    assert a.forecasts.frame().equals(b.forecasts.frame())
    assert a.result.per_match().equals(b.result.per_match())
    assert a.result.overall == b.result.overall
    assert a.result.by_season == b.result.by_season
    assert a.result.infinite_log_loss_match_ids == b.result.infinite_log_loss_match_ids
    assert a.result.scope.scope_sha256 == b.result.scope.scope_sha256

    assert restricted.snapshot_sha256 != full.snapshot_sha256
    assert a.manifest.config["data"] == {
        "result_seasons": list(EXPERIMENT_SEASONS),
        "result_access": "burn_in_and_validation_only",
    }
    assert b.manifest.config["data"]["result_access"] == "includes_other_seasons"
    assert a.manifest.config_sha256 != b.manifest.config_sha256
    assert {k: v for k, v in a.manifest.config.items() if k != "data"} == {
        k: v for k, v in b.manifest.config.items() if k != "data"
    }


def test_restricted_snapshot_is_deterministic(processed):
    assert load_validation_data(processed).snapshot_sha256 == (
        load_validation_data(processed).snapshot_sha256
    )


# --- Failures ---


def rewrite_manifest(processed, change):
    path = processed / BY_SEASON_DIR / MANIFEST_FILE
    manifest = json.loads(path.read_text(encoding="utf-8"))
    change(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_missing_permitted_file_fails_clearly(processed):
    (processed / BY_SEASON_DIR / "2015-16.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="2015-16.parquet"):
        load_validation_data(processed)


def test_missing_manifest_fails_clearly(processed):
    (processed / BY_SEASON_DIR / MANIFEST_FILE).unlink()
    with pytest.raises(FileNotFoundError, match="per-season results have not been published"):
        load_validation_data(processed)


def test_permitted_season_missing_from_the_manifest_fails(processed):
    rewrite_manifest(processed, lambda m: m["seasons"].pop("2013-14"))
    with pytest.raises(DataContractError, match="2013-14: not listed"):
        load_validation_data(processed)


def test_altered_permitted_file_fails(processed):
    path = processed / BY_SEASON_DIR / "2012-13.parquet"
    part = pd.read_parquet(path)
    part.loc[0, "home_goals"] = part.loc[0, "home_goals"] + 1
    part.to_parquet(path, index=False)
    with pytest.raises(DataContractError, match="2012-13: result file does not match"):
        load_validation_data(processed)


def test_misplaced_or_orphan_rows_fail(processed):
    by_season = processed / BY_SEASON_DIR
    source, target = by_season / "2012-13.parquet", by_season / "2011-12.parquet"
    moved = pd.concat([pd.read_parquet(target), pd.read_parquet(source).iloc[:1]])
    moved.to_parquet(target, index=False)

    def update(manifest):
        manifest["seasons"]["2011-12"].update(rows=len(moved), sha256=sha256_file(target))

    rewrite_manifest(processed, update)
    with pytest.raises(
        DataContractError, match="2011-12: result rows that are not 2011-12 matches"
    ):
        load_validation_data(processed)


def test_incomplete_permitted_file_fails(processed):
    path = processed / BY_SEASON_DIR / "2014-15.parquet"
    short = pd.read_parquet(path).iloc[1:]
    short.to_parquet(path, index=False)
    rewrite_manifest(
        processed,
        lambda m: m["seasons"]["2014-15"].update(rows=len(short), sha256=sha256_file(path)),
    )
    with pytest.raises(DataContractError, match="finished matches without a result row"):
        load_validation_data(processed)


def test_match_table_changed_after_publication_fails(processed):
    matches = pd.read_parquet(processed / "match.parquet")
    matches.loc[0, "round"] = "changed"
    matches.to_parquet(processed / "match.parquet", index=False)
    with pytest.raises(DataContractError, match="different match table"):
        load_validation_data(processed)


# --- The commands use the restricted loader ---

CLEAN = GitState(commit="0123456789abcdef0123456789abcdef01234567", dirty=False, changed_paths=())


@pytest.fixture
def cli_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(commands_module, "read_git_state", lambda root: CLEAN)

    def forbidden(*args, **kwargs):
        raise AssertionError("the M2.2 full loader must not be used by the M2.3 commands")

    monkeypatch.setattr(pla.evaluation, "load_development_data", forbidden)
    monkeypatch.setattr(pla.evaluation.data, "load_development_data", forbidden)
    return write_processed_league(tmp_path / "processed"), tmp_path / "experiments"


def test_pla_run_and_compare_use_the_restricted_loader(cli_dirs, capsys):
    processed, experiments = cli_dirs
    common = ["--processed-dir", str(processed), "--experiments-dir", str(experiments)]
    for model, run_id in (("uniform", "uniform-1"), ("base-rate", "base-rate-1")):
        assert cli.main(["run", "--model", model, "--run-id", run_id, *common]) == 0
    assert cli.main(["runs", "compare", "base-rate-1", "uniform-1", *common]) == 0
    assert "log_loss (selection" in capsys.readouterr().out
    record = json.loads((experiments / "base-rate-1" / "run.json").read_text(encoding="utf-8"))
    config = record["evaluation"]["manifest"]["config"]
    assert config["data"]["result_access"] == "burn_in_and_validation_only"
    assert record["evaluation"]["scope"]["n_matches"] == 10 * 30  # ten validation seasons


@pytest.mark.parametrize(
    ("seasons", "message"),
    [("2021-22", "selection-holdout"), ("2023-24", "final-test"), ("2010-11", "burn-in")],
)
def test_protected_seasons_are_refused_before_any_data_is_read(
    cli_dirs, capsys, monkeypatch, seasons, message
):
    processed, experiments = cli_dirs

    def must_not_load(*args, **kwargs):
        raise AssertionError("data was loaded")

    monkeypatch.setattr(commands_module, "load_validation_data", must_not_load)
    code = cli.main(
        [
            "run",
            "--model",
            "uniform",
            "--run-id",
            "run-x",
            "--seasons",
            seasons,
            "--processed-dir",
            str(processed),
            "--experiments-dir",
            str(experiments),
        ]
    )
    assert code == 1
    assert message in capsys.readouterr().err
