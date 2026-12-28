"""The shared experiment reader refuses protected seasons by itself (D-036, D-060, D-069).

Invented projects only. The protected files, or the whole data folder, do not exist in these
tests, so any attempt to open one would fail with another error than the expected refusal.
"""

import pytest
from holdout_helpers import refuses
from stage_c_helpers import load_json, protected_files, save_json

from pla.evaluation.errors import FinalTestLockError, HoldoutLockError
from pla.experiments import holdout as h
from pla.experiments.data_access import (
    EXPERIMENT_SEASONS,
    load_validation_data,
    read_seasons,
)


class Pretender:
    """Has the right method, but is not a verified opening."""

    def authorise_reading(self, *_):
        return None


OPENINGS = {"none": None, "true": True, "text": "approved", "pretender": Pretender()}


@pytest.mark.parametrize("opening", OPENINGS.values(), ids=OPENINGS)
@pytest.mark.parametrize(
    "seasons",
    [h.SEASONS, h.HOLDOUT_SEASONS, ("2021-22",), ("2022-23",), (*EXPERIMENT_SEASONS, "2022-23")],
    ids=["all", "holdout", "first", "second", "history and second"],
)
def test_holdout_seasons_need_a_verified_opening(tmp_path, seasons, opening):
    absent = tmp_path / "absent"
    refuses(lambda: read_seasons(absent, seasons, opening), "verified holdout", HoldoutLockError)
    # The control: a permitted request does get as far as the missing files.
    refuses(lambda: read_seasons(absent, EXPERIMENT_SEASONS), "not found", FileNotFoundError)


@pytest.fixture
def opened(holdout_at):
    """A verified opening, after which every protected result file is removed."""
    project = holdout_at("opened")
    verified = project.verified()
    for path in protected_files(project.ws.processed):
        path.unlink()
    return project, verified


def test_an_opening_allows_only_its_own_folder_and_seasons(opened, tmp_path):
    project, verified = opened
    here = project.ws.processed
    message = "allows only its own data folder and seasons"
    refuses(lambda: read_seasons(tmp_path, h.SEASONS, verified), message)
    refuses(lambda: read_seasons(here, h.HOLDOUT_SEASONS, verified), message)
    refuses(lambda: read_seasons(here, (*EXPERIMENT_SEASONS, "2021-22"), verified), message)
    for seasons in (("2023-24",), (*h.SEASONS, "2023-24")):
        refuses(lambda s=seasons: read_seasons(here, s, verified), "never", FinalTestLockError)
    assert h.RESULTS_READ not in project.journal()
    # The control: the allowed request reaches the missing file, and the journal shows it.
    refuses(lambda: read_seasons(here, h.SEASONS, verified), "2021-22", FileNotFoundError)
    assert project.journal().count(h.RESULTS_READ) == 1


@pytest.mark.parametrize("change", ["opening gone", "opening", "freeze", "in memory", "data"])
def test_an_opening_that_no_longer_holds_allows_nothing(opened, change):
    project, verified = opened
    if change == "opening gone":
        project.file(h.OPENING).unlink()
    elif change in ("opening", "freeze"):
        path = project.file(f"{change}.json")
        record = load_json(path)
        record["created_at_utc"] = "2026-12-29T00:00:00+00:00"
        save_json(path, record)
    elif change == "in memory":
        verified.freeze["data"]["manifest_sha256"] = "0" * 64
    else:
        manifest = project.ws.processed / "match_result_by_season" / "manifest.json"
        manifest.write_bytes(manifest.read_bytes() + b"\n")
    refuses(
        lambda: read_seasons(project.ws.processed, h.SEASONS, verified),
        "record is missing|has changed since|data have changed",
    )
    assert h.RESULTS_READ not in project.journal()


def test_validation_access_is_unchanged_and_needs_no_opening(opened):
    project, _ = opened
    data = load_validation_data(project.ws.processed)
    assert data.seasons == EXPERIMENT_SEASONS
    again = read_seasons(project.ws.processed, EXPERIMENT_SEASONS)
    assert again.snapshot_sha256 == data.snapshot_sha256
    frozen = load_json(project.file(h.FREEZE))["data"]["validation_snapshot_sha256"]
    assert data.snapshot_sha256 == frozen
