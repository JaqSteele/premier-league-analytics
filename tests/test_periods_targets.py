"""Season roles (D-032) and the restricted Targets interface (D-033). Synthetic data only."""

import dataclasses
from datetime import date

import pytest
from league_helpers import league

from pla.evaluation import (
    FINAL_TEST_SEASONS,
    AlignmentError,
    FinalTestLockError,
    HoldoutLockError,
    ScopeError,
    TemporalIntegrityError,
    build_scope,
    development_data_from_frames,
)
from pla.evaluation.periods import (
    BURN_IN_SEASONS,
    HOLDOUT_SEASONS,
    VALIDATION_SEASONS,
    check_scorable,
    season_role,
)
from pla.evaluation.targets import TARGET_COLUMNS, Targets, make_targets


@pytest.fixture(scope="module")
def data():
    matches, results, _ = league()
    return development_data_from_frames(matches, results)


# --- Season roles ---


def test_roles_partition_the_development_seasons():
    roles = (*BURN_IN_SEASONS, *VALIDATION_SEASONS, *HOLDOUT_SEASONS)
    expected = tuple(f"{y}-{(y + 1) % 100:02d}" for y in range(2010, 2023))
    assert roles == expected  # disjoint, chronological, all 13 development seasons
    assert len(set(roles)) == 13
    assert HOLDOUT_SEASONS[-1] < FINAL_TEST_SEASONS[0]
    assert BURN_IN_SEASONS == ("2010-11",)
    assert VALIDATION_SEASONS[0] == "2011-12" and VALIDATION_SEASONS[-1] == "2020-21"
    assert HOLDOUT_SEASONS == ("2021-22", "2022-23")


@pytest.mark.parametrize(
    ("season", "role"),
    [
        ("2010-11", "burn_in"),
        ("2011-12", "validation"),
        ("2020-21", "validation"),
        ("2021-22", "holdout"),
        ("2022-23", "holdout"),
        ("2023-24", "final_test"),
        ("2030-31", "final_test"),
        ("2009-10", "unassigned"),
    ],
)
def test_season_role(season, role):
    assert season_role(season) == role


def test_only_validation_scopes_are_scorable(data):
    check_scorable(build_scope(data, ["2011-12", "2012-13"]), data)
    with pytest.raises(HoldoutLockError, match="selection-holdout"):
        check_scorable(build_scope(data, ["2021-22"]), data)
    with pytest.raises(ScopeError, match="burn-in seasons are history only"):
        check_scorable(build_scope(data, ["2010-11"]), data)
    with pytest.raises(HoldoutLockError):
        check_scorable(build_scope(data, ["2011-12", "2021-22"]), data)
    with pytest.raises(ScopeError, match="burn-in"):
        check_scorable(build_scope(data, ["2010-11", "2011-12"]), data)


def test_unassigned_seasons_are_not_scorable():
    rows = league(dev_seasons=("2009-10", "2011-12"))
    data = development_data_from_frames(rows[0], rows[1])
    with pytest.raises(ScopeError, match="without a scoring role"):
        check_scorable(build_scope(data, ["2009-10"]), data)


def test_final_test_seasons_never_reach_a_scope(data):
    with pytest.raises(FinalTestLockError):
        build_scope(data, ["2023-24"])


# --- Targets ---


def first_date_ids(data, season="2011-12"):
    matches = data.matches()
    first = matches.loc[matches["season"] == season, "match_date"].min()
    return first, sorted(matches.loc[matches["match_date"] == first, "match_id"])


def test_targets_have_exactly_the_five_pre_match_fields(data):
    as_of, ids = first_date_ids(data)
    targets = make_targets(data, list(reversed(ids)), as_of)
    frame = targets.frame()
    assert TARGET_COLUMNS == ("match_id", "season", "match_date", "home_team_id", "away_team_id")
    assert list(frame.columns) == list(TARGET_COLUMNS)
    assert "status" not in frame.columns
    assert not {"home_goals", "away_goals"} & set(frame.columns)
    assert list(frame["match_id"]) == ids  # sorted by match_id
    assert targets.match_ids == tuple(ids)
    assert len(targets) == len(ids)
    assert targets.as_of == as_of
    assert all(d == as_of for d in frame["match_date"])


def test_targets_frame_is_a_copy(data):
    as_of, ids = first_date_ids(data)
    targets = make_targets(data, ids, as_of)
    copy = targets.frame()
    copy.loc[0, "home_team_id"] = "changed"
    assert "changed" not in set(targets.frame()["home_team_id"])


def test_targets_reject_other_dates_unknown_and_locked_matches(data):
    as_of, ids = first_date_ids(data)
    with pytest.raises(TemporalIntegrityError, match="targets not dated"):
        make_targets(data, ids, date(as_of.year, as_of.month, as_of.day + 1))
    with pytest.raises(AlignmentError, match="unknown matches"):
        make_targets(data, [*ids, "nope"], as_of)
    with pytest.raises(FinalTestLockError, match="final-test"):
        make_targets(data, ["2023-24-r01-0"], date(2023, 8, 14))
    with pytest.raises(AlignmentError, match="must not be empty"):
        make_targets(data, [], as_of)
    with pytest.raises(AlignmentError, match="duplicate"):
        make_targets(data, [ids[0], ids[0]], as_of)
    with pytest.raises(AlignmentError, match="collection of strings"):
        make_targets(data, ids[0], as_of)
    with pytest.raises(TemporalIntegrityError, match="datetime.date"):
        make_targets(data, ids, "2011-08-14")


def test_targets_cannot_be_constructed_or_replaced(data):
    as_of, ids = first_date_ids(data)
    targets = make_targets(data, ids, as_of)
    with pytest.raises(TypeError, match="make_targets"):
        Targets(as_of, targets.frame())
    with pytest.raises(TypeError, match="make_targets"):
        dataclasses.replace(targets)
    with pytest.raises(TypeError, match="make_targets"):
        dataclasses.replace(targets, as_of=date(2000, 1, 1))
    assert "_token" not in vars(targets)
