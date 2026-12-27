"""Reliability tables and calibration reports (D-065). Invented data only."""

import math
import shutil
from fractions import Fraction

import numpy as np
import pytest
from stage_c_helpers import (
    CLEAN,
    FACTS,
    file_hashes,
    load_json,
    run_model,
    save_json,
    stored_forecasts,
    write_small_processed,
)

from pla import cli
from pla.evaluation.calibration import BIN_EDGES, binomial_range, reliability
from pla.experiments import (
    RunStoreError,
    build_calibration,
    load_run_result,
    load_validation_data,
    read_calibration,
    recheck_calibration,
    verify,
    verify_calibrations,
    write_calibration,
    write_run,
)
from pla.experiments import commands as commands_module
from pla.models import create_model

# --- Bins ---


def test_the_boundaries_are_the_written_decimals():
    assert len(BIN_EDGES) == 21 and BIN_EDGES[0] == 0.0 and BIN_EDGES[-1] == 1.0
    assert all(edge == float(f"{i * 5 / 100:.2f}") for i, edge in enumerate(BIN_EDGES))


def bin_of(p):
    """The home-win bin that holds a forecast with P(home) = p."""
    rest = (1 - p) / 2
    rows = reliability([[p, rest, 1 - p - rest]], [0])["by_outcome"]["home"]["bins"]
    (position,) = [i for i, row in enumerate(rows) if row["count"]]
    return position


@pytest.mark.parametrize("i", range(20))
def test_a_boundary_belongs_to_the_upper_bin(i):
    edge = BIN_EDGES[i]
    assert bin_of(edge) == i
    if i:
        assert bin_of(math.nextafter(edge, 0)) == i - 1
        assert bin_of(math.nextafter(edge, 1)) == i


def test_one_is_in_the_last_bin():
    assert bin_of(1.0) == bin_of(math.nextafter(1.0, 0)) == 19


# --- The range ---


@pytest.mark.parametrize("n", [1, 2, 7, 40])
@pytest.mark.parametrize("q", [0.001, 0.05, 0.25, 0.5, 0.93])
def test_the_range_equals_exact_rational_arithmetic(n, q):
    exact, cumulative = Fraction(q), Fraction(0)
    lower = upper = None
    for k in range(n + 1):
        cumulative += math.comb(n, k) * exact**k * (1 - exact) ** (n - k)
        lower = k if lower is None and cumulative >= Fraction(1, 40) else lower
        upper = k if upper is None and cumulative >= Fraction(39, 40) else upper
    assert binomial_range(n, q) == (lower, upper)


def test_range_limits():
    assert binomial_range(5, 0.0) == (0, 0) and binomial_range(5, 1.0) == (5, 5)
    low, high = binomial_range(3800, 0.45)
    assert low == pytest.approx(3800 * 0.45 - 1.96 * math.sqrt(3800 * 0.45 * 0.55), abs=1.5)
    assert high == pytest.approx(3800 * 0.45 + 1.96 * math.sqrt(3800 * 0.45 * 0.55), abs=1.5)
    for bad in ((0, 0.5), (5, 1.5), (5.0, 0.5)):
        with pytest.raises(ValueError):
            binomial_range(*bad)


# --- Tables ---


def test_a_table_worked_out_by_hand():
    probs = [[0.5, 0.3, 0.2], [0.52, 0.28, 0.2], [0.54, 0.26, 0.2], [0.1, 0.2, 0.7]]
    found = reliability(probs, [0, 0, 2, 2])
    home = found["by_outcome"]["home"]
    row = home["bins"][10]
    assert (row["lower"], row["upper"], row["count"], row["observed_count"]) == (0.5, 0.55, 3, 2)
    assert row["mean_forecast"] == pytest.approx(0.52, abs=1e-15)
    assert row["observed_frequency"] == 2 / 3
    assert (row["consistent_from"], row["consistent_to"], row["within"]) == (0, 3, True)
    assert home["bins"][0] == {
        "lower": 0.0,
        "upper": 0.05,
        "count": 0,
        "observed_count": 0,
        **dict.fromkeys(("mean_forecast", "observed_frequency")),
        **dict.fromkeys(("consistent_from", "consistent_to", "within")),
    }
    assert found["by_outcome"]["away"]["observed_count"] == 2
    assert found["by_outcome"]["draw"]["observed_count"] == 0
    pooled = found["all_outcomes"]
    assert pooled["count"] == 12 and pooled["observed_count"] == 4
    assert pooled["bins"][4]["count"] == 4 and "within" not in pooled["bins"][4]


def test_errors_that_cancel_in_the_pooled_table_stay_visible_by_outcome():
    """Home wins are far too rare and away wins far too common, in the same bin."""
    probs, outcomes = [[0.4, 0.2, 0.4]] * 200, [0] * 10 + [1] * 40 + [2] * 150
    found = reliability(probs, outcomes)
    row = {name: t["bins"][8] for name, t in found["by_outcome"].items()}
    assert row["home"]["within"] is False and row["away"]["within"] is False
    pooled = found["all_outcomes"]["bins"][8]
    assert pooled["observed_frequency"] == 0.4 == pytest.approx(pooled["mean_forecast"])


def test_input_order_and_the_input_itself_are_unaffected():
    rng = np.random.default_rng(1)
    probs, outcomes = rng.dirichlet([2, 1, 1], 300), rng.integers(0, 3, 300)
    kept = probs.copy()
    order = rng.permutation(300)
    assert reliability(probs, outcomes) == reliability(probs[order], outcomes[order])
    assert np.array_equal(probs, kept)


# --- Reports ---


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("calibration")
    processed = write_small_processed(root / "processed", protected="unreadable")
    data = load_validation_data(processed)
    for run_id, model_id in (("poisson-1", "poisson"), ("base-1", "base-rate")):
        run = run_model(data, create_model(model_id), run_id, seasons=("2011-12", "2012-13"))
        write_run(run, root / "experiments")
    return processed, data, root / "experiments"


@pytest.fixture
def store(built, tmp_path):
    return shutil.copytree(built[2], tmp_path / "experiments")


@pytest.fixture
def data(built):
    return built[1]


def test_report_contents(store, data):
    before = file_hashes(store)
    record = build_calibration(store, "poisson-1", data, **FACTS)
    assert file_hashes(store) == before
    outcomes = load_run_result(store, "poisson-1", data).per_match().set_index("match_id")
    p = stored_forecasts(store, "poisson-1")
    o = outcomes.loc[p.index, "outcome"].to_numpy()
    for k, name in enumerate(("home", "draw", "away")):
        table = record["by_outcome"][name]
        assert table["count"] == 24 and table["observed_count"] == int((o == k).sum())
        for row in table["bins"]:
            inside = (p.iloc[:, k] >= row["lower"]) & (p.iloc[:, k] < row["upper"])
            assert row["count"] == int(inside.sum())
            assert row["observed_count"] == int((inside.to_numpy() & (o == k)).sum())
    text = str(record)
    assert "match_id" not in text and "home_goals" not in text


def test_records_round_trip_and_are_immutable(store, data):
    record = build_calibration(store, "poisson-1", data, **FACTS)
    write_calibration(record, store)
    assert read_calibration(store, "poisson-1") == record
    assert recheck_calibration(store, "poisson-1", data) == record
    assert verify_calibrations(store).ok and verify(store).ok
    with pytest.raises(RunStoreError, match="already exists"):
        write_calibration(record, store)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r.update(record_format="pla.calibration.report/2"), "unknown record_format"),
        (lambda r: r["settings"]["bin_edges"].__setitem__(1, 0.06), "unknown calibration settings"),
        (lambda r: r["by_outcome"]["home"].update(observed_count=1), "home"),
        (lambda r: r["by_outcome"].pop("draw"), "by_outcome"),
        (lambda r: r["run"].update(run_id="base-1"), "run_id does not match"),
        (lambda r: r["run"].update(record_sha256="0" * 64), "run record"),
        (lambda r: r["run"].update(model_id="elo"), "run record"),
        (lambda r: first_bin(r).update(within=not first_bin(r)["within"]), "consistency range"),
        (lambda r: first_bin(r).update(count=first_bin(r)["count"] + 1), "home"),
    ],
)
def test_altered_reports_are_found_even_with_a_new_hash(store, data, change, message):
    record = build_calibration(store, "poisson-1", data, **FACTS)
    path = write_calibration(record, store)
    change(record)
    save_json(path, record)
    (error,) = verify_calibrations(store).errors
    assert message in error


def first_bin(record):
    return next(row for row in record["by_outcome"]["home"]["bins"] if row["count"])


def test_recheck_finds_consistent_but_wrong_counts(store, data):
    record = build_calibration(store, "poisson-1", data, **FACTS)
    path = write_calibration(record, store)
    write_calibration(build_calibration(store, "base-1", data, **FACTS), store)
    other = load_json(store / "calibration" / "base-1.json")
    record |= {k: other[k] for k in ("by_outcome", "all_outcomes")}
    save_json(path, record)
    assert verify_calibrations(store).ok  # stated limit: consistent in itself
    with pytest.raises(RunStoreError, match="differ"):
        recheck_calibration(store, "poisson-1", data)


def test_calibration_command(built, store, monkeypatch, capsys):
    monkeypatch.setattr(commands_module, "read_git_state", lambda root: CLEAN)
    command = ["runs", "calibration", "poisson-1", "--experiments-dir", str(store)]
    command += ["--processed-dir", str(built[0])]
    assert cli.main(command) == 0
    out = capsys.readouterr().out
    assert "Description only" in out and all(f"\n{n}\tn\t" in out for n in ("home", "draw", "away"))
    assert not (store / "calibration").exists()
    assert cli.main([*command, "--save"]) == 0 and cli.main([*command, "--recheck"]) == 0
    assert cli.main(["runs", "verify", "--experiments-dir", str(store)]) == 0
