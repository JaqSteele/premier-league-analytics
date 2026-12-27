"""Numerical core of the goals models (D-051, D-053 to D-055). Invented data only.

Reference values come from tests/references/goals_references.json, made with SciPy and mpmath by
scripts/goals_references.py, which shares no code with the project.
"""

import importlib.util
import json
import math

import numpy as np
import pytest

from pla import paths
from pla.models import goals_core as core
from pla.models.goals_core import (
    ConvergenceError,
    GoalsInputError,
    MatchData,
    ProbabilityError,
    fit_poisson,
    fit_rho,
    low_score_factors,
    outcome_probabilities,
    rho_interval,
    under_over_25,
)

REFERENCES = json.loads(
    (paths.REPO_ROOT / "tests" / "references" / "goals_references.json").read_text("utf-8")
)


EXTREME = json.loads(
    (paths.REPO_ROOT / "tests" / "references" / "goals_extreme_references.json").read_text("utf-8")
)


def data(home, away, x, y, w=None, n=None):
    w = np.ones(len(home)) if w is None else w
    return MatchData(home, away, x, y, w, max(*home, *away) + 1 if n is None else n)


def random_data(seed=0, n=8, m=60):
    rng = np.random.default_rng(seed)
    home = rng.integers(0, n, m)
    away = (home + rng.integers(1, n, m)) % n
    return data(home, away, rng.poisson(1.5, m), rng.poisson(1.1, m), rng.random(m), n)


# --- Objective, derivatives and identifiability ----------------------------------------------


def test_objective_and_derivatives_by_hand():
    # One match, 2-1, weight 1/2; b = 0, h = ln 2, a = (ln 3, 0), d = (0, ln 1.5).
    # lambda = 2 * 3 / 1.5 = 4 and mu = 1.
    o = core._observations(data([0], [1], [2], [1], [0.5]), 10.0, np.array([0.0, -0.1]))
    ln = math.log
    theta = np.array([0, ln(2), ln(3), 0, 0, ln(1.5)])
    penalty = 5 * (ln(3) ** 2 + 0.1**2 + 0 + (ln(1.5) + 0.1) ** 2)
    assert core._value(theta, o) == pytest.approx(
        0.5 * (4 - 2 * ln(4) + 1 - 0) + penalty, abs=1e-14
    )
    gradient, hessian = core._derivatives(theta, o)
    # w (lambda - x) = 1 and w (mu - y) = 0.
    assert gradient == pytest.approx(
        [1, 1, 1 + 10 * ln(3), 0 + 10 * 0.1, 0, -1 + 10 * (ln(1.5) + 0.1)], abs=1e-14
    )
    # w lambda = 2 on (b, h, a0, -d1) and w mu = 1/2 on (b, a1, -d0).
    home, away = np.array([1, 1, 1, 0, 0, -1]), np.array([1, 0, 0, 1, -1, 0])
    expected = 2 * np.outer(home, home) + 0.5 * np.outer(away, away)
    assert hessian == pytest.approx(expected + np.diag([0, 0, 10, 10, 10, 10]), abs=1e-14)


def test_derivatives_agree_with_central_differences():
    rng = np.random.default_rng(5)
    means = np.where(np.arange(8) % 3 == 0, -0.1, 0.0)
    o = core._observations(random_data(), 40.0, means)
    h = 1e-6
    for _ in range(10):
        theta = rng.normal(0, 0.3, 18)
        gradient, hessian = core._derivatives(theta, o)
        steps = h * np.eye(18)
        slope = [(core._value(theta + e, o) - core._value(theta - e, o)) / (2 * h) for e in steps]
        curve = [
            (core._derivatives(theta + e, o)[0] - core._derivatives(theta - e, o)[0]) / (2 * h)
            for e in steps
        ]
        assert np.abs(gradient - slope).max() <= 1e-6 * np.abs(gradient).max()
        assert np.abs(hessian - curve).max() <= 1e-6 * np.abs(hessian).max()
        assert np.array_equal(hessian, hessian.T)


def components_and_confounding(pairs, n):
    """C, and 1 if home advantage is confounded with strengths, by walking the bipartite graph.

    Nodes 0..n-1 are attacks and n..2n-1 defences. A direction that leaves every rate unchanged
    and has h = 1 needs potentials that differ by 1 across home edges and 0 across away edges.
    """
    edges = [e for i, j in pairs for e in ((i, n + j, 1), (j, n + i, 0))]
    potential, count, confounded = {}, 0, 1
    for root in range(2 * n):
        if root in potential:
            continue
        count += 1
        potential[root], queue = 0, [root]
        while queue:
            v = queue.pop()
            for a, d, gap in edges:
                if v in (a, d):
                    other, value = (d, potential[v] + gap) if v == a else (a, potential[v] - gap)
                    if other not in potential:
                        potential[other] = value
                        queue.append(other)
                    elif potential[other] != value:
                        confounded = 0
    return count, confounded


def nullity(pairs, n):
    home, away = zip(*pairs, strict=True)
    ones = [1] * len(pairs)
    o = core._observations(data(home, away, ones, ones, n=n), 1.0, np.zeros(n))
    hessian = core._derivatives(np.zeros(2 * n + 2), o)[1] - np.diag(o.penalty)
    return 2 * n + 2 - np.linalg.matrix_rank(hessian)


@pytest.mark.parametrize(
    ("pairs", "n", "expected"),
    [
        ([(0, 1)], 2, 2 + 1 + 1),
        ([(0, 1), (1, 0)], 2, 2 + 1 + 0),
        ([(i, j) for i in range(3) for j in range(3, 6)], 6, 2 + 1 + 1),
        ([(i, j) for i in range(6) for j in range(6) if i != j], 6, 1 + 1 + 0),
    ],
    ids=["one match", "home and away pair", "always home against always away", "round robin"],
)
def test_null_space_dimension_of_known_cases(pairs, n, expected):
    count, confounded = components_and_confounding(pairs, n)
    assert nullity(pairs, n) == count + 1 + confounded == expected


def test_null_space_dimension_is_c_plus_1_plus_delta():
    rng = np.random.default_rng(1101)
    seen = set()
    for _ in range(400):
        n = int(rng.integers(2, 7))
        pairs = [
            tuple(int(v) for v in rng.choice(n, 2, replace=False))
            for _ in range(int(rng.integers(1, 2 * n + 1)))
        ]
        if rng.random() < 0.3:
            pairs = [(min(p), max(p)) for p in pairs]
        count, confounded = components_and_confounding(pairs, n)
        seen.add(confounded)
        assert nullity(pairs, n) == count + 1 + confounded
    assert seen == {0, 1}


# --- Solver ----------------------------------------------------------------------------------


def test_centring_with_non_zero_prior_means():
    means = np.array([-0.1, 0, 0, -0.1, 0, 0, 0, 0.35])
    theta, _ = fit_poisson(random_data(3), 44.0, means)
    assert theta[2:10].sum() == pytest.approx(means.sum(), abs=1e-12)
    assert theta[10:].sum() == pytest.approx(means.sum(), abs=1e-12)
    zero, _ = fit_poisson(random_data(3), 44.0, np.zeros(8))
    assert zero[2:10].sum() == pytest.approx(0, abs=1e-12)


def test_diagnostics_satisfy_every_acceptance_rule():
    _, info = fit_poisson(random_data(4), 20.0, np.zeros(8))
    assert info.last_step <= core.STEP_TOLERANCE == 1e-10
    assert info.relative_gradient <= core.GRADIENT_TOLERANCE == 1e-12
    assert info.half_squared_decrement <= core.DECREMENT_TOLERANCE * (1 + abs(info.objective))
    assert core.DECREMENT_TOLERANCE == 1e-16
    assert (core.ARMIJO, core.MAX_HALVINGS, core.MAX_ITERATIONS) == (1e-4, 40, 50)
    assert core.ROUNDING_ALLOWANCE == 1e-12


def test_the_starting_point_does_not_matter():
    d = random_data(6)
    best, _ = fit_poisson(d, 20.0, np.zeros(8))
    rng = np.random.default_rng(6)
    halvings = 0
    for scale in [1.0] * 10 + [4.0] * 5:
        theta, info = fit_poisson(d, 20.0, np.zeros(8), start=rng.normal(0, scale, 18))
        assert np.abs(theta - best).max() <= 1e-9
        halvings += info.halvings
    assert halvings > 0  # the line search was exercised
    again, _ = fit_poisson(d, 20.0, np.zeros(8))
    assert np.array_equal(best, again)


def test_a_single_match_has_a_finite_solution():
    theta, _ = fit_poisson(data([0], [1], [2], [1]), 4.0, np.zeros(2))
    assert np.isfinite(theta).all()


@pytest.mark.parametrize(
    ("x", "y", "w"),
    [
        ([0, 0], [1, 2], [1, 1]),
        ([1, 2], [0, 0], [1, 1]),
        ([0, 2], [1, 1], [1, 0]),  # the only home goals have weight 0
        ([1, 1], [1, 1], [0, 0]),
    ],
)
def test_no_finite_solution_without_home_and_away_goals(x, y, w):
    with pytest.raises(GoalsInputError, match="no finite solution"):
        fit_poisson(data([0, 1], [1, 0], x, y, w), 4.0, np.zeros(2))


@pytest.mark.parametrize(
    "change",
    [
        {"w": [1, math.nan]},
        {"w": [1, math.inf]},
        {"w": [1, -1]},
        {"x": [1, 0.5]},
        {"x": [1, -1]},
        {"x": [1, math.nan]},
        {"x": ["1", "2"]},
        {"x": [1, 1, 1]},
        {"home": [0, 0], "away": [1, 0]},
        {"home": [0, 5]},
        {"home": [0, -1]},
        {"home": [0.0, 1.0]},
    ],
    ids=str,
)
def test_invalid_match_data_is_refused(change):
    valid = {"home": [0, 1], "away": [1, 0], "x": [1, 2], "y": [1, 1], "w": [1.0, 1.0], "n": 2}
    data(**valid)
    with pytest.raises(GoalsInputError):
        data(**valid | change)


@pytest.mark.parametrize(
    ("kappa", "means"),
    [
        (0.0, [0, 0]),
        (-1.0, [0, 0]),
        (math.nan, [0, 0]),
        (math.inf, [0, 0]),
        (4.0, [0, math.nan]),
        (4.0, [0]),
    ],
)
def test_invalid_penalties_are_refused(kappa, means):
    with pytest.raises(GoalsInputError):
        fit_poisson(data([0, 1], [1, 0], [1, 2], [1, 1]), kappa, np.array(means, float))


@pytest.mark.parametrize("rule", ["STEP_TOLERANCE", "GRADIENT_TOLERANCE", "DECREMENT_TOLERANCE"])
def test_each_acceptance_rule_is_required(rule, monkeypatch):
    monkeypatch.setattr(core, rule, -1.0)  # impossible to meet; the other two still can be
    with pytest.raises(ConvergenceError, match="no convergence in 50 iterations"):
        fit_poisson(random_data(), 20.0, np.zeros(8))


def test_solver_failures_raise(monkeypatch):
    d, zero = random_data(), np.zeros(8)
    with monkeypatch.context() as m:
        m.setattr(core, "MAX_ITERATIONS", 2)
        with pytest.raises(ConvergenceError, match="no convergence"):
            fit_poisson(d, 20.0, zero)
    real, calls = core._value, []
    with monkeypatch.context() as m:
        m.setattr(
            core,
            "_value",
            lambda t, o: real(t, o) if not calls.append(1) and len(calls) == 1 else math.inf,
        )
        with pytest.raises(ConvergenceError, match="line search failed after 40 halvings"):
            fit_poisson(d, 20.0, zero)
    assert len(calls) == 1 + 41
    for hessian, message in (
        (np.zeros((18, 18)), "positive definite"),
        (np.full((18, 18), np.nan), "finite"),
    ):
        with monkeypatch.context() as m:
            m.setattr(core, "_derivatives", lambda t, o, h=hessian: (np.ones(18), h))
            with pytest.raises(ConvergenceError, match=message):
                fit_poisson(d, 20.0, zero)
    with pytest.raises(ConvergenceError, match="finite"):
        fit_poisson(d, 20.0, zero, start=np.full(18, 1e6))
    with pytest.raises(GoalsInputError, match="wrong length"):
        fit_poisson(d, 20.0, zero, start=np.zeros(3))


# --- rho -------------------------------------------------------------------------------------


def rho_of(scores, lam, mu, w, lower, upper):
    x, y = zip(*scores, strict=True)
    return fit_rho(x, y, lam, mu, w, lower, upper)


def test_rho_interval_by_hand():
    assert rho_interval([2.0, 0.5], [1.0, 0.25]) == (-0.5, 0.5)
    assert rho_interval([0.5], [0.25]) == (-2.0, 1.0)  # the 1-1 factor limits rho to 1


def test_factors_are_never_negative_at_the_bounds():
    rng = np.random.default_rng(1202)
    lam, mu = np.exp(rng.uniform(math.log(1e-6), math.log(50), (2, 20000, 3)))
    for a, b in zip(lam, mu, strict=True):
        bounds = rho_interval(a, b)
        assert bounds[0] < 0 < bounds[1]
        smallest = [low_score_factors(a, b, rho).min() for rho in bounds]
        assert min(smallest) >= 0 and max(smallest) < 1e-15


def test_flat_objective_gives_rho_zero():
    no_low_scores = rho_of([(2, 0), (3, 1), (0, 2)], [1.5] * 3, [1.1] * 3, [1, 1, 1], -0.5, 0.5)
    no_weight = rho_of([(0, 0), (1, 1)], [1.5] * 2, [1.1] * 2, [0, 0], -0.5, 0.5)
    for fit in (no_low_scores, no_weight):
        assert (fit.rho, fit.status, fit.informative, fit.slope) == (0.0, "flat", 0, 0.0)


def test_interior_rho_by_hand():
    # One 1-1 and one 0-1 with lambda = 2: l' = -1/(1 - r) + 2/(1 + 2r) = 0 at r = 1/4.
    fit = rho_of([(1, 1), (0, 1)], [2, 2], [1, 1], [1, 1], -0.5, 0.5)
    assert fit.status == "interior" and fit.rho == pytest.approx(0.25, abs=1e-14)
    assert fit.zero_likelihood_at_lower and not fit.zero_likelihood_at_upper
    # The factor of 0-1 is 0 at -1/2; that of 1-1 is 1/2 at 1/2.


def test_finite_likelihood_bounds_are_valid_solutions():
    lower = rho_of([(1, 1)], [1.2], [1.1], [1], -0.4, 0.5)  # 1-1 alone wants rho -> -infinity
    assert (lower.rho, lower.status, lower.zero_likelihood_at_lower) == (-0.4, "lower bound", False)
    assert lower.slope == pytest.approx(-1 / 1.4)
    upper = rho_of([(0, 1)], [1.2], [0.5], [1], -1 / 1.2, 1.0)
    assert (upper.rho, upper.status, upper.zero_likelihood_at_upper) == (1.0, "upper bound", False)
    assert upper.zero_likelihood_at_lower


@pytest.mark.parametrize("weight", [1.0, 1e-3, 1e-9, 1e-14, 1e-18, 1e-300])
@pytest.mark.parametrize("side", [-1, 1])
def test_zero_likelihood_bounds_are_never_returned(weight, side):
    """Thirty matches push rho to a bound at which one observed score would be impossible."""
    if side < 0:
        scores, lam, mu = [(1, 1)] * 30 + [(0, 1)], [1.2] * 30 + [2.5], [1.1] * 30 + [0.4]
    else:
        scores, lam, mu = [(0, 1)] * 30 + [(0, 0)], [1.2] * 30 + [1.6], [0.9] * 30 + [1.25]
    lower, upper = rho_interval(lam, mu)
    w = np.array([1.0] * 30 + [weight])
    fit = rho_of(scores, lam, mu, w, lower, upper)
    assert fit.status == "interior" and lower < fit.rho < upper
    assert (fit.zero_likelihood_at_lower, fit.zero_likelihood_at_upper) == (side < 0, side > 0)
    s = np.array([-1.0] * 30 + [2.5]) if side < 0 else np.array([1.2] * 30 + [-(1.6 * 1.25)])

    def likelihood(rho):
        return float(w @ np.log1p(s * rho))

    assert math.isfinite(likelihood(fit.rho))
    # Nothing on a grid, nor any of the nearest floats, is better by more than rounding.
    others = [*np.linspace(lower, upper, 2003)[1:-1], *(fit.rho + k * 1e-15 for k in range(-3, 4))]
    others = [r for r in others if (1 + s * r > 0).all()]
    assert max(likelihood(r) for r in others) <= likelihood(fit.rho) + 1e-13


@pytest.mark.parametrize("case", range(len(REFERENCES["rho"])))
def test_rho_agrees_with_50_digit_references(case):
    c = REFERENCES["rho"][case]
    names = ("home_goals", "away_goals", "lam", "mu", "weights", "lower", "upper")
    fit = fit_rho(*(c[name] for name in names))
    assert fit.status == c["status"]
    # The stopping rule guarantees 1e-14; evaluating l' adds rounding of a similar size.
    assert fit.rho == pytest.approx(c["rho"], abs=3e-14)


def test_references_include_every_rho_status():
    assert {c["status"] for c in REFERENCES["rho"]} == {
        "flat",
        "interior",
        "lower bound",
        "upper bound",
    }


def test_rho_stopping_rule_proves_the_bracket(monkeypatch):
    """With exact slopes, l' changes sign within the tolerance on each side of the answer."""
    from fractions import Fraction

    rng = np.random.default_rng(9)
    checked = 0
    for _ in range(60):
        n = int(rng.integers(3, 30))
        lam, mu = np.exp(rng.normal(0.2, 0.4, (2, n)))
        x, y = rng.integers(0, 2, (2, n))
        w = rng.random(n)
        fit = fit_rho(x, y, lam, mu, w, *rho_interval(lam, mu))
        if fit.status != "interior":
            continue
        s = np.select([(x == 0) & (y == 0), x == 0, y == 0], [-lam * mu, lam, mu], -1.0)
        slack = Fraction(3 * core.RHO_TOLERANCE)

        low, high = (
            sum(
                Fraction(a) * Fraction(b) / (1 + Fraction(b) * rho)
                for a, b in zip(w, s, strict=True)
            )
            for rho in (Fraction(fit.rho) - slack, Fraction(fit.rho) + slack)
        )
        assert low > 0 > high
        checked += 1
    assert checked > 20
    monkeypatch.setattr(core, "MAX_RHO_ITERATIONS", 1)
    with pytest.raises(ConvergenceError, match="rho: no convergence in 1 iterations"):
        rho_of([(1, 1), (0, 1)], [2, 2], [1, 1], [1, 1], -0.5, 0.5)


@pytest.mark.parametrize(
    "change",
    [
        {"lower": math.nan},
        {"upper": math.nan},
        {"lower": -math.inf},
        {"upper": math.inf},
        {"lower": 0.0},
        {"upper": 0.0},
        {"lower": -0.6},  # wider than the observed 0-1 with lambda = 2 allows
        {"weights": [1, -1]},
        {"weights": [1, math.nan]},
        {"home_goals": [0.5, 0]},
        {"home_goals": [-1, 0]},
        {"home_goals": [math.nan, 0]},
        {"home_goals": [1]},
        {"lam": [2, math.nan]},
        {"lam": [2, math.inf]},
        {"mu": [1, 0]},
        {"mu": [1, -1]},
    ],
    ids=str,
)
def test_invalid_rho_inputs_are_refused(change):
    valid = {
        "home_goals": [1, 0], "away_goals": [1, 1], "lam": [2, 2], "mu": [1, 1],
        "weights": [1, 1], "lower": -0.5, "upper": 0.5,
    }  # fmt: skip
    fit_rho(**valid)
    with pytest.raises(GoalsInputError):
        fit_rho(**valid | change)


@pytest.mark.parametrize("rho", [math.nan, math.inf, -math.inf, -0.6, 1.1])
def test_inadmissible_or_non_finite_rho_is_never_repaired(rho):
    with pytest.raises(GoalsInputError):
        outcome_probabilities(2.0, 1.0, rho)


def test_reference_sampler_refuses_non_finite_and_inadmissible_rho():
    path = paths.REPO_ROOT / "scripts" / "goals_references.py"
    spec = importlib.util.spec_from_file_location("goals_references", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = np.random.default_rng(0)
    x, y = module.sample_scores(rng, [1.4] * 50, [1.1] * 50, -0.1)
    assert len(x) == len(y) == 50
    for rho in (math.nan, math.inf, -math.inf, -0.8):
        with pytest.raises(ValueError, match="rho"):
            module.sample_scores(rng, [1.4], [1.1], rho)
    with pytest.raises(ValueError, match="rates"):
        module.sample_scores(rng, [math.nan], [1.1], 0.0)


# --- Probabilities ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", range(len(REFERENCES["probabilities"])))
def test_probabilities_agree_with_50_digit_references(case):
    c = REFERENCES["probabilities"][case]
    result = outcome_probabilities(c["lam"], c["mu"], c["rho"])
    assert result == pytest.approx(c["outcomes"], abs=1e-12, rel=0)
    # Relative error matters for small values. It is largest (3e-7) for two rates of 1e-6 with rho
    # at its lower bound, where the omitted mass of 1.7e-19 is compared with 5e-13.
    assert result == pytest.approx(c["outcomes"], abs=0, rel=1e-6)
    if "under_over" in c:
        both = under_over_25(c["lam"], c["mu"])
        assert both == pytest.approx(c["under_over"], abs=0, rel=1e-13)
        assert min(both) > 0


def test_rho_zero_is_exactly_independent_poisson():
    for lam, mu in ((1.5, 1.1), (0.01, 40.0), (3.3, 0.2)):
        assert outcome_probabilities(lam, mu, 0.0) == outcome_probabilities(lam, mu)
        assert outcome_probabilities(lam, mu, -0.0) == outcome_probabilities(lam, mu)


def test_supported_range_including_both_rho_bounds():
    rates = np.geomspace(1e-6, 50, 15)
    rates[[0, -1]] = core.RATE_RANGE
    smallest = 1.0
    for lam in rates:
        for mu in rates:
            assert min(under_over_25(lam, mu)) > 0
            for rho in (0.0, *rho_interval([lam], [mu])):
                p = outcome_probabilities(lam, mu, rho)
                assert abs(math.fsum(p) - 1) <= 1e-12
                smallest = min(smallest, *p)
    assert 0 < smallest < 1e-20


@pytest.mark.parametrize(
    "rate", [0.0, -1.0, 9.9e-7, 50.0001, math.inf, -math.inf, math.nan], ids=str
)
def test_unsupported_rates_are_refused(rate):
    for function in (outcome_probabilities, under_over_25):
        for pair in ((rate, 1.0), (1.0, rate)):
            with pytest.raises(GoalsInputError, match="unsupported goal rates"):
                function(*pair)


def test_omitted_mass_is_bounded():
    for rate in [*np.geomspace(1e-6, 50, 200), 50.0]:
        n = core.goal_cutoff(rate)
        logs = [k * math.log(rate) - rate - math.lgamma(k + 1) for k in range(n + 1, n + 150)]
        omitted = math.fsum(math.exp(v) for v in logs)
        assert omitted <= core.tail_bound(rate, n) * (1 + 1e-12)
        assert core.tail_bound(rate, n) <= core.MARGINAL_OMITTED == 1e-15
        assert n == max(1, int(rate)) or core.tail_bound(rate, n - 1) > 1e-15
    assert core.tail_bound(50.0, 10) == 1.0  # no useful bound this far below the mean


def test_under_25_is_unchanged_by_the_dixon_coles_correction():
    for lam, mu in ((1.5, 1.1), (0.4, 2.7), (0.05, 0.02), (4.0, 3.0)):
        under = under_over_25(lam, mu)[0]
        for rho in (0.0, *rho_interval([lam], [mu])):
            tau = dict(
                zip([(0, 0), (0, 1), (1, 0), (1, 1)], low_score_factors(lam, mu, rho), strict=True)
            )
            total = math.fsum(
                tau.get((x, y), 1.0)
                * math.exp(-lam - mu) * lam**x * mu**y / math.factorial(x) / math.factorial(y)
                for x in range(3)
                for y in range(3 - x)
            )  # fmt: skip
            assert total == pytest.approx(under, abs=1e-15, rel=1e-13)


def test_over_25_keeps_its_digits_when_one_minus_under_would_be_zero():
    under, over = under_over_25(1e-6, 1e-6)
    assert under == 1.0 and 1 - under == 0.0
    assert over == pytest.approx((2e-6) ** 3 / 6, rel=1e-5)
    low, high = under_over_25(0.5, 0.5 - 1e-12), under_over_25(0.5, 0.5)
    assert low == pytest.approx(high, abs=1e-11)  # no jump where the formula changes


@pytest.mark.parametrize(
    "values",
    [(0.5, 0.5, 0.0), (1.1, -0.1), (math.nan, 0.5), (math.inf, 0.5), (0.5, 0.5 + 2e-12)],
    ids=str,
)
def test_invalid_probabilities_stop_the_calculation(values):
    with pytest.raises(ProbabilityError):
        core._check_probabilities(values)


# --- Probabilities next to 0 and 1 (D-055) ---------------------------------------------------

LOPSIDED = (0.12319740618451323, 45.28194235865019)
TINY = 1.000691083300461e-6


def assert_valid(probabilities):
    assert all(math.isfinite(p) and 0 < p <= 1 for p in probabilities), probabilities
    assert abs(math.fsum(probabilities) - 1) <= 1e-12


def test_regression_under_exceeded_one():
    under, over = under_over_25(TINY, TINY)  # was 1.0000000000000002 and 1.336e-18
    assert_valid((under, over))
    assert under == 1.0 and over == pytest.approx((2 * TINY) ** 3 / 6, rel=1e-5)


def test_regression_away_win_exceeded_one():
    home, draw, away = outcome_probabilities(*LOPSIDED, 0.0)  # away was 1.0000000000000087
    assert_valid((home, draw, away))
    assert away == 1.0
    assert (home, draw) == core._direct_outcomes(*LOPSIDED, 0.0)[:2]  # kept as calculated


@pytest.mark.parametrize("case", range(len(EXTREME["outcomes"])))
def test_extreme_outcomes_agree_with_50_digit_references(case):
    c = EXTREME["outcomes"][case]
    result = outcome_probabilities(c["lam"], c["mu"], c["rho"])
    assert_valid(result)
    assert result == pytest.approx(c["outcomes"], abs=1e-13, rel=0)


@pytest.mark.parametrize("case", range(len(EXTREME["under_over"])))
def test_extreme_binary_probabilities_agree_with_80_digit_references(case):
    c = EXTREME["under_over"][case]
    result = under_over_25(c["lam"], c["mu"])
    assert_valid(result)
    assert result == pytest.approx(c["under_over"], abs=0, rel=1e-13)


def test_dense_sweep_of_supported_rates():
    """Lopsided, tiny, large and equal rates, with rho at 0, at both bounds and between."""
    rates = [*np.geomspace(1e-6, 1, 13)[:-1], *np.linspace(1, 50, 45)]
    rates[0] = 1e-6
    complemented = 0
    for lam in rates:
        for mu in rates:
            lower, upper = rho_interval([lam], [mu])
            for rho in (0.0, lower, upper, lower / 2, upper / 2):
                result = outcome_probabilities(lam, mu, rho)
                assert_valid(result)
                direct = core._direct_outcomes(lam, mu, rho)
                assert abs(math.fsum(direct) - 1) <= 1e-13
                rest = math.fsum(sorted(direct)[:2])
                top = direct.index(max(direct))
                expected = [
                    1 - rest if k == top and rest < 1e-6 else p for k, p in enumerate(direct)
                ]
                assert list(result) == expected  # nothing else changes, bit for bit
                complemented += rest < 1e-6
            assert_valid(under_over_25(lam, mu))
    assert complemented > 1000


def test_dense_sweep_of_small_and_transitional_totals():
    for s in [*np.geomspace(2e-6, 1.2, 4000), *np.linspace(0.99, 1.01, 401)]:
        for share in (0.5, 0.2, 0.93):
            lam, mu = max(s * share, 1e-6), max(s * (1 - share), 1e-6)
            under, over = under_over_25(lam, mu)
            assert_valid((under, over))
            assert (under, over) == under_over_25(mu, lam)


def test_the_under_over_formulas_meet_at_a_total_of_one():
    below, at = under_over_25(0.5, 0.5 - 2**-53), under_over_25(0.5, 0.5)
    assert 0.5 + (0.5 - 2**-53) < 1
    assert np.abs(np.subtract(below, at)).max() <= 5e-16


@pytest.mark.parametrize("small", [0.001, 0.3, 1.0])
@pytest.mark.parametrize("home_favourite", [True, False])
def test_no_material_jump_where_the_complement_starts(small, home_favourite):
    def pair(large):
        return (large, small) if home_favourite else (small, large)

    def rest(large):
        return math.fsum(sorted(core._direct_outcomes(*pair(large), 0.0))[:2])

    low, high = small, 50.0  # the smaller two total more than 1e-6 at `low`, less at `high`
    while np.nextafter(low, high) < high:
        middle = (low + high) / 2
        low, high = (middle, high) if rest(middle) >= core.COMPLEMENT_BELOW else (low, middle)
    before, after = (outcome_probabilities(*pair(v), 0.0) for v in (low, high))
    top = 0 if home_favourite else 2
    assert before == core._direct_outcomes(*pair(low), 0.0)  # not complemented
    assert after[top] == 1 - math.fsum(p for k, p in enumerate(after) if k != top)
    assert abs(before[top] - after[top]) <= 5e-15
    assert_valid(before)
    assert_valid(after)


def test_the_complement_is_symmetric_and_keeps_the_small_probabilities():
    assert core.COMPLEMENT_BELOW == 1e-6
    a, b = 4e-7, 5e-7
    for top in range(3):
        for small in ((a, b), (b, a)):
            values = list(small)
            values.insert(top, 1 - 9e-7 + 3e-14)  # a dominant value with rounding error
            expected = list(values)
            expected[top] = 1 - math.fsum(small)
            assert core._complement_dominant(tuple(values)) == tuple(expected)
    at_limit = (0.999999, 1e-6 - 1e-9, 1e-9)
    assert math.fsum(at_limit[1:]) == 1e-6
    assert core._complement_dominant(at_limit) == at_limit  # strictly below 1e-6 only
    tiny = (1.0000000000000087, 5e-324, 1e-300)
    assert core._complement_dominant(tiny) == (1.0, 5e-324, 1e-300)


def test_swapping_the_teams_swaps_the_probabilities():
    rng = np.random.default_rng(12)
    for lam, mu in np.exp(rng.uniform(math.log(1e-6), math.log(50), (300, 2))):
        for rho in (0.0, *rho_interval([lam], [mu])):
            one, other = outcome_probabilities(lam, mu, rho), outcome_probabilities(mu, lam, rho)
            assert one == pytest.approx(other[::-1], abs=1e-15, rel=0)
            if rho == 0:
                assert one == other[::-1]


@pytest.mark.parametrize(
    ("values", "problem"),
    [
        ((1 - 9e-7 + 2e-12, 4e-7, 5e-7), "do not sum to 1"),  # would look valid afterwards
        ((1 + 1e-9, 4e-7, 5e-7), "do not sum to 1"),
        ((1.0, 0.0, 1e-9), "finite and positive"),
        ((1.0, -1e-20, 1e-9), "finite and positive"),
        ((1.0, math.nan, 1e-9), "finite and positive"),
        ((math.inf, 1e-9, 1e-9), "finite and positive"),
    ],
    ids=str,
)
def test_invalid_intermediate_vectors_are_not_hidden_by_the_complement(
    values, problem, monkeypatch
):
    monkeypatch.setattr(core, "_direct_outcomes", lambda *_: values)
    with pytest.raises(ProbabilityError, match=problem):
        outcome_probabilities(1.5, 1.1)


def test_final_probabilities_above_one_are_refused():
    above = math.nextafter(1.0, 2.0)
    for values in (
        (above, 1e-18),
        (1e-18, above),
        (1e-20, above, 1e-20),
        (1 + 5e-13, 1e-14, 1e-14),
    ):
        assert abs(math.fsum(values) - 1) <= core.SUM_TOLERANCE  # the sum alone looks fine
        with pytest.raises(ProbabilityError, match="at most 1"):
            core._check_probabilities(values)
    assert core._check_probabilities((1.0, 1e-18)) == (1.0, 1e-18)


def test_extreme_probabilities_are_deterministic():
    cases = [(c["lam"], c["mu"], c["rho"]) for c in EXTREME["outcomes"]]
    assert [outcome_probabilities(*c) for c in cases] == [outcome_probabilities(*c) for c in cases]
