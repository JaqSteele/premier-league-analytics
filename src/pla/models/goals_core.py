"""Numerical core of the goals models (decisions D-051 and D-053 to D-055). Pure functions only.

Match k has home team i, away team j, goals x and y and weight w. Team strengths are attack a and
defence d (higher is better), b is the log rate of an average away team and h the home advantage:

    log lambda = b + h + a_i - d_j,   log mu = b + a_j - d_i

`fit_poisson` minimises the summed, weighted and penalised objective

    F = sum w (lambda - x log lambda + mu - y log mu)
        + kappa / 2 (sum (a_i - m_i)^2 + sum (d_i - m_i)^2),

in which b and h are not penalised. It is strictly convex if any match has positive weight, and
has a finite minimum exactly when the weighted totals of home goals and of away goals are both
positive. At the minimum the attacks, and the defences, each sum to the sum of the prior means m.

`fit_rho` is the second stage of the simplified two-stage Dixon-Coles estimator: it maximises
sum w log tau over rho with the Poisson rates held fixed. It is a plug-in estimator, not the
jointly fitted model of Dixon and Coles (1997); neither consistency nor equivalence is claimed.

Nothing here clips, rescales or repairs a value, and nothing falls back to another method:
whatever cannot be calculated within the documented limits raises.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# --- Fixed numerical settings (D-054, D-055) -------------------------------------------------

STEP_TOLERANCE = 1e-10  # absolute: largest change of any parameter (log-rate units)
GRADIENT_TOLERANCE = 1e-12  # relative to 1 + the sum of the absolute terms of each component
DECREMENT_TOLERANCE = 1e-16  # half the squared Newton decrement, relative to 1 + |F|
ARMIJO = 1e-4
ROUNDING_ALLOWANCE = 1e-12  # line search only: an increase up to this times (1 + |F|) is rounding
MAX_HALVINGS = 40
MAX_ITERATIONS = 50

RHO_TOLERANCE = 1e-14  # absolute: half-width of the interval shown to contain the maximiser
MAX_RHO_ITERATIONS = 400

RATE_RANGE = (1e-6, 50.0)
MARGINAL_OMITTED = 1e-15  # per team, so at most 2e-15 of the joint distribution
SUM_TOLERANCE = 1e-12
COMPLEMENT_BELOW = 1e-6  # numerical constant, not a hyperparameter: see `_complement_dominant`


class GoalsInputError(ValueError):
    """The inputs cannot be used: invalid values, or no finite solution exists."""


class ConvergenceError(RuntimeError):
    """A numerical method did not meet its acceptance rule. There is no fallback."""


class ProbabilityError(ArithmeticError):
    """Calculated probabilities are not finite, not positive, above 1, or do not sum to 1."""


def _finite(*arrays: np.ndarray) -> bool:
    return all(bool(np.isfinite(a).all()) for a in arrays)


# --- Penalised Poisson objective -------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class MatchData:
    """Weighted scores of past matches. Teams are positions 0 to n_teams - 1."""

    home: np.ndarray
    away: np.ndarray
    home_goals: np.ndarray
    away_goals: np.ndarray
    weights: np.ndarray
    n_teams: int

    def __post_init__(self) -> None:
        for name, kind in (
            ("home", np.int64),
            ("away", np.int64),
            ("home_goals", np.float64),
            ("away_goals", np.float64),
            ("weights", np.float64),
        ):
            given = np.asarray(getattr(self, name))
            if given.ndim != 1 or given.dtype.kind not in ("iu" if kind is np.int64 else "iuf"):
                raise GoalsInputError(f"{name} must be a one-dimensional array of numbers")
            value = given.astype(kind)  # a copy, so later changes by the caller cannot matter
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        columns = (self.home, self.away, self.home_goals, self.away_goals, self.weights)
        if len({len(c) for c in columns}) != 1:
            raise GoalsInputError("the match columns must have equal lengths")
        if not _finite(*columns[2:]) or (self.weights < 0).any():
            raise GoalsInputError("goals and weights must be finite and weights not negative")
        for goals in (self.home_goals, self.away_goals):
            if (goals < 0).any() or (goals != np.floor(goals)).any():
                raise GoalsInputError("goals must be whole numbers >= 0")
        teams = np.concatenate([self.home, self.away])
        if ((teams < 0) | (teams >= self.n_teams)).any() or (self.home == self.away).any():
            raise GoalsInputError("each match needs two different known teams")


@dataclass(frozen=True, eq=False)
class _Observations:
    """Two Poisson observations per match, home goals then away goals, and the penalty."""

    attack: np.ndarray
    defence: np.ndarray
    is_home: np.ndarray
    goals: np.ndarray
    weights: np.ndarray
    n: int
    penalty: np.ndarray
    centre: np.ndarray


def _observations(data: MatchData, kappa: float, prior_means: np.ndarray) -> _Observations:
    means = np.asarray(prior_means, dtype=np.float64)
    if means.shape != (data.n_teams,) or not _finite(means):
        raise GoalsInputError("there must be one finite prior mean per team")
    if not (math.isfinite(kappa) and kappa > 0):
        raise GoalsInputError("kappa must be finite and positive")
    return _Observations(
        attack=np.concatenate([data.home, data.away]),
        defence=np.concatenate([data.away, data.home]),
        is_home=np.concatenate([np.ones(len(data.home)), np.zeros(len(data.home))]),
        goals=np.concatenate([data.home_goals, data.away_goals]),
        weights=np.concatenate([data.weights, data.weights]),
        n=data.n_teams,
        penalty=np.concatenate([[0.0, 0.0], np.full(2 * data.n_teams, float(kappa))]),
        centre=np.concatenate([[0.0, 0.0], means, means]),
    )


def _log_rates(theta: np.ndarray, o: _Observations) -> np.ndarray:
    attack, defence = theta[2 : 2 + o.n], theta[2 + o.n :]
    return theta[0] + theta[1] * o.is_home + attack[o.attack] - defence[o.defence]


def _value(theta: np.ndarray, o: _Observations) -> float:
    eta = _log_rates(theta, o)
    deviation = theta - o.centre
    return float(o.weights @ (np.exp(eta) - o.goals * eta)) + 0.5 * float(o.penalty @ deviation**2)


def _derivatives(theta: np.ndarray, o: _Observations) -> tuple[np.ndarray, np.ndarray]:
    """Gradient and Hessian, in the order b, h, attacks, defences."""
    n = o.n
    rate = np.exp(_log_rates(theta, o))
    r = o.weights * (rate - o.goals)
    gradient = np.concatenate(
        [
            [r.sum(), (r * o.is_home).sum()],
            np.bincount(o.attack, r, n),
            -np.bincount(o.defence, r, n),
        ]
    ) + o.penalty * (theta - o.centre)

    v = o.weights * rate
    v_home = v * o.is_home
    a, d = slice(2, 2 + n), slice(2 + n, 2 + 2 * n)
    upper = np.zeros((2 * n + 2, 2 * n + 2))
    upper[0, 0], upper[0, 1], upper[1, 1] = v.sum(), v_home.sum(), v_home.sum()
    upper[0, a], upper[1, a] = np.bincount(o.attack, v, n), np.bincount(o.attack, v_home, n)
    upper[0, d], upper[1, d] = -np.bincount(o.defence, v, n), -np.bincount(o.defence, v_home, n)
    upper[a, a], upper[d, d] = np.diag(upper[0, a]), np.diag(-upper[0, d])
    upper[a, d] = -np.bincount(o.attack * n + o.defence, v, n * n).reshape(n, n)
    hessian = upper + np.triu(upper, 1).T + np.diag(o.penalty)
    return gradient, hessian


def _gradient_scale(theta: np.ndarray, o: _Observations) -> np.ndarray:
    """1 + the sum of the absolute terms of each gradient component."""
    r = o.weights * (np.exp(_log_rates(theta, o)) + o.goals)
    return (
        1
        + np.concatenate(
            [
                [r.sum(), (r * o.is_home).sum()],
                np.bincount(o.attack, r, o.n),
                np.bincount(o.defence, r, o.n),
            ]
        )
        + o.penalty * np.abs(theta - o.centre)
    )


@dataclass(frozen=True)
class SolverDiagnostics:
    """How the accepted Newton fit ended. All values are for the final point."""

    iterations: int
    halvings: int
    last_step: float  # largest parameter change of the last, full step
    relative_gradient: float  # largest component relative to its scale
    half_squared_decrement: float
    objective: float


def _newton_step(
    value: float, gradient: np.ndarray, hessian: np.ndarray
) -> tuple[np.ndarray, float]:
    """The Newton step and the squared Newton decrement."""
    if not (math.isfinite(value) and _finite(gradient, hessian)):
        raise ConvergenceError("the objective or its derivatives are not finite")
    try:
        lower = np.linalg.cholesky(hessian)
    except np.linalg.LinAlgError:
        raise ConvergenceError("the Hessian is not positive definite") from None
    step = -np.linalg.solve(lower.T, np.linalg.solve(lower, gradient))
    return step, -float(gradient @ step)


def initial_parameters(data: MatchData) -> np.ndarray:
    """The fixed starting point: average rates, with every team equal."""
    home, away = float(data.weights @ data.home_goals), float(data.weights @ data.away_goals)
    if home <= 0 or away <= 0:
        raise GoalsInputError(
            "no finite solution: the history needs at least one home goal and one away goal"
        )
    theta = np.zeros(2 * data.n_teams + 2)
    theta[0] = math.log(away / float(data.weights.sum()))
    theta[1] = math.log(home / away)
    return theta


def fit_poisson(
    data: MatchData,
    kappa: float,
    prior_means: np.ndarray,
    start: np.ndarray | None = None,
) -> tuple[np.ndarray, SolverDiagnostics]:
    """Minimise F by damped Newton. Returns (b, h, attacks, defences) and diagnostics.

    The result is accepted only after a full step at whose end point all of these hold:

    - the step's largest component is at most `STEP_TOLERANCE`;
    - every gradient component is at most `GRADIENT_TOLERANCE` times its scale;
    - half the squared Newton decrement is at most `DECREMENT_TOLERANCE` (1 + |F|);
    - F, the gradient and the Hessian are finite and the Hessian is positive definite.

    Line search: the step is halved, at most `MAX_HALVINGS` times, until the trial point has a
    finite F(trial) <= F - `ARMIJO` t decrement^2 + `ROUNDING_ALLOWANCE` (1 + |F|). The last term
    is a rounding allowance: next to the minimum the expected decrease is smaller than the
    rounding error of F itself, so without it correct steps would be refused. It cannot make a
    fit acceptable, because acceptance uses only the four conditions above. Anything else raises.

    `start` is for tests of the solver only. Forecasts always use `initial_parameters`.
    """
    o = _observations(data, kappa, prior_means)
    theta = initial_parameters(data)  # also checks that a finite solution exists
    if start is not None:
        theta = np.array(start, dtype=np.float64)
        if theta.shape != (2 * data.n_teams + 2,):
            raise GoalsInputError("start has the wrong length")
    total_halvings = 0
    with np.errstate(over="ignore", invalid="ignore"):  # checked explicitly instead
        value = _value(theta, o)
        step, decrement = _newton_step(value, *_derivatives(theta, o))
        for iteration in range(1, MAX_ITERATIONS + 1):
            allowance = ROUNDING_ALLOWANCE * (1 + abs(value))
            t = 1.0
            for halvings in range(MAX_HALVINGS + 1):
                trial = _value(theta + t * step, o)
                if math.isfinite(trial) and trial <= value - ARMIJO * t * decrement + allowance:
                    break
                t /= 2
            else:
                raise ConvergenceError(f"the line search failed after {MAX_HALVINGS} halvings")
            total_halvings += halvings
            last_step = float(np.abs(step).max())
            theta, value = theta + t * step, trial
            gradient, hessian = _derivatives(theta, o)
            step, decrement = _newton_step(value, gradient, hessian)
            relative = float((np.abs(gradient) / _gradient_scale(theta, o)).max())
            if (
                t == 1.0
                and last_step <= STEP_TOLERANCE
                and relative <= GRADIENT_TOLERANCE
                and decrement / 2 <= DECREMENT_TOLERANCE * (1 + abs(value))
            ):
                return theta, SolverDiagnostics(
                    iteration, total_halvings, last_step, relative, decrement / 2, value
                )
    raise ConvergenceError(f"no convergence in {MAX_ITERATIONS} iterations")


def rate_tables(theta: np.ndarray, n_teams: int) -> tuple[np.ndarray, np.ndarray]:
    """(lambda, mu) for every ordered pair: row = home team, column = away team.

    History, targets and the rho interval all read their rates from these tables, so the same
    pair of teams has exactly the same rates everywhere. The diagonal has no meaning.
    """
    attack, defence = theta[2 : 2 + n_teams], theta[2 + n_teams :]
    with np.errstate(over="ignore"):
        home = np.exp(theta[0] + theta[1] + attack[:, None] - defence[None, :])
        away = np.exp(theta[0] + attack[None, :] - defence[:, None])
    return home, away


# --- Dixon-Coles correction ------------------------------------------------------------------


def _checked_rates(lam: object, mu: object) -> tuple[np.ndarray, np.ndarray]:
    lam, mu = np.asarray(lam, dtype=np.float64), np.asarray(mu, dtype=np.float64)
    if lam.shape != mu.shape or lam.size == 0:
        raise GoalsInputError("rates must be non-empty and of equal shape")
    if not _finite(lam, mu) or (lam <= 0).any() or (mu <= 0).any():
        raise GoalsInputError("rates must be finite and positive")
    return lam, mu


def low_score_factors(lam: object, mu: object, rho: float) -> np.ndarray:
    """tau at 0-0, 0-1, 1-0 and 1-1, on a new last axis. Values may be negative: callers check."""
    lam, mu = _checked_rates(lam, mu)
    if not math.isfinite(rho):
        raise GoalsInputError(f"rho must be finite, got {rho!r}")
    return np.stack(
        [1 - lam * mu * rho, 1 + lam * rho, 1 + mu * rho, np.full(lam.shape, 1.0 - rho)], axis=-1
    )


def rho_interval(lam: object, mu: object) -> tuple[float, float]:
    """Every rho for which all four factors are >= 0 at every given (lambda, mu).

    0 is always inside. In floating point the factors are never negative at either bound: a
    number times its rounded reciprocal never rounds above 1, and rounding keeps order.
    """
    lam, mu = _checked_rates(lam, mu)
    product = float((lam * mu).max())
    if not math.isfinite(product):
        raise GoalsInputError("the product of two rates is not finite")
    lower, upper = -1 / float(max(lam.max(), mu.max())), 1.0
    if product > 1:
        upper = 1 / product
    return lower, upper


def known_pair_rates(theta: np.ndarray, n_teams: int) -> tuple[np.ndarray, np.ndarray]:
    """Rates of every ordered pair of distinct teams."""
    if n_teams < 2:
        raise GoalsInputError("at least two teams are needed")
    different = ~np.eye(n_teams, dtype=bool)
    home, away = rate_tables(theta, n_teams)
    return home[different], away[different]


FLAT, INTERIOR, LOWER_BOUND, UPPER_BOUND = "flat", "interior", "lower bound", "upper bound"


@dataclass(frozen=True)
class RhoFit:
    """The estimated rho and how it was reached.

    `status` is `flat` (no low score with positive weight: rho = 0 by rule), `interior`, or
    `lower bound` / `upper bound` (a valid maximum on a bound, with finite likelihood). The two
    flags say whether the likelihood is zero at that bound because an observed, positively
    weighted score would have probability 0 there; such a bound is never returned.
    """

    rho: float
    status: str
    lower: float
    upper: float
    zero_likelihood_at_lower: bool
    zero_likelihood_at_upper: bool
    informative: int  # observations with positive weight at 0-0, 0-1, 1-0 or 1-1
    slope: float  # derivative of the log-likelihood at rho
    iterations: int


def fit_rho(
    home_goals: object,
    away_goals: object,
    lam: object,
    mu: object,
    weights: object,
    lower: float,
    upper: float,
) -> RhoFit:
    """Maximise l(rho) = sum w log(1 + s rho) over [lower, upper], with the rates held fixed.

    s = -lambda mu, lambda, mu, -1 for the scores 0-0, 0-1, 1-0, 1-1; no other score and no score
    of weight 0 enters. If none enters, l is flat and rho = 0. Otherwise l is strictly concave
    and the maximiser is unique. A bound is returned if l is finite there and still rising
    outwards; if l is minus infinity there, the maximiser is inside.

    Search: Newton steps on l', replaced by bisection whenever one would leave the current
    bracket, which always has l' > 0 at its lower end and l' < 0 at its upper end. It stops when

    1. l' is exactly 0; or
    2. l' >= 0 at rho - `RHO_TOLERANCE` and l' <= 0 at rho + `RHO_TOLERANCE` (both cut off at the
       bracket), which proves the maximiser is that close. A short Newton step alone is not
       enough: close to a zero-likelihood bound steps are short even far from the maximiser; or
    3. no floating-point number lies strictly inside the bracket. The end nearer the maximiser
       by |l'| is returned; l' is infinite where the likelihood is 0, so that is never chosen.
    """
    x, y, w = (np.asarray(v, dtype=np.float64) for v in (home_goals, away_goals, weights))
    lam, mu = _checked_rates(lam, mu)
    if not (x.shape == y.shape == w.shape == lam.shape and x.ndim == 1):
        raise GoalsInputError("the inputs must be one-dimensional and of equal lengths")
    if not _finite(w) or (w < 0).any():
        raise GoalsInputError("weights must be finite and not negative")
    if not _finite(x, y) or any((v < 0).any() or (v != np.floor(v)).any() for v in (x, y)):
        raise GoalsInputError("scores must be whole numbers >= 0")
    if not (math.isfinite(lower) and math.isfinite(upper) and lower < 0 < upper):
        raise GoalsInputError("the rho interval must be finite with 0 strictly inside")
    lower, upper = float(lower), float(upper)

    use = (w > 0) & (x <= 1) & (y <= 1)
    if not use.any():
        return RhoFit(0.0, FLAT, lower, upper, False, False, 0, 0.0, 0)
    x, y, lam, mu, w = x[use], y[use], lam[use], mu[use], w[use]
    s = np.select(
        [(x == 0) & (y == 0), (x == 0) & (y == 1), (x == 1) & (y == 0)], [-lam * mu, lam, mu], -1.0
    )
    if (1 + s * lower < 0).any() or (1 + s * upper < 0).any():
        raise GoalsInputError("the rho interval is not admissible for the observed matches")

    def slope(rho: float) -> float:
        factor = 1 + s * rho
        if (factor <= 0).any():  # only at, or within rounding of, a zero-likelihood bound
            return math.inf if rho < 0 else -math.inf
        return float(np.sum(w * (s / factor)))

    at_lower, at_upper = slope(lower), slope(upper)
    zero = at_lower == math.inf, at_upper == -math.inf

    def result(rho: float, status: str, iterations: int) -> RhoFit:
        final = slope(rho)
        if not (math.isfinite(final) and lower <= rho <= upper):
            raise ConvergenceError("rho: no representable value with a finite likelihood")
        return RhoFit(rho, status, lower, upper, *zero, len(w), final, iterations)

    if at_lower <= 0:
        return result(lower, LOWER_BOUND, 0)
    if at_upper >= 0:
        return result(upper, UPPER_BOUND, 0)

    a, b, rho = lower, upper, 0.0
    for iteration in range(1, MAX_RHO_ITERATIONS + 1):
        g = slope(rho)
        if g == 0:
            return result(rho, INTERIOR, iteration)
        a, b = (rho, b) if g > 0 else (a, rho)
        if np.nextafter(a, b) >= b:
            return result(min((a, b), key=lambda r: abs(slope(r))), INTERIOR, iteration)
        step = g / float(np.sum(w * (s / (1 + s * rho)) ** 2)) if math.isfinite(g) else math.nan
        candidate = rho + step
        if not a < candidate < b:  # also when the step is not a number
            candidate = a + (b - a) / 2
        elif abs(step) <= RHO_TOLERANCE:
            below, above = max(candidate - RHO_TOLERANCE, a), min(candidate + RHO_TOLERANCE, b)
            if slope(below) >= 0 >= slope(above) and math.isfinite(slope(candidate)):
                return result(candidate, INTERIOR, iteration)
            candidate = a + (b - a) / 2
        rho = candidate
    raise ConvergenceError(f"rho: no convergence in {MAX_RHO_ITERATIONS} iterations")


# --- Probabilities ---------------------------------------------------------------------------


def _check_supported(lam: object, mu: object) -> tuple[float, float]:
    low, high = RATE_RANGE
    rates = float(lam), float(mu)
    if not all(low <= r <= high for r in rates):  # false for a value that is not a number
        raise GoalsInputError(f"unsupported goal rates {rates}: they must be in [{low}, {high}]")
    return rates


def tail_bound(rate: float, n: int) -> float:
    """An upper bound on P(X > n) for X ~ Poisson(rate) and n + 2 > rate.

    After n + 1 each term is at most rate / (n + 2) times the one before, so the tail is at most
    the geometric series P(X = n + 1) / (1 - rate / (n + 2)).
    """
    k = n + 1
    if k + 1 <= rate:
        return 1.0
    return math.exp(k * math.log(rate) - rate - math.lgamma(k + 1)) / (1 - rate / (k + 1))


def goal_cutoff(rate: float) -> int:
    """The smallest n, from max(1, floor(rate)), whose tail bound is <= `MARGINAL_OMITTED`."""
    n = max(1, int(rate))
    while tail_bound(rate, n) > MARGINAL_OMITTED:
        n += 1
    return n


def _poisson_terms(rate: float, n: int) -> np.ndarray:
    log_rate = math.log(rate)
    return np.array([math.exp(k * log_rate - rate - math.lgamma(k + 1)) for k in range(n + 1)])


def _direct_outcomes(lam: float, mu: float, rho: float) -> tuple[float, float, float]:
    """The three outcomes as sums of products: intermediate values, before any validation.

    A sum of up to about 117 rounded terms carries a relative error of around 1e-14, so a win that
    is almost certain can come out slightly above 1.
    """
    n = max(goal_cutoff(lam), goal_cutoff(mu))
    p, q = _poisson_terms(lam, n), _poisson_terms(mu, n)
    c = rho * lam * mu * math.exp(-lam - mu)
    return (
        float(p[1:] @ np.cumsum(q)[:-1]) + c,
        float(p @ q) - 2 * c,
        float(q[1:] @ np.cumsum(p)[:-1]) + c,
    )


def _complement_dominant(values: tuple[float, ...]) -> tuple[float, ...]:
    """The largest value as 1 minus the others, if the others total less than `COMPLEMENT_BELOW`.

    The others are returned unchanged. They are small, so their rounding errors are too, and the
    complement is more accurate than the direct sum. The constant only has to be far above the
    rounding error of a direct sum (about 1e-14) and far below ordinary probabilities; at the
    switch the result moves by no more than that rounding error. It was not tuned on any data.

    The caller must validate the direct values first: a complement always sums to 1, so it would
    hide a wrong total.
    """
    top = max(range(len(values)), key=values.__getitem__)
    rest = math.fsum(v for k, v in enumerate(values) if k != top)
    if rest >= COMPLEMENT_BELOW:
        return values
    return tuple(1 - rest if k == top else v for k, v in enumerate(values))


def outcome_probabilities(lam: float, mu: float, rho: float = 0.0) -> tuple[float, float, float]:
    """P(home win), P(draw), P(away win) for goal rates lambda and mu.

    rho adds c = rho lambda mu exp(-lambda - mu) to each win and takes 2c from the draw; with
    rho = 0 the result is exactly that of independent Poisson goals.

    Steps: calculate all three directly; check that they are finite, positive and sum to 1 within
    `SUM_TOLERANCE`; replace an almost certain one by its complement; check the final values,
    which must also be at most 1. A value may be exactly 1 if the others are still positive.
    """
    lam, mu = _check_supported(lam, mu)
    rho = float(rho)
    if (low_score_factors(lam, mu, rho) < 0).any():
        raise GoalsInputError(f"rho {rho!r} is not admissible for the rates {lam!r}, {mu!r}")
    direct = _direct_outcomes(lam, mu, rho)
    _check_total(direct)
    return _check_probabilities(_complement_dominant(direct))


def under_over_25(lam: float, mu: float) -> tuple[float, float]:
    """P(total goals <= 2) and P(total goals >= 3). Use both: neither replaces the other.

    With s = lambda + mu, P(under) = exp(-s)(1 + s + s^2 / 2). The Dixon-Coles correction does
    not change it at fixed rates, so rho is not an argument. For s < 1 P(over) is calculated from
    its own series and P(under) is its complement: subtracting P(under) from 1 would lose the
    digits of a small P(over). For s >= 1 it is the other way round. P(under) is exactly 1 for s
    below about 1e-5, while P(over) stays positive.
    """
    lam, mu = _check_supported(lam, mu)
    s = lam + mu
    if s < 1:
        term = total = s**3 / 6
        k = 3
        while term > total * 1e-17:
            k += 1
            term *= s / k
            total += term
        over = math.exp(-s) * total
        under = 1 - over
    else:
        under = math.exp(-s) * (1 + s + s * s / 2)
        over = 1 - under
    return _check_probabilities((under, over))


def _check_total(values: tuple[float, ...]) -> tuple[float, ...]:
    """Finite, positive and summing to 1: required of intermediate and final values."""
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ProbabilityError(f"probabilities must be finite and positive: {values!r}")
    if abs(math.fsum(values) - 1) > SUM_TOLERANCE:
        raise ProbabilityError(f"probabilities do not sum to 1: {values!r}")
    return values


def _check_probabilities(values: tuple[float, ...]) -> tuple[float, ...]:
    """The rules for every probability that is returned: also at most 1, with no tolerance."""
    _check_total(values)
    if any(v > 1 for v in values):
        raise ProbabilityError(f"probabilities must be at most 1: {values!r}")
    return values
