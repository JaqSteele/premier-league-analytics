"""Generates the reference values for the goals-model tests. Invented data only.

    uv run --no-project --python 3.11 --with numpy==2.4.6 --with scipy==1.17.1 \
        --with mpmath==1.4.1 python scripts/goals_references.py tests/references/goals_references.json

With `extreme` before the path it writes tests/references/goals_extreme_references.json instead:
probabilities for lopsided and very small rates, where one outcome is almost certain (D-055).

SciPy and mpmath are not project dependencies (D-054): only this script needs them, and only its
committed output is used by the tests. It imports nothing from `pla` and repeats every rule in a
different way (a dense design matrix, a general-purpose optimiser, 50-digit arithmetic), so
agreement with the project's code is a check and not a repetition.
"""

from __future__ import annotations

import json
import math
import platform
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np

SEED = 20261227
TEAMS, POOL, SEASONS = 20, 27, 4
RHO = -0.08


# --- Invented league -------------------------------------------------------------------------


def factors(lam, mu, rho):
    """The four Dixon-Coles factors, one row per match."""
    return np.stack(
        [1 - lam * mu * rho, 1 + lam * rho, 1 + mu * rho, np.full(len(lam), 1 - rho)], 1
    )


def sample_scores(rng, lam, mu, rho):
    """Exact Dixon-Coles scores, by rejection. Refuses any input for which no such law exists."""
    lam, mu = np.asarray(lam, dtype=float), np.asarray(mu, dtype=float)
    if not math.isfinite(rho):
        raise ValueError(f"rho must be finite, got {rho!r}")
    if not (
        np.isfinite(lam).all() and np.isfinite(mu).all() and (lam > 0).all() and (mu > 0).all()
    ):
        raise ValueError("rates must be finite and positive")
    table = factors(lam, mu, rho)
    if (table < 0).any():
        raise ValueError(f"rho {rho} is not admissible for every match")
    top = np.maximum(table.max(1), 1.0)
    x, y = np.zeros(len(lam), dtype=int), np.zeros(len(lam), dtype=int)
    todo = np.arange(len(lam))
    while len(todo):
        a, b = rng.poisson(lam[todo]), rng.poisson(mu[todo])
        low = (a <= 1) & (b <= 1)
        tau = np.where(low, table[todo, 2 * np.minimum(a, 1) + np.minimum(b, 1)], 1.0)
        keep = rng.random(len(todo)) * top[todo] < tau
        x[todo[keep]], y[todo[keep]] = a[keep], b[keep]
        todo = todo[~keep]
    return x, y


def round_robin(teams):
    t, first = list(teams), []
    for _ in range(len(t) - 1):
        first.append([(t[i], t[-1 - i]) for i in range(len(t) // 2)])
        t = [t[0], t[-1], *t[1:-1]]
    return first + [[(a, h) for h, a in pairs] for pairs in first]


def invented_league():
    """Rows: season index, days since 1 August 2010, home, away, home goals, away goals."""
    rng = np.random.default_rng(SEED)
    attack, defence = rng.normal(0, 0.22, POOL), rng.normal(0, 0.22, POOL)
    current = list(range(TEAMS))
    outside = list(range(TEAMS, POOL))
    rows = []
    for season in range(SEASONS):
        start = (date(2010 + season, 8, 14) - date(2010, 8, 1)).days
        for r, pairs in enumerate(round_robin(current)):
            rows += [(season, start + 7 * r + i % 3, h, a) for i, (h, a) in enumerate(pairs)]
        down = current[season : season + 3]
        up = outside[:3]  # the queue brings relegated teams back after two seasons away
        current = [t for t in current if t not in down] + up
        outside = outside[3:] + down
    table = np.array(rows)
    home, away = table[:, 2], table[:, 3]
    lam = np.exp(0.14 + 0.27 + attack[home] - defence[away])
    mu = np.exp(0.14 + attack[away] - defence[home])
    x, y = sample_scores(rng, lam, mu, RHO)
    return np.column_stack([table, x, y])


# --- Reference fits --------------------------------------------------------------------------


def reference_fit(rows, day, half_life, sigma, delta):
    from scipy import optimize

    past, now = rows[rows[:, 1] < day], rows[rows[:, 1] == day]
    season = now[0, 0]
    known = sorted({int(t) for t in np.r_[past[:, 2:4].ravel(), now[:, 2:4].ravel()]})
    at = {t: i for i, t in enumerate(known)}
    seen = np.vstack([past, now])

    def played(team, s):
        return bool(((seen[:, 0] == s) & ((seen[:, 2] == team) | (seen[:, 3] == team))).any())

    new = [t for t in known if season > 0 and played(t, season) and not played(t, season - 1)]
    n, k = len(known), len(past)
    design = np.zeros((2 * k, 2 * n + 2))
    for m, (h, a) in enumerate(past[:, 2:4]):
        design[m, [0, 1, 2 + at[h]]] = 1
        design[m, 2 + n + at[a]] = -1
        design[k + m, [0, 2 + at[a]]] = 1
        design[k + m, 2 + n + at[h]] = -1
    goals = np.r_[past[:, 4], past[:, 5]].astype(float)
    w = np.tile(2.0 ** (-(day - past[:, 1]) / half_life), 2)
    kappa = np.r_[0, 0, np.full(2 * n, 1 / sigma**2)]
    mean = np.r_[0, 0, np.tile([-delta if t in new else 0.0 for t in known], 2)]

    def value(v):
        eta = design @ v
        return w @ (np.exp(eta) - goals * eta) + kappa @ (v - mean) ** 2 / 2

    def gradient(v):
        return design.T @ (w * (np.exp(design @ v) - goals)) + kappa * (v - mean)

    def hessian(v):
        return (design.T * (w * np.exp(design @ v))) @ design + np.diag(kappa)

    rough = optimize.minimize(
        value,
        np.zeros(2 * n + 2),
        jac=gradient,
        method="BFGS",
        options={"gtol": 1e-7, "maxiter": 9999},
    )
    v = optimize.root(gradient, rough.x, jac=hessian, method="hybr", options={"xtol": 1e-14}).x

    att, dfn = v[2 : 2 + n], v[2 + n :]
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    all_lam = [math.exp(v[0] + v[1] + att[i] - dfn[j]) for i, j in pairs]
    all_mu = [math.exp(v[0] + att[j] - dfn[i]) for i, j in pairs]
    lower = max(-1 / max(all_lam), -1 / max(all_mu))
    upper = min(1.0, 1 / max(p * q for p, q in zip(all_lam, all_mu, strict=True)))
    eta = design @ v
    status, rho = reference_rho(
        past[:, 4], past[:, 5], np.exp(eta[:k]), np.exp(eta[k:]), w[:k], lower, upper
    )

    targets = []
    for h, a in now[:, 2:4]:
        i, j = at[h], at[a]
        lam, mu = math.exp(v[0] + v[1] + att[i] - dfn[j]), math.exp(v[0] + att[j] - dfn[i])
        targets.append(
            {
                "home": int(h),
                "away": int(a),
                "lam": lam,
                "mu": mu,
                "poisson": exact_outcomes(lam, mu, 0.0),
                "two_stage": exact_outcomes(lam, mu, rho),
            }
        )
    return {
        "day": int(day),
        "half_life_days": half_life,
        "sigma": sigma,
        "delta": delta,
        "teams": known,
        "new_teams": new,
        "intercept": v[0],
        "home_advantage": v[1],
        "attack": att.tolist(),
        "defence": dfn.tolist(),
        "largest_gradient": float(np.abs(gradient(v)).max()),
        "rho_status": status,
        "rho": rho,
        "rho_lower": lower,
        "rho_upper": upper,
        "targets": targets,
    }


def reference_rho(x, y, lam, mu, w, lower, upper):
    """(status, rho) by 50-digit bisection on the derivative of the log-likelihood."""
    from mpmath import mp, mpf

    mp.dps = 50
    terms = []
    for a, b, p, q, v in zip(x, y, lam, mu, w, strict=True):
        s = {(0, 0): -mpf(float(p)) * mpf(float(q)), (0, 1): mpf(float(p)), (1, 0): mpf(float(q))}
        s[(1, 1)] = mpf(-1)
        if v > 0 and (int(a), int(b)) in s:
            terms.append((mpf(float(v)), s[(int(a), int(b))]))
    if not terms:
        return "flat", 0.0

    def slope(r):
        total = mpf(0)
        for v, s in terms:
            f = 1 + s * r
            if f <= mpf(10) ** -17:  # the bounds are floats, so an exact 0 shows up as rounding
                return mpf("inf") if s > 0 else mpf("-inf")
            total += v * s / f
        return total

    lo, hi = mpf(float(lower)), mpf(float(upper))
    if slope(lo) <= 0:
        return "lower bound", float(lo)
    if slope(hi) >= 0:
        return "upper bound", float(hi)
    for _ in range(90):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if slope(mid) > 0 else (lo, mid)
    return "interior", float(lo)


# --- 50-digit probabilities ------------------------------------------------------------------


def exact_outcomes(lam, mu, rho):
    from mpmath import mp, mpf

    mp.dps = 50
    lam, mu, rho = mpf(lam), mpf(mu), mpf(rho)
    top = max(lam, mu)
    n = int(top + 14 * mp.sqrt(top + 1) + 60)
    p = [mp.exp(-lam) * lam**k / mp.factorial(k) for k in range(n)]
    q = [mp.exp(-mu) * mu**k / mp.factorial(k) for k in range(n)]
    c = rho * lam * mu * mp.exp(-lam - mu)
    home = draw = away = below_p = below_q = mpf(0)
    for a, b in zip(p, q, strict=True):
        home, draw, away = home + a * below_q, draw + a * b, away + b * below_p
        below_p, below_q = below_p + a, below_q + b
    return [float(home + c), float(draw - 2 * c), float(away + c)]


def exact_under_over(lam, mu):
    from mpmath import mp, mpf

    mp.dps = 80
    s = mpf(lam) + mpf(mu)
    under = mp.exp(-s) * (1 + s + s**2 / 2)
    return [float(under), float(1 - under)]


def probability_cases():
    rng = np.random.default_rng(SEED + 1)
    rates = [(1e-6, 1e-6), (1e-6, 50.0), (50.0, 1e-6), (50.0, 50.0), (1.5, 1.1), (0.3, 0.3)]
    rates += [
        (float(a), float(b)) for a, b in np.exp(rng.uniform(math.log(1e-6), math.log(50), (30, 2)))
    ]
    rates += [
        (float(a), float(b)) for a, b in np.exp(rng.uniform(math.log(0.1), math.log(6), (24, 2)))
    ]
    cases = []
    for k, (lam, mu) in enumerate(rates):
        lower, upper = max(-1 / lam, -1 / mu), min(1.0, 1 / (lam * mu))
        for rho in (0.0, (lower, upper, lower / 2, upper / 2)[k % 4]):
            cases.append(
                {"lam": lam, "mu": mu, "rho": rho, "outcomes": exact_outcomes(lam, mu, rho)}
            )
        cases[-1]["under_over"] = exact_under_over(lam, mu)
    return cases


def rho_cases():
    """Stand-alone rho problems: random ones, and maximisers next to a zero-likelihood bound."""
    rng = np.random.default_rng(SEED + 2)
    problems = []
    for _ in range(30):
        n = int(rng.integers(1, 40))
        lam, mu = np.exp(rng.normal(0.2, 0.4, (2, n)))
        x, y = rng.integers(0, 3, (2, n))
        lower = -1 / max(lam.max(), mu.max(), 1.5)
        upper = min(1.0, 1 / max((lam * mu).max(), 1.8))
        problems.append((x, y, lam, mu, rng.random(n), lower, upper))
    for weight in (1.0, 1e-3, 1e-6, 1e-9, 1e-12):
        # Many 1-1 draws pull rho down to the bound at which the single 0-1 is impossible.
        many = np.ones(30, dtype=int)
        problems.append(
            (
                np.r_[many, 0], np.r_[many, 1], np.r_[many * 1.2, 2.5], np.r_[many * 1.1, 0.4],
                np.r_[many * 1.0, weight], -1 / 2.5, 1 / (1.2 * 1.1),
            )
        )  # fmt: skip
        # Many 0-1 results pull rho up to the bound at which the single 0-0 is impossible.
        problems.append(
            (
                np.zeros(31, dtype=int), np.r_[many, 0], np.r_[many * 1.2, 1.6], np.r_[many * 0.9, 1.25],
                np.r_[many * 1.0, weight], -1 / 1.6, 1 / (1.6 * 1.25),
            )
        )  # fmt: skip
    cases = []
    for x, y, lam, mu, w, lower, upper in problems:
        status, rho = reference_rho(x, y, lam, mu, w, lower, upper)
        columns = {"home_goals": x, "away_goals": y, "lam": lam, "mu": mu, "weights": w}
        cases.append(
            {name: np.asarray(v).tolist() for name, v in columns.items()}
            | {"lower": float(lower), "upper": float(upper), "status": status, "rho": rho}
        )
    return cases


def extreme_cases():
    """Outcomes when one team is almost certain to win or a draw is almost certain, and binary
    probabilities for very small and large totals and around a total of 1."""
    pairs = [(0.12319740618451323, 45.28194235865019), (0.00040141035142137973, 43.296564887003726)]
    pairs += [
        (small, large)
        for small in (1e-6, 1e-3, 0.1, 1.0)
        for large in (12.0, 20.0, 33.25, 41.7, 50.0)
    ]
    pairs += [(1e-6, 1e-6), (1e-6, 5e-7 + 1e-6), (3e-6, 4e-4), (0.004, 0.001), (5e-7 + 1e-6, 1e-4)]
    outcomes = []
    for a, b in pairs:
        for lam, mu in ((a, b), (b, a)) if a != b else ((a, b),):
            lower, upper = max(-1 / lam, -1 / mu), min(1.0, 1 / (lam * mu))
            for rho in (0.0, lower, upper, lower / 3, upper / 3):
                outcomes.append(
                    {"lam": lam, "mu": mu, "rho": rho, "outcomes": exact_outcomes(lam, mu, rho)}
                )
    binary = [
        (1.000691083300461e-6, 1.000691083300461e-6),
        (1e-6, 1e-6),
        (1e-6, 1e-3),
        (2e-3, 1e-5),
    ]
    binary += [
        (0.5, 0.5),
        (0.5, 0.5 - 2**-53),
        (0.5, 0.5 + 2**-53),
        (1e-6, 0.999),
        (0.9, 0.0999),
        (0.9, 0.1001),
    ]
    binary += [(50.0, 50.0), (1e-6, 50.0), (30.0, 12.5), (3.0, 1.0)]
    return {
        "about": "Generated by scripts/goals_references.py extreme. Do not edit.",
        "methods": "50-digit sums (80 digits for over 2.5)",
        "outcomes": outcomes,
        "under_over": [
            {"lam": a, "mu": b, "under_over": exact_under_over(a, b)} for a, b in binary
        ],
    }


def main() -> None:
    import mpmath
    import scipy

    if sys.argv[1] == "extreme":
        output = extreme_cases() | {"mpmath": mpmath.__version__}
        text = json.dumps(output, separators=(",", ":")).replace("},{", "},\n{")
        Path(sys.argv[2]).write_text(text + "\n", encoding="utf-8", newline="\n")
        print(len(output["outcomes"]), "outcome and", len(output["under_over"]), "binary cases")
        return

    rows = invented_league()
    first_days = [int(rows[rows[:, 0] == s, 1].min()) for s in range(SEASONS)]
    grid = [
        (h, s, d) for h in (180, 365, 730, 1460) for s in (0.10, 0.15, 0.22) for d in (0.0, 0.10)
    ]
    # Every configuration in the fourth season; then the default when little is known: the second
    # week of the history, the first day of season 2, and the first day of season 4.
    problems = [(first_days[3] + 7 * (1 + i % 20) + i % 3, *p) for i, p in enumerate(grid)]
    problems += [
        (day, 365, 0.15, 0.10) for day in (first_days[0] + 7, first_days[1], first_days[3])
    ]
    output = {
        "about": "Generated by scripts/goals_references.py from invented data. Do not edit.",
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "mpmath": mpmath.__version__,
        },
        "seed": SEED,
        "methods": {
            "fits": "scipy BFGS (gtol 1e-7), then MINPACK hybr (xtol 1e-14) on the gradient",
            "rho": "50-digit bisection on the derivative",
            "probabilities": "50-digit sums (80 digits for over 2.5)",
        },
        "matches": {
            "columns": ["season", "day", "home", "away", "home_goals", "away_goals"],
            "day_zero": "2010-08-01",
            "rows": rows.tolist(),
        },
        "fits": [reference_fit(rows, *p) for p in problems],
        "rho": rho_cases(),
        "probabilities": probability_cases(),
    }
    path = Path(sys.argv[1])
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = json.dumps(output, separators=(",", ":"))
    path.write_text(lines.replace("},{", "},\n{") + "\n", encoding="utf-8", newline="\n")
    gradients = [f["largest_gradient"] for f in output["fits"]]
    print(f"{len(output['fits'])} fits, largest reference gradient {max(gradients):.1e}")
    print("last date:", date(2010, 8, 1) + timedelta(days=int(rows[-1, 1])))
    for name in ("rho", "probabilities"):
        print(f"{len(output[name])} {name} cases")


if __name__ == "__main__":
    main()
