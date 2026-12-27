"""Simulated coverage of the M2.4 intervals (decision D-046). Invented data only.

    uv run python scripts/interval_simulations.py exploratory
    uv run python scripts/interval_simulations.py acceptance

`exploratory` repeats the three studies recorded in D-046 with their original seeds and order of
random draws, and requires the recorded figures exactly (to three decimals). `acceptance` runs
D-046's criteria (a), (b) and (c) with separate seeds, using the project's own interval code.
Both print Markdown and exit with 1 if a requirement is not met.

The acceptance ranges were informed by the exploratory results. They are engineering
verification and regression criteria, not independently pre-registered evidence of statistical
validity. They must not be changed to obtain a pass: if (a) or (b) fails and no coding error is
found, work stops for the owner's decision.
"""

from __future__ import annotations

import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from pla.evaluation.periods import VALIDATION_SEASONS
from pla.evaluation.uncertainty import (
    T_CRITICAL,
    percentile_limits,
    resampled_means,
    season_t_interval,
)

SEASONS = len(VALIDATION_SEASONS)
WEEKS = 36
MATCHES = 380
MATCH_SD = 0.25

# (rho, sd of the weekly process, sd of the season effect), in D-046's order.
SCENARIOS: dict[str, tuple[float, float, float]] = {
    "independent": (0.0, 0.0, 0.0),
    "weekly shocks": (0.5, 0.05, 0.0),
    "slow drift": (0.9, 0.05, 0.0),
    "drift and season effect": (0.9, 0.05, 0.02),
}

STUDY_1 = {
    "independent": (0.950, 0.947, 0.940, 0.923, 0.958),
    "weekly shocks": (0.833, 0.880, 0.912, 0.907, 0.955),
    "slow drift": (0.538, 0.558, 0.620, 0.660, 0.957),
    "drift and season effect": (0.473, 0.500, 0.560, 0.587, 0.940),
}
STUDY_2 = {"independent": 0.931, "weekly shocks": 0.892, "slow drift": 0.688}
STUDY_3 = {
    "independent normal": 0.950,
    "dependence 0.1": 0.929,
    "dependence 0.2": 0.900,
    "dependence 0.3": 0.863,
    "dependence 0.5": 0.755,
    "skewed": 0.900,
    "heavy-tailed": 0.957,
    "changing variance": 0.952,
    "trending": 0.978,
}

ACCEPTANCE_SEED = 2404
T_REPETITIONS, T_RANGE = 10_000, (0.94, 0.96)
BOOTSTRAP_REPETITIONS, BOOTSTRAP_RESAMPLES, BOOTSTRAP_RANGE = 2_000, 1_000, (0.91, 0.96)
STRESS_REPETITIONS, STRESS_TOLERANCE = 50_000, 0.01


def weekly_process(noise: np.ndarray, rho: float) -> np.ndarray:
    """x(w) = rho x(w-1) + sqrt(1 - rho^2) noise(w) on the last axis, started from noise(0)."""
    x = noise.copy()
    for w in range(1, noise.shape[-1]):
        x[..., w] = rho * x[..., w - 1] + np.sqrt(1 - rho**2) * noise[..., w]
    return x


# --- Exploratory studies: the order of random draws must not change ---------------------------


def study_1() -> dict[str, tuple[float, ...]]:
    """Five intervals; block resamples pooled over all matches (not D-046's aggregation)."""
    rng = np.random.default_rng(7)
    repetitions, resamples = 600, 500

    def block(sums: np.ndarray, counts: np.ndarray, length: int) -> np.ndarray:
        starts = rng.integers(0, WEEKS, (resamples, SEASONS, math.ceil(WEEKS / length)))
        drawn = ((starts[..., None] + np.arange(length)) % WEEKS).reshape(resamples, SEASONS, -1)
        drawn, season = drawn[..., :WEEKS], np.arange(SEASONS)[None, :, None]
        means = sums[season, drawn].sum((1, 2)) / counts[season, drawn].sum((1, 2))
        return np.percentile(means, [2.5, 97.5])

    coverage = {}
    for name, (rho, sd_week, sd_season) in SCENARIOS.items():
        hits = np.zeros(5)
        for _ in range(repetitions):
            week = np.sort(rng.integers(0, WEEKS, (SEASONS, MATCHES)), axis=1)
            x = weekly_process(rng.normal(size=(SEASONS, WEEKS)), rho)
            d = rng.normal(0, MATCH_SD, (SEASONS, MATCHES))
            d = d + sd_week * np.take_along_axis(x, week, 1)
            d = d + sd_season * rng.normal(size=(SEASONS, 1))
            sums = np.stack([np.bincount(w, v, WEEKS) for w, v in zip(week, d, strict=True)])
            counts = np.stack([np.bincount(w, minlength=WEEKS) for w in week])
            mean, error = d.mean(), d.std(ddof=1) / np.sqrt(d.size)
            limits = [(mean - 1.96 * error, mean + 1.96 * error)]
            limits += [block(sums, counts, length) for length in (1, 4, 8)]
            by_season = d.mean(1)
            half = T_CRITICAL * by_season.std(ddof=1) / np.sqrt(SEASONS)
            limits.append((by_season.mean() - half, by_season.mean() + half))
            hits += [lower <= 0 <= upper for lower, upper in limits]
        coverage[name] = tuple(float(v) for v in hits / repetitions)
    return coverage


def week_totals(week: np.ndarray, d: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Weekly sums and counts per season, without empty weeks, for the project's bootstrap."""
    totals = {}
    for season, w, v in zip(VALIDATION_SEASONS, week, d, strict=True):
        counts, sums = np.bincount(w, minlength=WEEKS), np.bincount(w, v, WEEKS)
        totals[season] = (sums[counts > 0], counts[counts > 0])
    return totals


def bootstrap_coverage(
    rng: np.random.Generator, scenario: tuple[float, float, float], repetitions: int, resamples: int
) -> float:
    """Coverage of the D-046 bootstrap. The season effect is not used: it is fixed there."""
    rho, sd_week, _ = scenario
    hits = 0
    for _ in range(repetitions):
        week = np.sort(rng.integers(0, WEEKS, (SEASONS, MATCHES)), axis=1)
        x = weekly_process(rng.normal(size=(SEASONS, WEEKS)), rho)
        d = rng.normal(0, MATCH_SD, (SEASONS, MATCHES)) + sd_week * np.take_along_axis(x, week, 1)
        lower, upper = percentile_limits(resampled_means(week_totals(week, d), resamples, rng))
        hits += lower <= 0 <= upper
    return hits / repetitions


def study_2() -> dict[str, float]:
    rng = np.random.default_rng(23)
    return {name: bootstrap_coverage(rng, SCENARIOS[name], 1_000, 1_000) for name in STUDY_2}


def season_level_samples(rng: np.random.Generator, repetitions: int):
    """(name, simulated season means) for study 3 and criterion (c), in a fixed order."""
    shape = (repetitions, SEASONS)
    z = rng.normal(size=shape)
    yield "independent normal", z
    for phi in (0.1, 0.2, 0.3, 0.5):
        yield f"dependence {phi}", weekly_process(z, phi)
    yield "skewed", rng.exponential(size=shape) - 1
    yield "heavy-tailed", rng.standard_t(4, size=shape)
    yield "changing variance", z * np.sqrt(np.linspace(4, 1, SEASONS))
    yield "trending", z + np.linspace(-1, 1, SEASONS)


def season_t_coverage(means: np.ndarray, check: int = 200) -> dict[str, float]:
    """Vectorised coverage of a true mean of 0; the first rows are checked against the package."""
    centre = means.mean(1)
    half = T_CRITICAL * means.std(1, ddof=1) / np.sqrt(SEASONS)
    for row, m, h in zip(means[:check], centre, half, strict=False):
        t = season_t_interval(dict(zip(VALIDATION_SEASONS, row.tolist(), strict=True)))
        if not (math.isclose(t.lower, m - h, abs_tol=1e-12) and abs(t.upper - m - h) < 1e-12):
            raise AssertionError("the vectorised interval differs from the package's")
    return {
        "coverage": float(np.mean(np.abs(centre) <= half)),
        "below": float(np.mean(centre + half < 0)),
        "above": float(np.mean(centre - half > 0)),
    }


def study_3() -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(11)
    return {name: season_t_coverage(m) for name, m in season_level_samples(rng, 200_000)}


# --- Acceptance criteria -----------------------------------------------------------------------


def criterion_a(name: str) -> dict[str, float]:
    """Season t interval; independent seasons, normal errors, any dependence within seasons."""
    rho, sd_week, sd_season = SCENARIOS[name]
    rng = np.random.default_rng([ACCEPTANCE_SEED, 1, list(SCENARIOS).index(name)])
    chunk, parts = 250, []
    for _ in range(T_REPETITIONS // chunk):
        week = rng.integers(0, WEEKS, (chunk, SEASONS, MATCHES))
        x = weekly_process(rng.normal(size=(chunk, SEASONS, WEEKS)), rho)
        d = rng.normal(0, MATCH_SD, week.shape) + sd_week * np.take_along_axis(x, week, 2)
        parts.append(d.mean(2) + sd_season * rng.normal(size=(chunk, SEASONS)))
    return season_t_coverage(np.concatenate(parts), check=T_REPETITIONS)


def criterion_b(name: str) -> float:
    """Block bootstrap. Only `independent` has a pass mark; the others are reported."""
    rng = np.random.default_rng([ACCEPTANCE_SEED, 2, list(SCENARIOS).index(name)])
    return bootstrap_coverage(rng, SCENARIOS[name], BOOTSTRAP_REPETITIONS, BOOTSTRAP_RESAMPLES)


def criterion_c() -> dict[str, dict[str, float]]:
    """Season-level stress scenarios, compared with study 3."""
    rng = np.random.default_rng([ACCEPTANCE_SEED, 3])
    return {n: season_t_coverage(m) for n, m in season_level_samples(rng, STRESS_REPETITIONS)}


# --- Commands ----------------------------------------------------------------------------------


def _verdict(ok: bool) -> str:
    return "pass" if ok else "**FAIL**"


def exploratory() -> bool:
    with ProcessPoolExecutor(max_workers=3) as pool:
        one, two, three = (pool.submit(f) for f in (study_1, study_2, study_3))
        one, two, three = one.result(), two.result(), three.result()
    ok = True
    print("| Study | Scenario | Coverage | Recorded in D-046 | Check |\n|---|---|---|---|---|")
    rows = [(1, n, one[n], STUDY_1[n]) for n in STUDY_1]
    rows += [(2, n, (two[n],), (STUDY_2[n],)) for n in STUDY_2]
    rows += [(3, n, (three[n]["coverage"],), (STUDY_3[n],)) for n in STUDY_3]
    for study, name, found, recorded in rows:
        found_text, recorded_text = (", ".join(f"{v:.3f}" for v in x) for x in (found, recorded))
        ok &= found_text == recorded_text
        verdict = _verdict(found_text == recorded_text)
        print(f"| {study} | {name} | {found_text} | {recorded_text} | {verdict} |")
    return ok


def acceptance() -> bool:
    with ProcessPoolExecutor(max_workers=4) as pool:
        b = {n: pool.submit(criterion_b, n) for n in STUDY_2}
        a = {n: pool.submit(criterion_a, n) for n in SCENARIOS}
        c = pool.submit(criterion_c)
        a, b = {n: f.result() for n, f in a.items()}, {n: f.result() for n, f in b.items()}
        c = c.result()
    ok = True
    print("| Criterion | Scenario | Coverage | Requirement | Check |\n|---|---|---|---|---|")
    low, high = T_RANGE
    for name, r in a.items():
        passed = low <= r["coverage"] <= high
        ok &= passed
        print(f"| a | {name} | {r['coverage']:.4f} | {low} to {high} | {_verdict(passed)} |")
    low, high = BOOTSTRAP_RANGE
    for name, coverage in b.items():
        required = name == "independent"
        passed = low <= coverage <= high
        ok &= passed or not required
        text = f"{low} to {high} | {_verdict(passed)}" if required else "none | reported only"
        print(f"| b | {name} | {coverage:.4f} | {text} |")
    for name, r in c.items():
        passed = abs(r["coverage"] - STUDY_3[name]) <= STRESS_TOLERANCE
        ok &= passed
        tails = f"interval wholly below 0: {r['below']:.3f}, above: {r['above']:.3f}"
        requirement = f"{STUDY_3[name]:.3f} +/- {STRESS_TOLERANCE}; {tails}"
        print(f"| c | {name} | {r['coverage']:.4f} | {requirement} | {_verdict(passed)} |")
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("exploratory", "acceptance"))
    ok = {"exploratory": exploratory, "acceptance": acceptance}[parser.parse_args(argv).command]()
    print("\nAll requirements met." if ok else "\nA requirement was not met.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
