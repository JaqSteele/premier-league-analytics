"""Structural date checks for one season (decision D-022).

Count checks cannot see a wrong date: in 2019/20 the source dated 66 matches a year
early and every count still balanced. These checks look at the shape of the calendar.

Errors are things that cannot happen in a real league season. They make the dataset
unusable for chronological evaluation, so `pla validate` refuses to publish while any
remain. Warnings are unusual but possible, and need a person to look. Notes record
normal scheduling (fixtures moved away from their round) without asking for action.

Errors
- `season_window`: a match dated outside the season's window (default 1 August of the
  first year to 31 July of the second; a season can override it in the config).
- `before_opening_round`: a match dated before the season's opening fixtures. The
  opening date is the earliest match among the three lowest-numbered rounds, not the
  first match of round 1, so a wholly postponed round 1 does not make every other
  match look early.
- `same_day_clash`: a team with more than one match on the same date.
- `after_final_round`: a team with a match dated after its own final-round match (the
  highest round number in the season).

Warnings
- `long_gap`: more than `max_gap_days` between consecutive match dates, unless the exact
  gap is listed as a documented exception (an exception that matches nothing is itself
  reported, so exceptions cannot go stale silently).
- `consecutive_days`: a team playing on two consecutive dates.
- `round_unparsed`: round labels without a number. Those rows are listed and left out
  of the round-based checks; every other row is still checked.
- `round_far_early` (secondary diagnostic): a match dated before the usual date of the
  round `far_early_rounds` earlier than its own. A round's usual date is the median of
  its own first date and its neighbours' first dates, so one wholly postponed round does
  not distort it; two or more adjacent wholly postponed rounds can. It never flags late
  (postponed) fixtures and does not look for every kind of anomaly; block errors at the
  season's edges are caught by the errors above.

Notes
- `rearranged`: matches more than `rearranged_days` from their round's median date. A round
  that is moved as a whole carries its median with it, so its fixtures are not listed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from itertools import pairwise

import pandas as pd

DEFAULTS = {
    "season_window": {"start": "08-01", "end": "07-31"},
    "season_window_overrides": {},
    "max_gap_days": 60,
    "far_early_rounds": 10,
    "rearranged_days": 14,
    "long_gap_exceptions": {},
}

OPENING_ROUNDS = 3  # the opening date is the earliest match among this many lowest rounds


@dataclass
class DateFinding:
    level: str  # "error" | "warning" | "note"
    check: str
    message: str
    match_ids: list[str] = field(default_factory=list)


def settings(config: dict) -> dict:
    s = {**DEFAULTS, **(config.get("date_checks") or {})}
    s["season_window"] = {**DEFAULTS["season_window"], **(s.get("season_window") or {})}
    s["season_window_overrides"] = s.get("season_window_overrides") or {}
    s["long_gap_exceptions"] = s.get("long_gap_exceptions") or {}
    return s


def season_window(season: str, s: dict) -> tuple[date, date]:
    """(first allowed date, last allowed date). A per-season override replaces the default
    start and/or end (month-day, start in the season's first year, end in its second)."""
    window = {**s["season_window"], **(s["season_window_overrides"].get(season) or {})}
    y0 = int(season[:4])
    sm, sd = (int(x) for x in str(window["start"]).split("-"))
    em, ed = (int(x) for x in str(window["end"]).split("-"))
    return date(y0, sm, sd), date(y0 + 1, em, ed)


def _ids(df: pd.DataFrame) -> list[str]:
    return sorted(df["match_id"].astype(str).unique())


def check_season(g: pd.DataFrame, season: str, config: dict) -> list[DateFinding]:
    """`g` holds one season's matches with match_id, match_date, round, home_key, away_key."""
    s = settings(config)
    out: list[DateFinding] = []
    g = g.reset_index(drop=True).copy()
    g["d"] = pd.to_datetime(g["match_date"]).dt.date

    # Season window.
    lo, hi = season_window(season, s)
    bad = g[(g["d"] < lo) | (g["d"] > hi)]
    if len(bad):
        out.append(
            DateFinding(
                "error",
                "season_window",
                f"{len(bad)} matches dated outside the season window {lo}..{hi} "
                f"({bad['d'].min()} to {bad['d'].max()})",
                _ids(bad),
            )
        )

    # Team-level checks: one row per team per match.
    long = pd.concat(
        [
            g[["match_id", "d", "round"]].assign(team=g["home_key"]),
            g[["match_id", "d", "round"]].assign(team=g["away_key"]),
        ],
        ignore_index=True,
    )
    clash = long[long.duplicated(["team", "d"], keep=False)]
    for (team, d), c in clash.groupby(["team", "d"]):
        out.append(
            DateFinding("error", "same_day_clash", f"{team} has {len(c)} matches on {d}", _ids(c))
        )
    for team, tg in long.sort_values("d").groupby("team"):
        days = sorted(set(tg["d"]))
        for a, b in pairwise(days):
            if (b - a).days == 1:
                out.append(
                    DateFinding(
                        "warning",
                        "consecutive_days",
                        f"{team} plays on consecutive dates {a} and {b}",
                        _ids(tg[tg["d"].isin([a, b])]),
                    )
                )

    # Long gaps between consecutive match dates.
    exceptions = [
        (date.fromisoformat(str(e["from"])), date.fromisoformat(str(e["to"])))
        for e in (s["long_gap_exceptions"].get(season) or [])
    ]
    used = set()
    days = sorted(set(g["d"]))
    for a, b in pairwise(days):
        gap = (b - a).days
        if gap > s["max_gap_days"]:
            if (a, b) in exceptions:
                used.add((a, b))
                continue
            out.append(
                DateFinding(
                    "warning",
                    "long_gap",
                    f"{gap} days without a match between {a} and {b} (limit "
                    f"{s['max_gap_days']}; not a documented exception)",
                )
            )
    for a, b in exceptions:
        if (a, b) not in used:
            out.append(
                DateFinding(
                    "warning",
                    "long_gap",
                    f"documented long-gap exception {a}..{b} does not match a gap in the data",
                )
            )

    # Round-based checks use only rows whose round label contains a number.
    g["rnd"] = pd.to_numeric(g["round"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    unparsed = g[g["rnd"].isna()]
    if len(unparsed):
        labels = sorted(set(unparsed["round"].astype(str)))
        out.append(
            DateFinding(
                "warning",
                "round_unparsed",
                f"{len(unparsed)} matches have a round label without a number {labels}; "
                "they are left out of the round-based checks",
                _ids(unparsed),
            )
        )
    r = g[g["rnd"].notna()].copy()
    if r.empty:
        return out
    r["rnd"] = r["rnd"].astype(int)
    rlong = pd.concat(
        [
            r[["match_id", "d", "rnd"]].assign(team=r["home_key"]),
            r[["match_id", "d", "rnd"]].assign(team=r["away_key"]),
        ],
        ignore_index=True,
    )

    first = r.groupby("rnd")["d"].min().sort_index()
    opening_rounds = list(first.index[:OPENING_ROUNDS])
    opening = min(first[x] for x in opening_rounds)
    early = r[r["d"] < opening]
    if len(early):
        out.append(
            DateFinding(
                "error",
                "before_opening_round",
                f"{len(early)} matches dated before the season's opening fixtures ({opening}, "
                f"the earliest match in rounds {opening_rounds}), rounds "
                f"{sorted(int(x) for x in early['rnd'].unique())}",
                _ids(early),
            )
        )

    # Secondary diagnostic: fixtures brought far forward.
    k = int(s["far_early_rounds"])
    rounds = list(first.index)
    anchor = {}
    for i, rr in enumerate(rounds):
        window = sorted(first[x] for x in rounds[max(0, i - 1) : i + 2])
        anchor[rr] = window[len(window) // 2]
    far = r[
        r.apply(lambda x: (x["rnd"] - k) in anchor and x["d"] < anchor[x["rnd"] - k], axis=1)
        & (r["d"] >= opening)
    ]
    if len(far):
        out.append(
            DateFinding(
                "warning",
                "round_far_early",
                f"{len(far)} matches dated before the usual date of the round {k} rounds "
                "earlier (secondary diagnostic; a round's usual date is the median of its own "
                "and its neighbours' first dates)",
                _ids(far),
            )
        )

    last_round = int(r["rnd"].max())
    for team, tg in rlong.groupby("team"):
        final = tg[tg["rnd"] == last_round]
        if len(final) != 1:
            continue  # a missing or duplicated final-round fixture is reported elsewhere
        after = long[(long["team"] == team) & (long["d"] > final["d"].iloc[0])]
        if len(after):
            out.append(
                DateFinding(
                    "error",
                    "after_final_round",
                    f"{team} has {len(after)} matches dated after its round-{last_round} match "
                    f"({final['d'].iloc[0]})",
                    _ids(after) + _ids(final),
                )
            )

    median = r.groupby("rnd")["d"].agg(lambda x: sorted(x)[len(x) // 2])
    dev = r.apply(lambda x: abs((x["d"] - median[x["rnd"]]).days), axis=1)
    moved = r[dev > int(s["rearranged_days"])]
    if len(moved):
        out.append(
            DateFinding(
                "note",
                "rearranged",
                f"{len(moved)} fixtures played more than {s['rearranged_days']} days from their "
                "round's median date (normal rescheduling)",
                _ids(moved),
            )
        )
    return out
