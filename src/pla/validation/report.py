"""Validation report: measures the dataset and reports what it finds (decision D-016).

Nothing here assumes a season is complete. Expected counts come from
configs/competition.yaml and are compared with what is actually in the data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import permutations

import pandas as pd

from pla.validation.dates import DateFinding, check_season


@dataclass
class SeasonReport:
    season: str
    matches_found: int
    matches_expected: int
    teams_found: int
    teams_expected: int
    finished: int
    scheduled: int
    first_date: str | None
    last_date: str | None
    missing_fixtures: list[str] = field(default_factory=list)
    duplicate_fixtures: list[str] = field(default_factory=list)
    unresolved_team_names: list[str] = field(default_factory=list)
    missing_half_time: int = 0
    missing_kickoff_time: int = 0
    date_overrides_applied: int = 0
    date_findings: list[DateFinding] = field(default_factory=list)

    def _dates(self, level: str) -> list[DateFinding]:
        return [f for f in self.date_findings if f.level == level]

    @property
    def date_errors(self) -> list[DateFinding]:
        return self._dates("error")

    @property
    def date_warnings(self) -> list[DateFinding]:
        return self._dates("warning")

    @property
    def issues(self) -> list[str]:
        out = []
        if self.matches_found != self.matches_expected:
            out.append(f"{self.matches_found} matches found, {self.matches_expected} expected")
        if self.teams_found != self.teams_expected:
            out.append(f"{self.teams_found} teams found, {self.teams_expected} expected")
        if self.scheduled:
            out.append(f"{self.scheduled} matches without a result")
        if self.missing_fixtures:
            out.append(f"{len(self.missing_fixtures)} missing fixtures")
        if self.duplicate_fixtures:
            out.append(f"{len(self.duplicate_fixtures)} duplicate fixtures")
        if self.unresolved_team_names:
            out.append(f"unresolved team names: {self.unresolved_team_names}")
        out += [f"date error ({f.check}): {f.message}" for f in self.date_errors]
        out += [f"date warning ({f.check}): {f.message}" for f in self.date_warnings]
        return out


@dataclass
class ValidationReport:
    seasons: list[SeasonReport]
    totals: dict
    notes: list[str]

    def to_dict(self) -> dict:
        return {
            "seasons": [asdict(s) | {"issues": s.issues} for s in self.seasons],
            "totals": self.totals,
            "notes": self.notes,
        }


def expected_for(season: str, config: dict) -> tuple[int, int]:
    exp = config["expected"]
    o = exp.get("overrides", {}).get(season, exp["default"])
    return int(o["teams"]), int(o["matches"])


def validate(matches: pd.DataFrame, results: pd.DataFrame, config: dict) -> ValidationReport:
    m = matches.merge(results[["match_id", "ht_home_goals"]], on="match_id", how="left")
    # A name that did not resolve keeps its raw text so it still counts as a team and shows up.
    m["home_key"] = m["home_team_id"].fillna("UNRESOLVED:" + m["home_team_name_raw"])
    m["away_key"] = m["away_team_id"].fillna("UNRESOLVED:" + m["away_team_name_raw"])

    seasons = []
    overridden = (
        m["date_override_applied"].fillna(False).astype(bool)
        if "date_override_applied" in m.columns
        else pd.Series(False, index=m.index)
    )
    for season, g in m.groupby("season", sort=True):
        teams_exp, matches_exp = expected_for(season, config)
        teams = sorted(set(g["home_key"]) | set(g["away_key"]))
        pair_counts = g.groupby(["home_key", "away_key"]).size()
        present = set(pair_counts.index)
        missing = sorted(f"{h} v {a}" for h, a in permutations(teams, 2) if (h, a) not in present)
        dupes = sorted(f"{h} v {a} (x{n})" for (h, a), n in pair_counts.items() if n > 1)
        unresolved = sorted(
            set(g.loc[g["home_team_id"].isna(), "home_team_name_raw"])
            | set(g.loc[g["away_team_id"].isna(), "away_team_name_raw"])
        )
        finished = g["status"].eq("finished")
        seasons.append(
            SeasonReport(
                season=season,
                matches_found=len(g),
                matches_expected=matches_exp,
                teams_found=len(teams),
                teams_expected=teams_exp,
                finished=int(finished.sum()),
                scheduled=int((~finished).sum()),
                first_date=str(g["match_date"].min()) if len(g) else None,
                last_date=str(g["match_date"].max()) if len(g) else None,
                missing_fixtures=missing,
                duplicate_fixtures=dupes,
                unresolved_team_names=unresolved,
                missing_half_time=int((finished & g["ht_home_goals"].isna()).sum()),
                missing_kickoff_time=int(g["kickoff_local_time"].isna().sum()),
                date_overrides_applied=int(overridden.loc[g.index].sum()),
                date_findings=check_season(g, season, config),
            )
        )

    totals = {
        "seasons": len(seasons),
        "matches": len(m),
        "finished": int(m["status"].eq("finished").sum()),
        "seasons_with_issues": [s.season for s in seasons if s.issues],
        "missing_half_time": sum(s.missing_half_time for s in seasons),
        "missing_kickoff_time": sum(s.missing_kickoff_time for s in seasons),
        "date_errors": sum(len(s.date_errors) for s in seasons),
        "date_warnings": sum(len(s.date_warnings) for s in seasons),
        "date_overrides_applied": sum(s.date_overrides_applied for s in seasons),
        "rearranged_fixtures": sum(
            len(f.match_ids) for s in seasons for f in s.date_findings if f.check == "rearranged"
        ),
        "kickoff_utc_known": int(m["kickoff_utc"].notna().sum()),
        "result_known_at_known": int(results["result_known_at_utc"].notna().sum())
        if len(results)
        else 0,
    }
    notes = [
        (
            "kickoff_utc is filled only when the source states a time zone; "
            f"{totals['kickoff_utc_known']} of {totals['matches']} matches have one."
        ),
        (
            "result_known_at_utc is null when the source does not record it; "
            f"{totals['result_known_at_known']} results have it. Until it exists, features must use "
            "only matches on strictly earlier dates (decision D-015)."
        ),
        (
            f"{totals['date_overrides_applied']} match dates were corrected through documented "
            "overrides (configs/date_overrides.csv, decision D-021); the source's own date is "
            "kept in match_date_source."
        ),
        (
            "Date errors stop publication; date warnings need a person to review them. "
            f"{totals['rearranged_fixtures']} fixtures were played well away from their round's "
            "usual date, which is normal rescheduling and is listed in the JSON report only."
        ),
    ]
    return ValidationReport(seasons=seasons, totals=totals, notes=notes)


def to_markdown(report: ValidationReport) -> str:
    t = report.totals
    lines = [
        "# Validation report",
        "",
        f"Seasons: {t['seasons']} · matches: {t['matches']} · finished: {t['finished']}",
        "",
        (
            "| Season | Matches (found / expected) | Teams (found / expected) | Without result | "
            "Missing fixtures | Duplicates | Unresolved names | Missing HT | Missing kickoff time | "
            "Date errors | Date warnings | Date overrides |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in report.seasons:
        lines.append(
            f"| {s.season} | {s.matches_found} / {s.matches_expected} | {s.teams_found} / "
            f"{s.teams_expected} | {s.scheduled} | {len(s.missing_fixtures)} | "
            f"{len(s.duplicate_fixtures)} | {len(s.unresolved_team_names)} | "
            f"{s.missing_half_time} | {s.missing_kickoff_time} | {len(s.date_errors)} | "
            f"{len(s.date_warnings)} | {s.date_overrides_applied} |"
        )
    lines += ["", "## Issues", ""]
    issues = [(s.season, i) for s in report.seasons for i in s.issues]
    lines += [f"- {season}: {i}" for season, i in issues] or ["- None found."]
    detail = [s for s in report.seasons if s.missing_fixtures or s.duplicate_fixtures]
    for s in detail:
        lines += ["", f"### {s.season} fixture detail", ""]
        lines += [f"- missing: {x}" for x in s.missing_fixtures]
        lines += [f"- duplicate: {x}" for x in s.duplicate_fixtures]
    lines += ["", "## Notes", ""] + [f"- {n}" for n in report.notes]
    return "\n".join(lines) + "\n"
