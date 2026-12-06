"""Adapter for openfootball's football.json (public domain).

Source: https://github.com/openfootball/football.json  (licence: public domain,
"Use as you please with no restrictions whatsoever"). EPL files exist from 2010-11.

What the source gives, and what we do with it:
- `date` (YYYY-MM-DD)          -> match_date
- `time` (e.g. "15:00")         -> kickoff_local_time. No time zone is stated, so
                                   kickoff_timezone and kickoff_utc stay null (D-015).
- `team1` / `team2`             -> home / away, resolved through configs/team_aliases.csv
- `score.ft` / `score.ht`       -> full-time / half-time goals. Some files give
                                   `score` as a bare [home, away] list: we read that as
                                   full time and leave half time null.
- no score                      -> status "scheduled", no result row.
- when the result became known -> not in the source, so result_known_at_utc is null.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date

import pandas as pd

from pla.ingest.base import IngestError, ParsedSeason, RawFile, utc_now_iso
from pla.teams import resolve

SEASON_RE = re.compile(r"^(\d{4})-(\d{2})$")


class OpenFootballAdapter:
    name = "openfootball"
    licence_tier = "public_domain"
    url_template = (
        "https://raw.githubusercontent.com/openfootball/football.json/master/{season}/en.1.json"
    )

    def url_for(self, season: str) -> str:
        check_season(season)
        return self.url_template.format(season=season)

    def parse(self, raw: RawFile, aliases: pd.DataFrame) -> ParsedSeason:
        try:
            doc = json.loads(raw.content)
        except json.JSONDecodeError as exc:
            raise IngestError(f"{raw.season}: file is not valid JSON ({exc})") from exc
        if "matches" not in doc:
            raise IngestError(f"{raw.season}: no 'matches' key")

        ingested_at = utc_now_iso()
        match_rows, result_rows = [], []
        for i, m in enumerate(doc["matches"]):
            where = f"{raw.season} match #{i}"
            home_raw, away_raw = m.get("team1"), m.get("team2")
            if not home_raw or not away_raw:
                raise IngestError(f"{where}: missing team name")
            if home_raw == away_raw:
                raise IngestError(f"{where}: team plays itself ({home_raw})")
            try:
                match_date = date.fromisoformat(m["date"])
            except (KeyError, ValueError) as exc:
                raise IngestError(f"{where}: bad or missing date {m.get('date')!r}") from exc

            match_id = make_match_id(raw.season, match_date.isoformat(), home_raw, away_raw)
            provenance = {
                "source": self.name,
                "source_record_id": f"{raw.season}/{i}",
                "licence_tier": self.licence_tier,
                "raw_file_hash": raw.sha256,
                "ingested_at_utc": ingested_at,
            }
            ft, ht = read_score(m.get("score"), where)
            match_rows.append(
                {
                    "match_id": match_id,
                    "competition": "EPL",
                    "season": raw.season,
                    "match_date": match_date,
                    "round": m.get("round"),
                    "kickoff_local_time": m.get("time"),
                    "kickoff_timezone": None,
                    "kickoff_utc": None,
                    "home_team_name_raw": home_raw,
                    "away_team_name_raw": away_raw,
                    "status": "finished" if ft else "scheduled",
                    **provenance,
                }
            )
            if ft:
                result_rows.append(
                    {
                        "match_id": match_id,
                        "home_goals": ft[0],
                        "away_goals": ft[1],
                        "ht_home_goals": ht[0] if ht else None,
                        "ht_away_goals": ht[1] if ht else None,
                        "result_known_at_utc": None,
                        **provenance,
                    }
                )

        matches = pd.DataFrame(match_rows)
        if not matches.empty:
            matches["home_team_id"] = resolve(matches["home_team_name_raw"], self.name, aliases)
            matches["away_team_id"] = resolve(matches["away_team_name_raw"], self.name, aliases)
        results = pd.DataFrame(result_rows)
        for col in ("ht_home_goals", "ht_away_goals"):
            if col in results:
                results[col] = results[col].astype("Int64")
        return ParsedSeason(matches=matches, results=results)


def read_score(score, where: str) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
    """Return (full_time, half_time); either may be None. Impossible values raise."""
    if score in (None, {}, []):
        return None, None
    if isinstance(score, list):  # bare [home, away] = full time only
        return _pair(score, where, "ft"), None
    if isinstance(score, dict):
        ft = _pair(score["ft"], where, "ft") if "ft" in score else None
        ht = _pair(score["ht"], where, "ht") if "ht" in score else None
        if ht and not ft:
            raise IngestError(f"{where}: half-time score without full-time score")
        if ft and ht and (ht[0] > ft[0] or ht[1] > ft[1]):
            raise IngestError(f"{where}: half-time goals exceed full-time goals {ht} > {ft}")
        return ft, ht
    raise IngestError(f"{where}: unrecognised score format {score!r}")


def _pair(value, where: str, label: str) -> tuple[int, int]:
    if not (isinstance(value, list) and len(value) == 2 and all(isinstance(v, int) for v in value)):
        raise IngestError(f"{where}: {label} score is not two integers: {value!r}")
    if value[0] < 0 or value[1] < 0:
        raise IngestError(f"{where}: negative goals in {label} score {value}")
    return value[0], value[1]


def make_match_id(season: str, match_date: str, home_raw: str, away_raw: str) -> str:
    """Stable id from facts in the source. Re-running ingest gives the same ids."""
    digest = hashlib.sha1(f"EPL|{season}|{match_date}|{home_raw}|{away_raw}".encode()).hexdigest()
    return f"m_{digest[:12]}"


def check_season(season: str) -> None:
    m = SEASON_RE.match(season)
    if not m or (int(m.group(1)) + 1) % 100 != int(m.group(2)):
        raise ValueError(f"season must look like '2023-24', got {season!r}")


def season_range(spec: str) -> list[str]:
    """'2010-11:2012-13' -> ['2010-11', '2011-12', '2012-13']; a single season is allowed."""
    first, _, last = spec.partition(":")
    last = last or first
    check_season(first)
    check_season(last)
    y0, y1 = int(first[:4]), int(last[:4])
    if y1 < y0:
        raise ValueError(f"season range runs backwards: {spec}")
    return [f"{y}-{(y + 1) % 100:02d}" for y in range(y0, y1 + 1)]
