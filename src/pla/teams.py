"""Team identity: mapping each provider's team names to one stable `team_id`."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from pla.paths import CONFIGS

ALIAS_FILE = CONFIGS / "team_aliases.csv"


def load_aliases(path: Path = ALIAS_FILE) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str)


def team_table(aliases: pd.DataFrame) -> pd.DataFrame:
    teams = aliases[["team_id", "canonical_name"]].drop_duplicates()
    clash = teams[teams.duplicated("team_id", keep=False)]
    if not clash.empty:
        raise ValueError(f"team_id with more than one canonical name: {clash.to_dict('records')}")
    return teams.sort_values("team_id").reset_index(drop=True)


def resolve(names: pd.Series, provider: str, aliases: pd.DataFrame) -> pd.Series:
    """Map provider names to team_id. Unknown names become null (and are reported, not guessed)."""
    lookup = aliases.loc[aliases["provider"] == provider].set_index("provider_team_name")["team_id"]
    return names.map(lookup)
