"""Canonical hashes and run manifests (decision D-031). Definitions: docs/evaluation.md.

Every hash is the lowercase hexadecimal SHA-256 of UTF-8 bytes (no byte-order mark), produced by
one of the canonical serialisations below. The scheme as a whole is named by `HASH_SCHEME`; any
change to a serialisation needs a new scheme name.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import platform
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

import pla
from pla.evaluation.errors import ProvenanceError, with_ids
from pla.evaluation.metrics import METRICS_VERSION

HASH_SCHEME = "pla-canonical-v1"
SNAPSHOT_HEADER = "pla.evaluation.snapshot/1"
SNAPSHOT_COLUMNS = (
    "match_id",
    "season",
    "match_date",
    "status",
    "home_team_id",
    "away_team_id",
    "home_goals",
    "away_goals",
)
RUN_ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]{2,63}")
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_GIT_COMMIT_PATTERN = re.compile(r"[0-9a-f]{40}")
_PROHIBITED_SEPARATORS = ("\t", "\n", "\r")


def _sha256(text: str) -> str:
    try:
        data = text.encode("utf-8")
    except UnicodeEncodeError as exc:  # for example a lone surrogate code point
        raise ProvenanceError(f"text cannot be encoded as UTF-8 for hashing ({exc})") from None
    return hashlib.sha256(data).hexdigest()


def is_missing(value: object) -> bool:
    """True for None, NaN and pandas missing markers (pd.NA, NaT)."""
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    return isinstance(value, float) and math.isnan(value)


def check_identifier(value: object, what: str, error: type[ValueError] = ProvenanceError) -> str:
    """Return `value` if it is a non-empty str without TAB, LF or CR; otherwise raise `error`."""
    if not isinstance(value, str):
        raise error(f"{what} must be a string, got {type(value).__name__} {value!r}")
    if value == "":
        raise error(f"{what} must not be empty")
    if any(sep in value for sep in _PROHIBITED_SEPARATORS):
        raise error(f"{what} must not contain TAB, LF or CR: {value!r}")
    return value


def check_date(value: object, what: str, error: type[ValueError] = ProvenanceError) -> dt.date:
    """Return `value` if it is a datetime.date (and not a datetime); otherwise raise `error`."""
    if not isinstance(value, dt.date) or isinstance(value, dt.datetime):
        raise error(f"{what} must be a datetime.date, got {type(value).__name__} {value!r}")
    return value


# --- Canonical JSON and configuration hash ---------------------------------------------------


def _check_json_value(value: object, path: str) -> None:
    kind = type(value)
    if value is None or kind in (bool, str, int):
        return
    if kind is float:
        if not math.isfinite(value):
            raise ProvenanceError(f"{path}: non-finite float {value!r} is not allowed")
        return
    if kind is list:
        for i, item in enumerate(value):
            _check_json_value(item, f"{path}[{i}]")
        return
    if kind is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ProvenanceError(f"{path}: keys must be strings, got {key!r}")
            _check_json_value(item, f"{path}.{key}")
        return
    raise ProvenanceError(f"{path}: unsupported type {kind.__name__} ({value!r})")


def canonical_json(value: object) -> str:
    """Canonical JSON text: sorted keys, no whitespace, UTF-8 characters kept, no NaN or infinity.

    Only dict (str keys), list, str, int, finite float, bool and None are accepted, by exact type;
    tuples, sets, dates and NumPy scalars are rejected rather than converted.
    """
    _check_json_value(value, "$")
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def config_sha256(config: object) -> str:
    """SHA-256 of the canonical JSON of a configuration, which must be a JSON object."""
    if type(config) is not dict:
        raise ProvenanceError(f"config must be a dict, got {type(config).__name__}")
    return _sha256(canonical_json(config))


# --- Data snapshot and scope hashes ----------------------------------------------------------


def _is_whole_number(value: object) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, (int, np.integer)):
        return True
    return isinstance(value, (float, np.floating)) and math.isfinite(value) and value == int(value)


def _encode_goal(value: object, what: str) -> str:
    if not _is_whole_number(value):
        raise ProvenanceError(f"{what} must be a whole number, got {value!r}")
    number = int(value)
    if number < 0:
        raise ProvenanceError(f"{what} must be >= 0, got {number}")
    return str(number)


def data_snapshot_sha256(matches: pd.DataFrame, results: pd.DataFrame) -> str:
    """SHA-256 of the canonical snapshot text of development matches and their results.

    Text: the header line `pla.evaluation.snapshot/1`, a line of the column names in
    `SNAPSHOT_COLUMNS` order, then one line per match sorted by `match_id` (Python string order).
    Fields are separated by one TAB and every line ends with one LF. Strings are written as
    stored, dates as YYYY-MM-DD and goals as base-10 integers; a match without a result has both
    goal fields empty. Row order of the inputs does not affect the hash.
    """
    goals: dict[str, tuple[object, object]] = {}
    for match_id, home, away in results[["match_id", "home_goals", "away_goals"]].itertuples(
        index=False, name=None
    ):
        check_identifier(match_id, "result match_id")
        if match_id in goals:
            raise ProvenanceError(with_ids("duplicate result rows", [match_id]))
        goals[match_id] = (home, away)

    lines: dict[str, str] = {}
    columns = list(SNAPSHOT_COLUMNS[:6])
    for match_id, season, match_date, status, home_id, away_id in matches[columns].itertuples(
        index=False, name=None
    ):
        check_identifier(match_id, "match_id")
        if match_id in lines:
            raise ProvenanceError(with_ids("duplicate match rows", [match_id]))
        fields = [
            match_id,
            check_identifier(season, f"season of {match_id}"),
            check_date(match_date, f"match_date of {match_id}").isoformat(),
            check_identifier(status, f"status of {match_id}"),
            check_identifier(home_id, f"home_team_id of {match_id}"),
            check_identifier(away_id, f"away_team_id of {match_id}"),
        ]
        home, away = goals.pop(match_id, (None, None))
        if is_missing(home) and is_missing(away):
            fields += ["", ""]
        elif is_missing(home) or is_missing(away):
            raise ProvenanceError(
                with_ids("home and away goals must both be present or both absent", [match_id])
            )
        else:
            fields += [
                _encode_goal(home, f"home_goals of {match_id}"),
                _encode_goal(away, f"away_goals of {match_id}"),
            ]
        lines[match_id] = "\t".join(fields)
    if goals:
        raise ProvenanceError(with_ids("result rows without a match", goals))

    text = SNAPSHOT_HEADER + "\n" + "\t".join(SNAPSHOT_COLUMNS) + "\n"
    text += "".join(lines[key] + "\n" for key in sorted(lines))
    return _sha256(text)


def scope_sha256(match_ids: Iterable[str]) -> str:
    """SHA-256 of the sorted, unique match identifiers, each followed by LF."""
    ids = [check_identifier(m, "scope match_id") for m in match_ids]
    duplicates = {m for m, count in Counter(ids).items() if count > 1}
    if duplicates:
        raise ProvenanceError(with_ids("duplicate scope match_ids", duplicates))
    return _sha256("".join(m + "\n" for m in sorted(ids)))


# --- Records ---------------------------------------------------------------------------------


def encode_record_value(value: object) -> object:
    """Prepare a summary value for a JSON record: +inf becomes "+inf"; NaN and -inf are errors."""
    if isinstance(value, dict):
        return {key: encode_record_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_record_value(item) for item in value]
    if type(value) is float and not math.isfinite(value):
        if value == math.inf:
            return "+inf"
        raise ProvenanceError(f"records cannot contain {value!r}")
    return value


# --- Run manifest ----------------------------------------------------------------------------


@dataclass(frozen=True)
class RunManifest:
    """Provenance of one forecasting run. Validated on creation; immutable afterwards.

    The configuration is stored as its canonical JSON text, so it cannot be changed after the
    hash was taken; `config` returns a fresh parsed copy.
    """

    run_id: str
    model_id: str
    model_version: str
    config_json: str
    config_sha256: str
    created_at_utc: str
    git_commit: str | None
    git_dirty: bool | None
    pla_version: str
    python_version: str
    numpy_version: str
    pandas_version: str
    metrics_version: str
    data_snapshot_sha256: str
    hash_scheme: str = HASH_SCHEME

    def __post_init__(self) -> None:
        check_identifier(self.run_id, "run_id")
        if not RUN_ID_PATTERN.fullmatch(self.run_id):
            raise ProvenanceError(f"run_id must match {RUN_ID_PATTERN.pattern}: {self.run_id!r}")
        for name in (
            "model_id",
            "model_version",
            "pla_version",
            "python_version",
            "numpy_version",
            "pandas_version",
            "metrics_version",
        ):
            check_identifier(getattr(self, name), name)
        if not isinstance(self.config_json, str):
            raise ProvenanceError("config_json must be a string")
        try:
            config = json.loads(self.config_json)
        except json.JSONDecodeError as exc:
            raise ProvenanceError(f"config_json is not valid JSON ({exc})") from None
        if type(config) is not dict:
            raise ProvenanceError("config_json must encode a JSON object")
        if canonical_json(config) != self.config_json:
            raise ProvenanceError("config_json is not in canonical form")
        if self.config_sha256 != _sha256(self.config_json):
            raise ProvenanceError("config_sha256 does not match the canonical configuration")
        try:
            created = dt.datetime.fromisoformat(self.created_at_utc)
        except (TypeError, ValueError):
            raise ProvenanceError(
                f"created_at_utc must be an ISO 8601 timestamp: {self.created_at_utc!r}"
            ) from None
        if created.utcoffset() != dt.timedelta(0):
            raise ProvenanceError(f"created_at_utc must be in UTC: {self.created_at_utc!r}")
        if self.git_commit is not None and not (
            isinstance(self.git_commit, str) and _GIT_COMMIT_PATTERN.fullmatch(self.git_commit)
        ):
            raise ProvenanceError(
                f"git_commit must be 40 lowercase hex digits: {self.git_commit!r}"
            )
        if self.git_dirty is not None and type(self.git_dirty) is not bool:
            raise ProvenanceError(f"git_dirty must be a bool or None: {self.git_dirty!r}")
        if not (
            isinstance(self.data_snapshot_sha256, str)
            and _SHA256_PATTERN.fullmatch(self.data_snapshot_sha256)
        ):
            raise ProvenanceError("data_snapshot_sha256 must be 64 lowercase hex digits")
        if self.hash_scheme != HASH_SCHEME:
            raise ProvenanceError(f"hash_scheme must be {HASH_SCHEME!r}: {self.hash_scheme!r}")

    @property
    def config(self) -> dict:
        return json.loads(self.config_json)

    @classmethod
    def create(
        cls,
        *,
        run_id: str,
        model_id: str,
        model_version: str,
        config: dict,
        data_snapshot_sha256: str,
        git_commit: str | None = None,
        git_dirty: bool | None = None,
        created_at_utc: str | None = None,
    ) -> RunManifest:
        """Build a manifest, filling in the configuration hash, versions and creation time."""
        config_text = canonical_json(config) if type(config) is dict else None
        if config_text is None:
            raise ProvenanceError(f"config must be a dict, got {type(config).__name__}")
        return cls(
            run_id=run_id,
            model_id=model_id,
            model_version=model_version,
            config_json=config_text,
            config_sha256=_sha256(config_text),
            created_at_utc=created_at_utc or dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            git_commit=git_commit,
            git_dirty=git_dirty,
            pla_version=pla.__version__,
            python_version=platform.python_version(),
            numpy_version=np.__version__,
            pandas_version=pd.__version__,
            metrics_version=METRICS_VERSION,
            data_snapshot_sha256=data_snapshot_sha256,
        )

    def to_dict(self) -> dict:
        """The manifest as a JSON-ready dict, with the configuration parsed."""
        return {
            "run_id": self.run_id,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "config": self.config,
            "config_sha256": self.config_sha256,
            "created_at_utc": self.created_at_utc,
            "git_commit": self.git_commit,
            "git_dirty": self.git_dirty,
            "pla_version": self.pla_version,
            "python_version": self.python_version,
            "numpy_version": self.numpy_version,
            "pandas_version": self.pandas_version,
            "metrics_version": self.metrics_version,
            "data_snapshot_sha256": self.data_snapshot_sha256,
            "hash_scheme": self.hash_scheme,
        }
