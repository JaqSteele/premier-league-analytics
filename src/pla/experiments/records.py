"""Shared rules for the JSON records kept beside the runs: canonical form, content hash, identity.

Selections, comparisons, diagnostics, calibration reports and over/under runs all use these. The
content hash finds accidental changes. It is not a signature: whoever edits a record can also
recalculate its hash, so every kind of record has a `recheck` that recalculates its contents.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import platform
import uuid
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

import pla
from pla.evaluation.errors import EvaluationInputError
from pla.evaluation.provenance import canonical_json
from pla.experiments.store import TMP_PREFIX, RunStoreError

ENVIRONMENT_KEYS = {"pla_version", "python_version", "numpy_version", "pandas_version"}
CREATION_KEYS = {"created_at_utc", "git_commit", "git_dirty", "environment", "content_sha256"}
"""Facts about when and where a record was made; everything else can be recalculated."""


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content_sha256(record: dict) -> str:
    """SHA-256 of the record's canonical JSON without its own `content_sha256` field."""
    body = {key: value for key, value in record.items() if key != "content_sha256"}
    return sha256(canonical_json(body).encode("utf-8"))


# --- Checks ----------------------------------------------------------------------------------


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RunStoreError(message)


def keys(value: object, expected: set[str], where: str) -> dict:
    require(isinstance(value, dict) and set(value) == expected, f"unexpected {where} keys")
    return value


def is_hex(value: object, length: int) -> bool:
    return (
        isinstance(value, str) and len(value) == length and not set(value) - set("0123456789abcdef")
    )


def is_float(value: object) -> bool:
    return type(value) is float and math.isfinite(value)


def check_git(record: dict, where: str) -> None:
    commit, dirty = record["git_commit"], record["git_dirty"]
    require(commit is None or is_hex(commit, 40), f"{where}: invalid git_commit")
    require(dirty is None or type(dirty) is bool, f"{where}: invalid git_dirty")


def check_creation(record: dict, where: str) -> None:
    """The creation time, Git state and software versions."""
    try:
        created = dt.datetime.fromisoformat(record["created_at_utc"])
    except (TypeError, ValueError):
        raise RunStoreError("created_at_utc must be an ISO 8601 timestamp") from None
    require(created.utcoffset() == dt.timedelta(0), "created_at_utc must be in UTC")
    check_git(record, where)
    environment = keys(record["environment"], ENVIRONMENT_KEYS, "environment")
    require(all(isinstance(v, str) and v for v in environment.values()), "invalid environment")


# --- Making, writing and reading -------------------------------------------------------------


def creation_facts(
    git_commit: str | None, git_dirty: bool | None, created_at_utc: str | None
) -> dict:
    return {
        "created_at_utc": created_at_utc or dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "environment": {
            "pla_version": pla.__version__,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
        },
    }


def write_new(record: dict, final: Path, experiments_dir: Path, what: str) -> Path:
    """Write a validated record in one step. An existing one is refused, never overwritten."""
    if final.exists():
        raise RunStoreError(f"{what} already exists; records are never overwritten")
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = experiments_dir / f"{TMP_PREFIX}{final.stem}-{uuid.uuid4().hex}"
    try:
        tmp.write_bytes((canonical_json(record) + "\n").encode("utf-8"))
        if final.exists():
            raise RunStoreError(f"{what} already exists; records are never overwritten")
        os.rename(tmp, final)
    finally:
        tmp.unlink(missing_ok=True)
    return final


def read_canonical(path: Path, what: str, validate: Callable[[object], None]) -> dict:
    """Read and validate a record, which must be in canonical form. Every problem is a
    `RunStoreError` that starts with `what`."""
    if not path.is_file():
        raise RunStoreError(f"{what}: record is missing")
    try:
        text = path.read_bytes().decode("utf-8")
        record = json.loads(text)
        validate(record)
        canonical = canonical_json(record) + "\n"
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RunStoreError(f"{what}: not valid JSON ({exc})") from None
    except (RunStoreError, EvaluationInputError) as exc:
        raise RunStoreError(f"{what}: {exc}") from None
    except (TypeError, KeyError, AttributeError, ValueError, IndexError) as exc:
        raise RunStoreError(f"{what}: malformed record ({type(exc).__name__}: {exc})") from None
    if text != canonical:
        raise RunStoreError(f"{what}: record is not in canonical form")
    return record
