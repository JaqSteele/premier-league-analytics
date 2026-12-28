"""The selection holdout: freeze, one opening, forecasts, joint scoring (D-060, D-068).

    experiments/holdout/freeze.json                        committed: finalists, code, data, rule
    experiments/holdout/opening.json                       committed: the one opening
    experiments/holdout/forecasts/<model>/forecast.json    committed: identities and hashes only
    experiments/holdout/forecasts/<model>/artifacts/...    git-ignored: the forecast table
    experiments/holdout/result.json                        committed: scores, differences, choice
    experiments/holdout/artifacts/journal.jsonl            git-ignored: every attempt, no scores

The order is enforced: each step needs the record of the step before it to be on the remote's
`main` branch, unchanged, and the caller must give the exact hash of the record that was approved.
`load_holdout_data` is the only loader for 2021-22 and 2022-23 and needs the verified opening.
Forecasting reports no score, and `score_holdout` checks all three forecast files completely
before it calculates anything. Final-test files are never opened.

**This is a procedural safeguard, not a security boundary.** It makes an opening visible and
refuses a second one through these commands. It cannot stop someone with access to the files from
reading them, from calling other code, or from rewriting history.
"""

from __future__ import annotations

import datetime as dt
import itertools
import json
import math
import os
import shutil
import uuid
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import InitVar, dataclass
from pathlib import Path

import pandas as pd

from pla import paths
from pla.evaluation.alignment import AlignedForecasts, align
from pla.evaluation.compare import compare
from pla.evaluation.data import RESULT_COLUMNS, DevelopmentData, EvaluationScope, build_scope
from pla.evaluation.evaluate import evaluate
from pla.evaluation.forecasts import (
    ForecastTable,
    forecast_content_sha256,
    validate_forecast_table,
)
from pla.evaluation.periods import HOLDOUT_SEASONS, VALIDATION_SEASONS
from pla.evaluation.provenance import RunManifest, config_sha256
from pla.evaluation.walk_forward import (
    BATCHING,
    CUTOFF_RULE,
    DRIVER_VERSION,
    forecast_by_date,
    run_configuration,
)
from pla.experiments.data_access import (
    EXPERIMENT_SEASONS,
    load_validation_data,
    read_seasons,
)
from pla.experiments.git_state import (
    GitState,
    changed_records,
    commits_touching,
    file_at,
    hidden_changes,
    is_shallow,
    object_ids,
    read_git_state,
    remote_main,
)
from pla.experiments.records import (
    CREATION_KEYS,
    check_creation,
    content_sha256,
    creation_facts,
    is_hex,
    read_canonical,
    write_new,
)
from pla.experiments.records import keys as _keys
from pla.experiments.records import require as _require
from pla.experiments.records import sha256 as _sha256
from pla.experiments.selections import read_selection, selection_family, verify_selections
from pla.experiments.store import (
    FORECASTS_PATH,
    HOLDOUT_DIR,
    RECORD_FILE,
    SELECTIONS_DIR,
    TMP_PREFIX,
    RunStoreError,
    VerifyReport,
    manifest_from_record,
    read_record,
    verify,
)
from pla.models import create_model
from pla.store.partitions import BY_SEASON_DIR, MANIFEST_FILE, read_manifest, sha256_file

FREEZE_FORMAT = "pla.holdout.freeze/1"
OPENING_FORMAT = "pla.holdout.opening/1"
FORECAST_FORMAT = "pla.holdout.forecast/1"
RESULT_FORMAT = "pla.holdout.result/1"

FREEZE = "freeze.json"
OPENING = "opening.json"
RESULT = "result.json"
FORECASTS_DIR = "forecasts"
FORECAST_RECORD = "forecast.json"
LOCAL = "artifacts"
JOURNAL = "journal.jsonl"
PREPARED = "result.prepared.json"
"""In `artifacts/`: the complete result between its calculation and its one move to `result.json`."""

RESULTS_READ = "holdout results read"
RESULT_READY = "score: result ready"

SEASONS = EXPERIMENT_SEASONS + HOLDOUT_SEASONS
"""Every season whose results the procedure may read: history, then the two holdout seasons."""
CONFIRMATION = "open the M3 selection holdout once"
THREADS = ("OPENBLAS_NUM_THREADS", "1")

RULE = {
    "metric": "mean 1X2 log loss over all matches of both holdout seasons together",
    "choose": "lowest",
    "exact_ties": "the finalist that comes first in the frozen order",
    "infinite_log_loss": "cannot be chosen; if every finalist has one, no model is chosen",
}
PROCEDURE = {
    "cutoff_rule": CUTOFF_RULE,
    "batching": BATCHING,
    "driver_version": DRIVER_VERSION,
    "history": "every result of a strictly earlier date from 2010-11 on, earlier holdout results "
    "included",
    "scoring_gate": "no score before all finalists' forecasts are published and verified",
    "interruption": "only missing forecasts are run; any change of model, configuration, code or "
    "data ends the procedure and goes to the owner; the holdout still counts as opened",
    "final_test": "stays locked",
}
STATEMENT = (
    "No holdout result was decoded by the project's experiment commands before this record was "
    "published. There is no second opening."
)
MEANING = (
    "The choice follows the frozen rule. Two seasons are few, so it does not show that the chosen "
    "model is truly best. Differences are description only, without intervals."
)

SOURCE_PATHS = ("src", "pyproject.toml", "uv.lock")
"""Frozen as Git objects. Any difference ends the procedure."""
_MODELS = "src/pla/models/"
MODEL_FILES = {
    "elo": tuple(_MODELS + f for f in ("base.py", "base_rate.py", "elo.py")),
    "poisson": tuple(
        _MODELS + f for f in ("base.py", "base_rate.py", "elo.py", "goals.py", "goals_core.py")
    ),
}
MODEL_FILES["dixon-coles-2s"] = MODEL_FILES["poisson"]
SHARED_FILES = tuple(
    f"src/pla/evaluation/{name}.py"
    for name in (
        "alignment",
        "compare",
        "data",
        "evaluate",
        "forecasts",
        "history",
        "metrics",
        "outcomes",
        "periods",
        "provenance",
        "targets",
    )
)
"""Unchanged since every finalist's validation run, like its model files. The driver,
`walk_forward.py`, did change: its loop moved into `forecast_by_date` (D-069)."""


# --- The approved plan -----------------------------------------------------------------------


@dataclass(frozen=True)
class Finalist:
    """One finalist named by D-060, with the evidence that chose it."""

    model_id: str
    model_version: str
    parameters: dict
    selection_id: str
    selection_sha256: str  # content hash
    run_id: str
    record_sha256: str
    holdout_run_id: str


@dataclass(frozen=True)
class HoldoutPlan:
    """The finalists in tie-breaking order. Only tests and rehearsals use another plan."""

    finalists: tuple[Finalist, ...]
    matches_per_season: int = 380

    @property
    def model_ids(self) -> tuple[str, ...]:
        return tuple(f.model_id for f in self.finalists)


PLAN = HoldoutPlan(
    finalists=(
        Finalist(
            model_id="elo",
            model_version="1",
            parameters={"k": 20, "c": 1.0, "delta": -75},
            selection_id="elo-selection-v1",
            selection_sha256="57d605d120f6036b1697407c1b2231d24b8bb2fafba81c6c6c9d6487ebb2798f",
            run_id="elo-k20-c100-dm75-v1-val",
            record_sha256="e5c0b5919af38e3080f6333001ebc8c4ba5f7d9a4bef7413c2e3cfaee14d4b01",
            holdout_run_id="elo-frozen-v1-holdout",
        ),
        Finalist(
            model_id="poisson",
            model_version="1",
            parameters={"half_life_days": 730, "sigma": 0.22, "delta": 0.1},
            selection_id="poisson-selection-v1",
            selection_sha256="e1f7b1eed2f9433dc1adc97f426c6eddd07354f29a2805f17f1a7bbddaf80bb6",
            run_id="poisson-h730-s022-d010-v1-val",
            record_sha256="ae50d3c09fb098f9b2e701d565886511b098a01b74889f95b7b766d2e9a783ce",
            holdout_run_id="poisson-frozen-v1-holdout",
        ),
        Finalist(
            model_id="dixon-coles-2s",
            model_version="1",
            parameters={"half_life_days": 730, "sigma": 0.22, "delta": 0.1},
            selection_id="dixon-coles-2s-selection-v1",
            selection_sha256="d97b1b41e444b49f1edac239f0083139003a70e8990304e229375c16352669df",
            run_id="dixon-coles-2s-h730-s022-d010-v1-val",
            record_sha256="5ab044e82e69609346fd94e4dc1ff4da03a16366f57272b4093457d4c25c590a",
            holdout_run_id="dixon-coles-2s-frozen-v1-holdout",
        ),
    )
)


@dataclass(frozen=True)
class Workspace:
    """The repository in which the procedure runs. The commands always use this project's own."""

    root: Path = paths.REPO_ROOT
    plan: HoldoutPlan = PLAN

    @property
    def experiments(self) -> Path:
        return self.root / "experiments"

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def folder(self) -> Path:
        return self.experiments / HOLDOUT_DIR

    def path(self, name: str) -> str:
        """A holdout file's path as Git writes it."""
        return f"experiments/{HOLDOUT_DIR}/{name}"


def _forecast_file(model_id: str) -> str:
    return f"{FORECASTS_DIR}/{model_id}/{FORECAST_RECORD}"


# --- Journal and lock ------------------------------------------------------------------------


def _journal(ws: Workspace, event: str, **facts: object) -> None:
    """Append one line and force it to disk, so an interrupted attempt stays visible."""
    path = ws.folder / LOCAL / JOURNAL
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "event": event, **facts}
    earlier = path.read_bytes() if path.is_file() else b""
    with path.open("ab") as handle:
        if earlier and not earlier.endswith(b"\n"):  # the process died while it wrote its last line
            handle.write(b"\n")
        handle.write((json.dumps(entry, sort_keys=True) + "\n").encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())


def _events(folder: Path) -> list[dict]:
    """The journal's entries. A line cut off by a crash is skipped: the act that it announced had
    not happened yet, because every line is on disk before the act."""
    path = folder / LOCAL / JOURNAL
    entries = []
    for line in path.read_bytes().splitlines() if path.is_file() else ():
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict):
            entries.append(entry)
    return entries


@contextmanager
def _attempt(ws: Workspace, command: str) -> Iterator[None]:
    """One command at a time, with its start and its end in the journal.

    The operating system releases the lock if the process dies, so nothing has to be cleaned up.
    """
    path = ws.folder / LOCAL / "lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RunStoreError("another holdout command is running") from None
        try:
            _journal(ws, f"{command}: started")
            try:
                yield
            except BaseException as exc:
                _journal(ws, f"{command}: stopped", error=type(exc).__name__)
                raise
            _journal(ws, f"{command}: finished")
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


# --- Repository checks -----------------------------------------------------------------------


def _check_repository(ws: Workspace) -> GitState:
    """The published state: clean, complete history, and HEAD equal to the remote's `main`."""
    state = read_git_state(ws.root)
    if state.dirty:
        shown = ", ".join(state.changed_paths[:5])
        raise RunStoreError(f"uncommitted source changes ({shown})")
    hidden = hidden_changes(ws.root)
    _require(not hidden, f"files hidden from git status: {', '.join(hidden[:5])}")
    _require(not is_shallow(ws.root), "the repository history is incomplete (shallow clone)")
    for status, path in changed_records(ws.root):
        inside = path.startswith(ws.path(""))
        _require(inside and status == "??", f"a stored record was changed or added: {path}")
    _require(
        remote_main(ws.root) == state.commit,
        "HEAD is not the remote's main branch; push or fetch first",
    )
    return state


def _published(ws: Workspace, name: str, commit: str) -> bytes:
    """A holdout record's bytes, which must be the same on disk and in the published commit."""
    path = ws.folder / name
    _require(path.is_file(), f"{name} does not exist")
    data = path.read_bytes()
    _require(file_at(ws.root, commit, ws.path(name)) == data, f"{name} is not published on main")
    return data


def _only_commit(ws: Workspace, name: str) -> str:
    commits = commits_touching(ws.root, ws.path(name))
    _require(len(commits) == 1, f"{name} must have been committed once and never changed")
    return commits[0]


def _check_threads() -> None:
    name, value = THREADS
    _require(os.environ.get(name) == value, f"set {name}={value} first, as in the validation runs")


# --- Freeze ----------------------------------------------------------------------------------


def _frozen_finalist(ws: Workspace, order: int, finalist: Finalist, commit: str) -> dict:
    """One finalist, checked against its selection, its validation run and the code."""
    name = finalist.model_id
    selection = read_selection(ws.experiments, finalist.selection_id)
    chosen = selection["frozen"]
    _require(
        selection_family(selection).model_id == name
        and selection["content_sha256"] == finalist.selection_sha256,
        f"{name}: not the approved selection record",
    )
    _require(
        chosen["run_id"] == finalist.run_id
        and chosen["parameters"] == finalist.parameters
        and chosen["eligible_seasons"] == list(VALIDATION_SEASONS),
        f"{name}: the selection chose another configuration",
    )
    record = read_record(ws.experiments, finalist.run_id)
    record_sha256 = sha256_file(ws.experiments / finalist.run_id / RECORD_FILE)
    entry = next(r for r in selection["runs"] if r["run_id"] == finalist.run_id)
    manifest = record["evaluation"]["manifest"]
    config = manifest["config"]["model"]
    model = create_model(name, config)
    _require(
        record_sha256 == finalist.record_sha256 == entry["record_sha256"],
        f"{name}: not the approved validation run",
    )
    _require(
        manifest["model_id"] == name
        and manifest["model_version"] == finalist.model_version == model.model_version
        and model.config() == config
        and model.parameters.to_dict() == finalist.parameters,
        f"{name}: model, version or configuration differs from the plan",
    )
    paths = (*MODEL_FILES[name], *SHARED_FILES)
    files = object_ids(ws.root, commit, paths)
    validated = object_ids(ws.root, manifest["git_commit"], paths)
    changed = [p for p in paths if p not in files or files[p] != validated.get(p)]
    _require(not changed, f"{name}: changed since the validation run: {changed}")
    return {
        "tie_order": order,
        "model_id": name,
        "model_version": finalist.model_version,
        "parameters": dict(finalist.parameters),
        "model_config": config,
        "model_config_sha256": config_sha256(config),
        "selection": {
            "path": f"experiments/{SELECTIONS_DIR}/{finalist.selection_id}.json",
            "selection_id": finalist.selection_id,
            "file_sha256": sha256_file(
                ws.experiments / SELECTIONS_DIR / f"{finalist.selection_id}.json"
            ),
            "content_sha256": selection["content_sha256"],
            "tuning_score": chosen["lowest_score"],
            "tuning_score_meaning": chosen["meaning"],
        },
        "validation_run": {
            "run_id": finalist.run_id,
            "record_sha256": record_sha256,
            "forecasts_sha256": record["artifacts"]["forecasts"]["sha256"],
            "forecast_content_sha256": entry["forecast_content_sha256"],
            "config_sha256": manifest["config_sha256"],
            "data_snapshot_sha256": manifest["data_snapshot_sha256"],
            "git_commit": manifest["git_commit"],
        },
        "unchanged_files": files,
        "holdout_run_id": finalist.holdout_run_id,
    }


def _frozen_data(ws: Workspace) -> dict:
    """The data identity. History files are hashed; the hashes of the holdout files are copied
    from the manifest that data preparation wrote, so no holdout file is opened."""
    folder = ws.processed / BY_SEASON_DIR
    manifest = read_manifest(folder)
    _require(
        sha256_file(ws.processed / "match.parquet") == manifest["match_table_sha256"],
        "match.parquet does not match the per-season manifest",
    )
    _require(
        manifest["columns"][: len(RESULT_COLUMNS)] == list(RESULT_COLUMNS),
        "the per-season files have unexpected columns",
    )
    missing = [s for s in SEASONS if s not in manifest["seasons"]]
    _require(not missing, f"seasons missing from the per-season manifest: {missing}")
    files = {s: dict(manifest["seasons"][s]) for s in SEASONS}
    for season in EXPERIMENT_SEASONS:
        _require(
            sha256_file(folder / files[season]["file"]) == files[season]["sha256"],
            f"{season}: result file does not match its recorded hash",
        )
    for season in HOLDOUT_SEASONS:
        _require(
            files[season]["rows"] == ws.plan.matches_per_season,
            f"{season}: expected {ws.plan.matches_per_season} results",
        )
    return {
        "manifest_sha256": sha256_file(folder / MANIFEST_FILE),
        "match_table_sha256": manifest["match_table_sha256"],
        "validation_snapshot_sha256": load_validation_data(ws.processed).snapshot_sha256,
        "history_result_files": {s: files[s] for s in EXPERIMENT_SEASONS},
        "holdout_result_files": {s: files[s] for s in HOLDOUT_SEASONS},
        "holdout_hashes": "copied from the manifest; the holdout files were not opened",
    }


def _freeze_body(ws: Workspace, commit: str) -> dict:
    """Everything in the freeze that can be worked out again from the repository and the data."""
    finalists = [_frozen_finalist(ws, i, f, commit) for i, f in enumerate(ws.plan.finalists, 1)]
    data = _frozen_data(ws)
    for finalist in finalists:
        _require(
            finalist["validation_run"]["data_snapshot_sha256"]
            == data["validation_snapshot_sha256"],
            f"{finalist['model_id']}: validated on other data",
        )
    return {
        "finalists": finalists,
        "code": {
            "git_commit": commit,
            "objects": object_ids(ws.root, commit, SOURCE_PATHS),
        },
        "data": data,
        "scope": {
            "seasons": list(HOLDOUT_SEASONS),
            "matches_per_season": ws.plan.matches_per_season,
            "n_matches": ws.plan.matches_per_season * len(HOLDOUT_SEASONS),
        },
        "thread_setting": {THREADS[0]: THREADS[1]},
        "rule": dict(RULE),
        "procedure": dict(PROCEDURE),
    }


_FREEZE_BODY = {"finalists", "code", "data", "scope", "thread_setting", "rule", "procedure"}


def validate_freeze(record: object) -> None:
    _keys(record, _FREEZE_BODY | CREATION_KEYS | {"record_format"}, "freeze record")
    _require(record["record_format"] == FREEZE_FORMAT, "unknown record_format")
    check_creation(record, "freeze")
    _require(record["content_sha256"] == content_sha256(record), "content hash does not match")
    _require(record["git_dirty"] is False, "a freeze needs a clean working tree")
    _require(record["code"]["git_commit"] == record["git_commit"], "code commit differs")
    objects = _keys(record["code"]["objects"], set(SOURCE_PATHS), "code object")
    _require(all(is_hex(v, 40) for v in objects.values()), "invalid code objects")
    finalists = record["finalists"]
    _require(
        isinstance(finalists, list) and [f["tie_order"] for f in finalists] == [1, 2, 3],
        "a freeze needs three finalists in tie-breaking order",
    )
    for finalist in finalists:
        _require(
            finalist["model_config_sha256"] == config_sha256(finalist["model_config"]),
            f"{finalist['model_id']}: configuration hash does not match",
        )
    _require(
        record["rule"] == RULE and record["procedure"] == PROCEDURE, "not the approved procedure"
    )
    _require(record["scope"]["seasons"] == list(HOLDOUT_SEASONS), "not the holdout seasons")


def _read(ws: Workspace, name: str, validate: Callable[[object], None]) -> dict:
    return read_canonical(ws.folder / name, f"holdout {name}", validate)


def _no_evidence(ws: Workspace, names: Sequence[str], why: str) -> None:
    """Refuse if any of these records exists or was ever committed, or the journal knows of it."""
    for name in names:
        _require(not (ws.folder / name).exists(), f"{why}: {name} exists")
        _require(not commits_touching(ws.root, ws.path(name)), f"{why}: {name} is in the history")
    if OPENING in names:
        seen = {entry.get("event") for entry in _events(ws.folder)}
        _require(not seen & {"open: finished", RESULTS_READ}, f"{why}: see the journal")


_AFTER_OPENING = (OPENING, FORECASTS_DIR, RESULT)


def create_freeze(ws: Workspace, created_at_utc: str | None = None) -> Path:
    """Write the freeze record. It opens nothing; it must then be published and approved."""
    with _attempt(ws, "freeze"):
        state = _check_repository(ws)
        _check_threads()
        _no_evidence(ws, (FREEZE, *_AFTER_OPENING), "the holdout is already frozen")
        report = verify(ws.experiments)
        errors = report.errors + verify_selections(ws.experiments).errors
        _require(not errors, f"the stored evidence does not verify: {errors[:3]}")
        record = {
            "record_format": FREEZE_FORMAT,
            **_freeze_body(ws, state.commit),
            **creation_facts(state.commit, state.dirty, created_at_utc),
        }
        record["content_sha256"] = content_sha256(record)
        validate_freeze(record)
        return write_new(record, ws.folder / FREEZE, ws.experiments, "the freeze record")


def check_freeze(ws: Workspace, commit: str) -> dict:
    """The freeze, worked out again completely: evidence, configurations, code and data.

    `commit` is the commit whose code would run; it must have the frozen source files.
    """
    record = _read(ws, FREEZE, validate_freeze)
    body = _freeze_body(ws, record["code"]["git_commit"])
    differing = sorted(k for k in body if record[k] != body[k])
    _require(not differing, f"the freeze no longer describes this project: {differing}")
    frozen = record["code"]["objects"]
    current = object_ids(ws.root, commit, SOURCE_PATHS)
    changed = [p for p in SOURCE_PATHS if current.get(p) != frozen.get(p)]
    _require(not changed, f"changed since the freeze: {changed}")
    return record


def _check_run_conditions(freeze: dict) -> None:
    _check_threads()
    current = creation_facts(None, None, None)["environment"]
    _require(current == freeze["environment"], f"the software versions differ: {current}")


# --- Opening ---------------------------------------------------------------------------------


def _reference(ws: Workspace, name: str) -> dict:
    data = (ws.folder / name).read_bytes()
    return {
        "path": ws.path(name),
        "sha256": _sha256(data),
        "content_sha256": json.loads(data)["content_sha256"],
    }


_OPENING_KEYS = CREATION_KEYS | {
    "record_format",
    "freeze",
    "seasons",
    "planned_run_ids",
    "approved_by",
    "approval",
    "statement",
}


def _is_text(value: object) -> bool:
    return isinstance(value, str) and value == value.strip() != "" and value.isprintable()


def validate_opening(record: object) -> None:
    _keys(record, _OPENING_KEYS, "opening record")
    _require(record["record_format"] == OPENING_FORMAT, "unknown record_format")
    check_creation(record, "opening")
    _require(record["content_sha256"] == content_sha256(record), "content hash does not match")
    _keys(record["freeze"], {"path", "sha256", "content_sha256", "git_commit"}, "freeze reference")
    _require(record["git_dirty"] is False, "an opening needs a clean working tree")
    _require(record["seasons"] == list(HOLDOUT_SEASONS), "not the holdout seasons")
    _require(_is_text(record["approved_by"]) and _is_text(record["approval"]), "invalid approval")
    _require(record["statement"] == STATEMENT, "not the approved statement")


def create_opening(
    ws: Workspace,
    *,
    freeze_sha256: str,
    approved_by: str,
    approval: str,
    confirmation: str,
    created_at_utc: str | None = None,
) -> Path:
    """Write the one opening record. No result is read; that needs the record to be published."""
    _require(confirmation == CONFIRMATION, f"confirm with exactly: {CONFIRMATION}")
    _require(_is_text(approved_by), "name the person who approved the opening")
    _require(_is_text(approval), "say when and how the opening was approved")
    with _attempt(ws, "open"):
        state = _check_repository(ws)
        _no_evidence(ws, _AFTER_OPENING, "the holdout was already opened")
        data = _published(ws, FREEZE, state.commit)
        _require(_sha256(data) == freeze_sha256, "this is not the approved freeze record")
        freeze = check_freeze(ws, state.commit)
        _check_run_conditions(freeze)
        record = {
            "record_format": OPENING_FORMAT,
            "freeze": {**_reference(ws, FREEZE), "git_commit": _only_commit(ws, FREEZE)},
            "seasons": list(HOLDOUT_SEASONS),
            "planned_run_ids": [f["holdout_run_id"] for f in freeze["finalists"]],
            "approved_by": approved_by,
            "approval": approval,
            "statement": STATEMENT,
            **creation_facts(state.commit, state.dirty, created_at_utc),
        }
        record["content_sha256"] = content_sha256(record)
        validate_opening(record)
        return write_new(record, ws.folder / OPENING, ws.experiments, "the opening record")


_TOKEN = object()


@dataclass(frozen=True)
class OpenedHoldout:
    """Proof that the published opening was verified. Create with `verify_opening`."""

    ws: Workspace
    state: GitState
    freeze: dict
    opening: dict
    _token: InitVar[object] = None

    def __post_init__(self, _token: object) -> None:
        if _token is not _TOKEN:
            raise TypeError("create an OpenedHoldout with verify_opening")

    def finalist(self, model_id: str) -> dict:
        for finalist in self.freeze["finalists"]:
            if finalist["model_id"] == model_id:
                return finalist
        raise RunStoreError(f"{model_id!r} is not a finalist")

    def authorise_reading(self, processed_dir: Path, seasons: tuple[str, ...]) -> None:
        """Allow the experiment reader exactly this procedure's data, and note it in the journal."""
        ws = self.ws
        _require(
            Path(processed_dir).resolve() == ws.processed.resolve() and seasons == SEASONS,
            "the opening allows only its own data folder and seasons",
        )
        _require(
            _read(ws, FREEZE, validate_freeze) == self.freeze
            and _read(ws, OPENING, validate_opening) == self.opening,
            "the freeze or opening record has changed since it was verified",
        )
        manifest = ws.processed / BY_SEASON_DIR / MANIFEST_FILE
        _require(
            sha256_file(manifest) == self.freeze["data"]["manifest_sha256"],
            "the data have changed",
        )
        _journal(ws, RESULTS_READ)

    def references(self) -> dict:
        return {"freeze": _reference(self.ws, FREEZE), "opening": _reference(self.ws, OPENING)}


def verify_opening(ws: Workspace, opening_sha256: str) -> OpenedHoldout:
    """Check the repository, the freeze and the published opening. Opens no result file."""
    state = _check_repository(ws)
    _published(ws, FREEZE, state.commit)
    data = _published(ws, OPENING, state.commit)
    _require(_sha256(data) == opening_sha256, "this is not the approved opening record")
    opening = _read(ws, OPENING, validate_opening)
    _only_commit(ws, OPENING)
    freeze = check_freeze(ws, state.commit)
    _check_run_conditions(freeze)
    expected = {**_reference(ws, FREEZE), "git_commit": _only_commit(ws, FREEZE)}
    _require(opening["freeze"] == expected, "the opening names another freeze record")
    planned = [f["holdout_run_id"] for f in freeze["finalists"]]
    _require(opening["planned_run_ids"] == planned, "the opening plans other runs")
    return OpenedHoldout(ws=ws, state=state, freeze=freeze, opening=opening, _token=_TOKEN)


def load_holdout_data(opened: OpenedHoldout) -> tuple[DevelopmentData, EvaluationScope]:
    """2010-11 to 2022-23 and the scope of both holdout seasons. Needs the verified opening."""
    if not isinstance(opened, OpenedHoldout):
        raise TypeError("holdout results need an OpenedHoldout (use verify_opening)")
    ws = opened.ws
    data = read_seasons(ws.processed, SEASONS, opened)
    scope = build_scope(data, HOLDOUT_SEASONS)
    seasons = data.matches().set_index("match_id").loc[list(scope.match_ids), "season"]
    counts = seasons.value_counts().to_dict()
    expected = dict.fromkeys(HOLDOUT_SEASONS, ws.plan.matches_per_season)
    _require(counts == expected, f"unexpected number of holdout matches: {counts}")
    return data, scope


# --- Forecasts -------------------------------------------------------------------------------

_FORECAST_KEYS = {
    "record_format",
    "run_id",
    "freeze",
    "opening",
    "manifest",
    "scope",
    "walk_forward",
    "forecasts",
    "scored",
    "content_sha256",
}


def validate_forecast_record(record: object, freeze: dict, model_id: str) -> None:
    """A finalist's forecast record, which must describe the frozen configuration."""
    _keys(record, _FORECAST_KEYS, "forecast record")
    _require(record["record_format"] == FORECAST_FORMAT, "unknown record_format")
    _require(record["content_sha256"] == content_sha256(record), "content hash does not match")
    _require(record["scored"] is False, "a forecast record has no scores")
    finalist = next(f for f in freeze["finalists"] if f["model_id"] == model_id)
    manifest = manifest_from_record(record["manifest"])
    config = {
        "data": {"result_seasons": list(SEASONS), "result_access": "includes_other_seasons"},
        "model": finalist["model_config"],
        "walk_forward": {k: PROCEDURE[k] for k in ("driver_version", "cutoff_rule", "batching")},
    }
    _require(
        record["run_id"] == manifest.run_id == finalist["holdout_run_id"]
        and manifest.model_id == model_id
        and manifest.model_version == finalist["model_version"]
        and manifest.config == config,
        "not the frozen model, version or configuration",
    )
    _require(manifest.git_dirty is False, "forecasts need a clean working tree")
    environment = {k: getattr(manifest, k) for k in freeze["environment"]}
    _require(environment == freeze["environment"], "the software versions differ")
    scope = _keys(record["scope"], {"seasons", "n_matches", "scope_sha256"}, "scope")
    n = freeze["scope"]["n_matches"]
    _require(
        scope["seasons"] == list(HOLDOUT_SEASONS) and scope["n_matches"] == n,
        "not the frozen scope",
    )
    walk_forward = _keys(
        record["walk_forward"], {"n_dates", "first_date", "last_date"}, "walk_forward"
    )
    _require(
        type(walk_forward["n_dates"]) is int
        and 1 <= walk_forward["n_dates"] <= n
        and dt.date.fromisoformat(walk_forward["first_date"])
        <= dt.date.fromisoformat(walk_forward["last_date"]),
        "invalid dates",
    )
    forecasts = _keys(record["forecasts"], {"path", "rows", "sha256", "content_sha256"}, "forecast")
    _require(
        forecasts["path"] == FORECASTS_PATH
        and forecasts["rows"] == n
        and is_hex(forecasts["sha256"], 64)
        and is_hex(forecasts["content_sha256"], 64),
        "invalid forecast identity",
    )


def _read_forecast_record(ws: Workspace, freeze: dict, model_id: str) -> dict:
    return _read(
        ws, _forecast_file(model_id), lambda r: validate_forecast_record(r, freeze, model_id)
    )


def _read_forecasts(ws: Workspace, record: dict, model_id: str) -> ForecastTable:
    """The forecast table, whose file and contents must have the recorded hashes."""
    path = ws.folder / FORECASTS_DIR / model_id / FORECASTS_PATH
    _require(path.is_file(), f"{model_id}: the forecast file is missing")
    expected = record["forecasts"]
    _require(
        sha256_file(path) == expected["sha256"],
        f"{model_id}: forecast file does not match its recorded hash",
    )
    table = validate_forecast_table(pd.read_parquet(path))
    _require(
        table.run_id == record["run_id"]
        and len(table) == expected["rows"]
        and forecast_content_sha256(table) == expected["content_sha256"],
        f"{model_id}: the forecasts do not match their record",
    )
    return table


def _check_forecasts(
    opened: OpenedHoldout,
    record: dict,
    data: DevelopmentData,
    scope: EvaluationScope,
    model_id: str,
) -> AlignedForecasts:
    """Every check that needs the fixtures, but no result: scope, coverage and exact cutoffs."""
    ws = opened.ws
    table = _read_forecasts(ws, record, model_id)
    _require(
        record["manifest"]["data_snapshot_sha256"] == data.snapshot_sha256
        and record["scope"]["scope_sha256"] == scope.scope_sha256,
        f"{model_id}: forecast from other data or for other matches",
    )
    aligned = align(table, scope, data)
    frame = aligned.frame()
    exact = [
        cutoff == day - dt.timedelta(days=1)
        for cutoff, day in zip(frame["information_cutoff_date"], frame["match_date"], strict=True)
    ]
    _require(all(exact), f"{model_id}: a cutoff is not the day before the match")
    dates = sorted(set(frame["match_date"]))
    walk_forward = {
        "n_dates": len(dates),
        "first_date": dates[0].isoformat(),
        "last_date": dates[-1].isoformat(),
    }
    _require(record["walk_forward"] == walk_forward, f"{model_id}: other forecast dates")
    return aligned


def _check_references(opened: OpenedHoldout, record: dict, model_id: str) -> None:
    references = opened.references()
    _require(
        {k: record[k] for k in references} == references,
        f"{model_id}: forecast under another freeze or opening",
    )
    commit = record["manifest"]["git_commit"]
    code = object_ids(opened.ws.root, commit, SOURCE_PATHS)
    _require(code == opened.freeze["code"]["objects"], f"{model_id}: forecast with other code")


def _write_forecasts(
    opened: OpenedHoldout,
    model_id: str,
    data: DevelopmentData,
    scope: EvaluationScope,
    created_at_utc: str | None,
) -> str:
    """Forecast one finalist and save it in one step, or restore its lost file."""
    ws, finalist = opened.ws, opened.finalist(model_id)
    final = ws.folder / FORECASTS_DIR / model_id
    old = _read_forecast_record(ws, opened.freeze, model_id) if final.exists() else None
    if old is not None:
        _check_references(opened, old, model_id)
        if (final / FORECASTS_PATH).exists():
            _check_forecasts(opened, old, data, scope, model_id)
            return "already complete"
    model = create_model(model_id, finalist["model_config"])
    run_id = finalist["holdout_run_id"]
    table, dates = forecast_by_date(model, data, scope, run_id)
    tmp = ws.experiments / f"{TMP_PREFIX}{HOLDOUT_DIR}-{model_id}-{uuid.uuid4().hex}"
    try:
        (tmp / LOCAL).mkdir(parents=True)
        table.frame().to_parquet(tmp / FORECASTS_PATH, index=False)
        identity = {
            "path": FORECASTS_PATH,
            "rows": len(table),
            "sha256": sha256_file(tmp / FORECASTS_PATH),
            "content_sha256": forecast_content_sha256(table),
        }
        if old is not None:
            _require(
                identity == old["forecasts"],
                f"{model_id}: the new forecasts differ from the recorded ones; nothing was "
                "changed, and the procedure ends here (D-060)",
            )
            (final / LOCAL).mkdir(exist_ok=True)
            os.rename(tmp / FORECASTS_PATH, final / FORECASTS_PATH)
            return "file restored, identical to the record"
        manifest = RunManifest.create(
            run_id=run_id,
            model_id=model_id,
            model_version=model.model_version,
            config=run_configuration(model, data),
            data_snapshot_sha256=data.snapshot_sha256,
            git_commit=opened.state.commit,
            git_dirty=opened.state.dirty,
            created_at_utc=created_at_utc,
        )
        record = {
            "record_format": FORECAST_FORMAT,
            "run_id": run_id,
            **opened.references(),
            "manifest": manifest.to_dict(),
            "scope": {
                "seasons": list(scope.seasons),
                "n_matches": len(scope.match_ids),
                "scope_sha256": scope.scope_sha256,
            },
            "walk_forward": {
                "n_dates": len(dates),
                "first_date": dates[0].isoformat(),
                "last_date": dates[-1].isoformat(),
            },
            "forecasts": identity,
            "scored": False,
        }
        record["content_sha256"] = content_sha256(record)
        validate_forecast_record(record, opened.freeze, model_id)
        write_new(record, tmp / FORECAST_RECORD, tmp, "the forecast record")
        final.parent.mkdir(parents=True, exist_ok=True)
        _require(not final.exists(), f"{model_id}: already forecast")
        os.rename(tmp, final)
        return "forecast"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def forecast_holdout(
    ws: Workspace, opening_sha256: str, *, created_at_utc: str | None = None
) -> dict[str, str]:
    """Forecast every finalist that has no forecasts yet, in the frozen order. Scores nothing.

    Returns what was done for each finalist. Complete forecasts are checked and left alone.
    """
    with _attempt(ws, "forecast"):
        opened = verify_opening(ws, opening_sha256)
        _require_not_scored(ws)
        data, scope = load_holdout_data(opened)
        done = {}
        for model_id in (f["model_id"] for f in opened.freeze["finalists"]):
            _journal(ws, "finalist started", model_id=model_id)
            done[model_id] = _write_forecasts(opened, model_id, data, scope, created_at_utc)
            _journal(ws, "finalist finished", model_id=model_id, outcome=done[model_id])
        return done


# --- Scoring ---------------------------------------------------------------------------------


def choose(log_losses: Sequence[tuple[str, float]]) -> dict:
    """The frozen rule, for (model id, mean log loss) pairs in tie-breaking order."""
    _require(
        bool(log_losses) and all(type(v) is float and v >= 0 for _, v in log_losses),
        "log losses must be numbers of at least 0",
    )
    finite = [(m, v) for m, v in log_losses if v != math.inf]
    if not finite:
        return {"status": "no_model_chosen", "model_id": None, "tied_model_ids": []}
    lowest = min(v for _, v in finite)
    tied = [m for m, v in finite if v == lowest]
    return {
        "status": "chosen",
        "model_id": tied[0],
        "tied_model_ids": tied if len(tied) > 1 else [],
    }


def _published_forecasts(opened: OpenedHoldout) -> dict[str, dict]:
    """All three forecast records, published once and unchanged, with their exact files."""
    ws, freeze = opened.ws, opened.freeze
    model_ids = [f["model_id"] for f in freeze["finalists"]]
    records = {}
    for model_id in model_ids:
        records[model_id] = _read_forecast_record(ws, freeze, model_id)
        _published(ws, _forecast_file(model_id), opened.state.commit)
        _only_commit(ws, _forecast_file(model_id))
        _check_references(opened, records[model_id], model_id)
        _read_forecasts(ws, records[model_id], model_id)
    return records


def _record_hashes(ws: Workspace, model_ids: Iterable[str]) -> dict[str, str]:
    return {m: sha256_file(ws.folder / _forecast_file(m)) for m in model_ids}


def _result_body(opened: OpenedHoldout, records: dict[str, dict]) -> dict:
    """The remaining checks on all finalists first; only then the scores, all together."""
    ws, model_ids = opened.ws, list(records)
    data, scope = load_holdout_data(opened)
    aligned = {m: _check_forecasts(opened, records[m], data, scope, m) for m in model_ids}
    results = {
        m: evaluate(aligned[m], data, manifest=manifest_from_record(records[m]["manifest"]))
        for m in model_ids
    }
    return {
        **opened.references(),
        "forecast_records": _record_hashes(ws, model_ids),
        "evaluations": {m: results[m].to_record() for m in model_ids},
        "choice": choose([(m, float(results[m].overall["log_loss"])) for m in model_ids]),
        "differences": [
            {
                "first": a,
                "second": b,
                "metrics": {c.metric: c.to_dict() for c in compare(results[a], results[b]).metrics},
            }
            for a, b in itertools.combinations(model_ids, 2)
        ],
        "rule": dict(RULE),
        "meaning": MEANING,
    }


_RESULT_BODY = {
    "freeze",
    "opening",
    "forecast_records",
    "evaluations",
    "choice",
    "differences",
    "rule",
    "meaning",
}


def _loss(summary: dict) -> float:
    return math.inf if summary["log_loss"] == "+inf" else float(summary["log_loss"])


def validate_result(record: object, freeze: dict) -> None:
    """Structure, and everything that follows from the stored scores alone."""
    _keys(record, _RESULT_BODY | CREATION_KEYS | {"record_format"}, "result record")
    _require(record["record_format"] == RESULT_FORMAT, "unknown record_format")
    check_creation(record, "result")
    _require(record["content_sha256"] == content_sha256(record), "content hash does not match")
    _require(record["rule"] == RULE and record["meaning"] == MEANING, "not the approved rule")
    model_ids = [f["model_id"] for f in freeze["finalists"]]
    evaluations = _keys(record["evaluations"], set(model_ids), "evaluations")
    n = freeze["scope"]["matches_per_season"]
    for finalist in freeze["finalists"]:
        name = finalist["model_id"]
        evaluation = evaluations[name]
        by_season = evaluation["by_season"]
        _require(evaluation["run_id"] == finalist["holdout_run_id"], f"{name}: another run")
        _require(
            sorted(by_season) == list(HOLDOUT_SEASONS)
            and all(s["n"] == n for s in by_season.values())
            and evaluation["overall"]["n"] == n * len(HOLDOUT_SEASONS),
            f"{name}: not both complete holdout seasons",
        )
        for metric in ("log_loss", "rps", "brier", "accuracy"):
            values = [s[metric] for s in (evaluation["overall"], *by_season.values())]
            overall, *seasons = [math.inf if v == "+inf" else v for v in values]
            mean = sum(seasons) / len(seasons)
            _require(
                overall == mean or abs(overall - mean) <= 1e-12,
                f"{name}: {metric} is not the mean of the seasons",
            )
    losses = [(m, _loss(evaluations[m]["overall"])) for m in model_ids]
    _require(record["choice"] == choose(losses), "the choice does not follow the rule")
    pairs = [(d["first"], d["second"]) for d in record["differences"]]
    _require(pairs == list(itertools.combinations(model_ids, 2)), "not all pairs, in order")
    for difference in record["differences"]:
        first, second = (evaluations[difference[k]]["overall"] for k in ("first", "second"))
        for metric, value in difference["metrics"].items():
            if value["status"] == "not_comparable":
                _require("+inf" in (first[metric], second[metric]), "invalid status")
                continue
            _require(
                abs(value["mean_difference"] - (first[metric] - second[metric])) <= 1e-12,
                f"{difference['first']} - {difference['second']}: {metric} does not agree",
            )


def scoring_state(folder: Path) -> str:
    """Where scoring stands, from the files and the journal in the holdout folder.

    - `not started`: no attempt.
    - `interrupted`: an attempt ended before its result was ready. Scoring may run again.
    - `result ready`: the complete result exists but was not yet moved to `result.json`. Only this
      result may be completed; nothing is scored again.
    - `scored`: `result.json` exists.
    - `evidence missing`: scoring was completed and its result is gone or was changed. Nothing may
      be scored again. The owner decides; the exact original file may be restored.
    """
    events = _events(folder)
    ready = [entry.get("sha256") for entry in events if entry.get("event") == RESULT_READY]
    result, prepared = folder / RESULT, folder / LOCAL / PREPARED
    if result.is_file():
        intact = not ready or ready == [sha256_file(result)]
        return "scored" if intact else "evidence missing"
    if ready or any(entry.get("event") == "score: finished" for entry in events):
        kept = prepared.is_file() and ready == [sha256_file(prepared)]
        return "result ready" if kept else "evidence missing"
    started = any(entry.get("event") == "score: started" for entry in events)
    return "interrupted" if started else "not started"


_STOPPED = {
    "scored": "the holdout is already scored; publish the result, then use recheck",
    "result ready": "the holdout is already scored; run score to complete the saved result",
    "evidence missing": "scoring was already completed, but its original result is missing or "
    "changed; nothing is scored again, and the owner decides (D-070)",
}


def _require_not_scored(ws: Workspace, *, may_complete: bool = False) -> str:
    """The scoring state, which must allow the command. The Git history is asked first."""
    committed = commits_touching(ws.root, ws.path(RESULT))
    exists = (ws.folder / RESULT).exists()
    _require(exists or not committed, f"{_STOPPED['evidence missing']}: {RESULT} is in the history")
    state = scoring_state(ws.folder)
    allowed = state not in _STOPPED or (may_complete and state == "result ready")
    _require(allowed, _STOPPED.get(state, ""))
    return state


def _validate_result_of(opened: OpenedHoldout, record: object) -> None:
    """A result of exactly this freeze, this opening and these forecast records."""
    validate_result(record, opened.freeze)
    expected = {
        **opened.references(),
        "forecast_records": _record_hashes(opened.ws, record["evaluations"]),
    }
    _require({k: record[k] for k in expected} == expected, "result of other records")


def score_holdout(ws: Workspace, opening_sha256: str, *, created_at_utc: str | None = None) -> Path:
    """Score all finalists together, once, and record the choice.

    The complete result is saved first, then its hash enters the journal, and only then does it
    become `result.json`. So an interruption never leaves a visible result that the journal does not know,
    and a result that the journal knows is never calculated a second time.
    """
    prepared = ws.folder / LOCAL / PREPARED

    def read_prepared() -> dict:
        return read_canonical(prepared, PREPARED, lambda r: _validate_result_of(opened, r))

    with _attempt(ws, "score"):
        opened = verify_opening(ws, opening_sha256)
        state = _require_not_scored(ws, may_complete=True)
        records = _published_forecasts(opened)
        _require(
            any(entry.get("event") == "forecast: finished" for entry in _events(ws.folder)),
            "the journal has no finished forecast run, so an earlier scoring cannot be ruled out; "
            "run forecast, which checks the stored forecasts",
        )
        if state != "result ready":
            body = _result_body(opened, records)
            if prepared.exists():  # from an attempt that died before its journal entry
                earlier = read_prepared()
                _require(
                    {k: earlier[k] for k in body} == body,
                    "an interrupted attempt had other scores; the owner decides",
                )
                prepared.unlink()
            record = {
                "record_format": RESULT_FORMAT,
                **body,
                **creation_facts(opened.state.commit, opened.state.dirty, created_at_utc),
            }
            record["content_sha256"] = content_sha256(record)
            _validate_result_of(opened, record)
            write_new(record, prepared, ws.experiments, "the prepared result")
            with prepared.open("rb+") as handle:
                os.fsync(handle.fileno())
            _journal(ws, RESULT_READY, sha256=sha256_file(prepared))
        read_prepared()
        final = ws.folder / RESULT
        _require(not final.exists(), _STOPPED["scored"])
        os.rename(prepared, final)
        return final


def recheck_holdout(ws: Workspace, opening_sha256: str) -> dict:
    """Forecast and score everything again and compare with the published result.

    Only a result that is on the remote's `main`, unchanged and committed exactly once, can be
    rechecked. Recalculated scores are compared, and never stored or returned.
    """
    with _attempt(ws, "recheck"):
        opened = verify_opening(ws, opening_sha256)
        _published(ws, RESULT, opened.state.commit)
        _only_commit(ws, RESULT)
        _require(scoring_state(ws.folder) == "scored", _STOPPED["evidence missing"])
        stored = _read(ws, RESULT, lambda r: _validate_result_of(opened, r))
        body = _result_body(opened, _published_forecasts(opened))
        differing = sorted(k for k in body if stored[k] != body[k])
        _require(not differing, f"recalculated values differ: {differing}")
        data, scope = load_holdout_data(opened)
        for finalist in opened.freeze["finalists"]:
            name = finalist["model_id"]
            model = create_model(name, finalist["model_config"])
            table, _ = forecast_by_date(model, data, scope, finalist["holdout_run_id"])
            record = _read_forecast_record(ws, opened.freeze, name)
            _require(
                forecast_content_sha256(table) == record["forecasts"]["content_sha256"],
                f"{name}: the model does not reproduce the stored forecasts",
            )
        return stored


# --- Verification without data ---------------------------------------------------------------


def verify_holdout(experiments_dir: Path) -> VerifyReport:
    """Check the holdout records against each other and the stored runs. Reads no match data."""
    report = VerifyReport()
    ws = Workspace(root=experiments_dir.resolve().parent)
    folder = experiments_dir / HOLDOUT_DIR
    if not folder.is_dir():
        return report
    if ws.experiments != experiments_dir.resolve():
        report.errors.append(f"{HOLDOUT_DIR}: the store must be a folder named 'experiments'")
        return report

    def check(name: str, action: Callable[[], object]) -> object:
        try:
            return action()
        except RunStoreError as exc:
            report.errors.append(f"{HOLDOUT_DIR}: {exc}")
        except Exception as exc:  # noqa: BLE001 - verify reports problems instead of raising
            report.errors.append(f"{HOLDOUT_DIR}: {name}: {type(exc).__name__}: {exc}")
        return None

    def read(name: str, validate: Callable[[object], None]) -> dict:
        return read_canonical(folder / name, name, validate)

    def exists(name: str) -> bool:
        return (folder / name).exists()

    for entry in sorted(folder.iterdir()):
        if entry.name not in {FREEZE, OPENING, FORECASTS_DIR, RESULT, LOCAL}:
            report.errors.append(f"{HOLDOUT_DIR}: unexpected entry {entry.name}")
    if not exists(FREEZE):
        if any(exists(name) for name in _AFTER_OPENING):
            report.errors.append(f"{HOLDOUT_DIR}: records without a freeze record")
        return report
    freeze = check(FREEZE, lambda: read(FREEZE, validate_freeze))
    if freeze is None:
        return report

    def evidence() -> None:
        for finalist in freeze["finalists"]:
            selection, run = finalist["selection"], finalist["validation_run"]
            path = experiments_dir / SELECTIONS_DIR / f"{selection['selection_id']}.json"
            _require(
                path.is_file()
                and sha256_file(path) == selection["file_sha256"]
                and sha256_file(experiments_dir / run["run_id"] / RECORD_FILE)
                == run["record_sha256"],
                f"{finalist['model_id']}: the evidence behind the freeze has changed",
            )

    check("evidence", evidence)
    if not exists(OPENING):
        if exists(FORECASTS_DIR) or exists(RESULT):
            report.errors.append(f"{HOLDOUT_DIR}: forecasts or scores without an opening record")
        return report
    opening = check(OPENING, lambda: read(OPENING, validate_opening))
    if opening is None:
        return report
    named = {k: v for k, v in opening["freeze"].items() if k != "git_commit"}
    if named != _reference(ws, FREEZE):
        report.errors.append(f"{HOLDOUT_DIR}: the opening names another freeze record")
    references = {"freeze": _reference(ws, FREEZE), "opening": _reference(ws, OPENING)}
    model_ids = [f["model_id"] for f in freeze["finalists"]]
    found = sorted(p.name for p in (folder / FORECASTS_DIR).glob("*"))
    for name in set(found) - set(model_ids):
        report.errors.append(f"{HOLDOUT_DIR}: forecasts of {name!r}, which is not a finalist")

    def forecast(model_id: str) -> dict:
        record = read(
            _forecast_file(model_id), lambda r: validate_forecast_record(r, freeze, model_id)
        )
        _require({k: record[k] for k in references} == references, f"{model_id}: other references")
        if (folder / FORECASTS_DIR / model_id / FORECASTS_PATH).is_file():
            _read_forecasts(ws, record, model_id)
        else:
            report.warnings.append(
                f"{HOLDOUT_DIR}: {model_id}: forecast file not available locally"
            )
        return record

    records = {m: check(m, lambda m=m: forecast(m)) for m in model_ids if m in found}
    state = scoring_state(folder)
    if state == "evidence missing":
        report.errors.append(f"{HOLDOUT_DIR}: {_STOPPED[state]}")
    elif state == "result ready":
        report.warnings.append(f"{HOLDOUT_DIR}: {_STOPPED[state]}")
    if exists(RESULT):

        def result() -> None:
            record = read(RESULT, lambda r: validate_result(r, freeze))
            _require({k: record[k] for k in references} == references, "result: other references")
            _require(set(records) == set(model_ids), "scores without all forecast records")
            for m in model_ids:
                _require(
                    record["forecast_records"].get(m) == sha256_file(folder / _forecast_file(m))
                    and records[m] is not None
                    and record["evaluations"][m]["manifest"] == records[m]["manifest"]
                    and record["evaluations"][m]["scope"] == records[m]["scope"],
                    f"{m}: scores of other forecasts",
                )

        check(RESULT, result)
    return report


def holdout_stage(experiments_dir: Path) -> str:
    """Where the procedure stands, from the files and the journal alone."""
    folder = experiments_dir / HOLDOUT_DIR
    state = scoring_state(folder)
    if state in _STOPPED:
        return {"scored": "scored"}.get(state, f"scoring completed; {state}")
    if (folder / OPENING).exists():
        done = len(list((folder / FORECASTS_DIR).glob(f"*/{FORECAST_RECORD}")))
        return f"opened; {done} of 3 finalists forecast; scoring {state}"
    return "frozen, not opened" if (folder / FREEZE).exists() else "closed; no freeze record"


# --- Report ----------------------------------------------------------------------------------


def holdout_report(experiments_dir: Path) -> str:
    """The result as Markdown: both seasons and all pairs, whatever the outcome."""
    report = verify_holdout(experiments_dir)
    _require(report.ok, f"the holdout records do not verify: {report.errors[:3]}")
    folder = experiments_dir / HOLDOUT_DIR
    _require((folder / RESULT).is_file(), f"no result yet: {holdout_stage(experiments_dir)}")
    record = json.loads((folder / RESULT).read_bytes())
    choice = record["choice"]
    if choice["model_id"] is None:
        headline = "No model was chosen: every finalist has an infinite log loss."
    else:
        headline = f"Chosen by the frozen rule: `{choice['model_id']}`."
        if choice["tied_model_ids"]:
            headline += f" Exact tie between {', '.join(choice['tied_model_ids'])}."
    metrics = ("log_loss", "rps", "brier", "accuracy")

    def number(value: object, sign: str = "") -> str:
        return value if isinstance(value, str) else f"{value:{sign}.6f}"

    lines = [
        "# Selection holdout",
        "",
        headline,
        "",
        record["meaning"],
        "",
        "| Model | Season | Matches | Log loss | RPS | Brier | Accuracy |",
        "|---|---|---|---|---|---|---|",
    ]
    freeze = json.loads((folder / FREEZE).read_bytes())
    for model_id in (f["model_id"] for f in freeze["finalists"]):
        evaluation = record["evaluations"][model_id]
        for season, s in [
            *sorted(evaluation["by_season"].items()),
            ("both", evaluation["overall"]),
        ]:
            values = " | ".join(number(s[m]) for m in metrics)
            lines.append(f"| {model_id} | {season} | {s['n']} | {values} |")
    lines += [
        "",
        "Differences, first minus second. Description only.",
        "",
        "| First | Second | Period | Log loss | RPS | Brier | Accuracy |",
        "|---|---|---|---|---|---|---|",
    ]
    for d in record["differences"]:
        for period in (*HOLDOUT_SEASONS, "both"):
            cells = []
            for m in metrics:
                value = d["metrics"][m]
                if value["status"] == "not_comparable":
                    cells.append("not comparable")
                else:
                    found = value["by_season"].get(period, value["mean_difference"])
                    cells.append(number(found, "+"))
            lines.append(f"| {d['first']} | {d['second']} | {period} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"
