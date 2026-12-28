"""A complete invented project for the holdout tests: its own Git repository, its own remote, a
small invented league, 72 invented grid runs, three selections and a plan. Nothing here touches
this project's repository, records or data.

Only the three chosen configurations are run with their real models. The other 69 grid runs get a
fixed bad forecast, because the tests need complete selections, not realistic ones.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
from stage_c_helpers import file_hashes, load_json, run_model, write_small_processed

from pla import paths
from pla.evaluation import walk_forward
from pla.evaluation.forecasts import validate_forecast_table
from pla.experiments import holdout as h
from pla.experiments import load_validation_data, write_run
from pla.experiments.records import sha256
from pla.experiments.selections import FAMILIES, build_selection, write_selection
from pla.experiments.store import FORECASTS_PATH, RECORD_FILE, RunStoreError

WHEN = "2026-12-28T00:00:00+00:00"
APPROVAL = {"approved_by": "Invented Owner", "approval": "2026-12-28, in an invented review"}
MODEL_IDS = ("elo", "poisson", "dixon-coles-2s")
MATCHES = 12  # per season in the small league


def git(root: Path, *args: str) -> str:
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid"]
    done = subprocess.run(
        ["git", *identity, *args], cwd=root, capture_output=True, encoding="utf-8", check=False
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def publish(root: Path, message: str = "records") -> str:
    """Commit everything that is not ignored and push it to the invented remote."""
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", message)
    git(root, "push", "-q", "origin", "main")
    return git(root, "rev-parse", "HEAD")


def copy_source(root: Path) -> None:
    """This project's source files, as they are now, in a new repository with its own remote."""
    root.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.egg-info")
    shutil.copytree(paths.REPO_ROOT / "src", root / "src", ignore=ignore)
    for name in ("pyproject.toml", "uv.lock", ".gitignore", ".gitattributes"):
        shutil.copy(paths.REPO_ROOT / name, root / name)
    git(root.parent, "init", "-q", "--bare", "-b", "main", "origin.git")
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "core.autocrlf", "false")
    git(root, "remote", "add", "origin", "../origin.git")
    publish(root, "invented source")


@contextmanager
def fixed_forecasts(made: list):
    """Every run gets the same bad forecast, made once, so its configuration is never chosen."""
    real = walk_forward.forecast_by_date

    def forecast(model, data, scope, run_id):
        if not made:
            constant = SimpleNamespace(
                model_id="constant",
                predict=lambda _, targets: np.tile([0.005, 0.99, 0.005], (len(targets), 1)),
            )
            made.append(real(constant, data, scope, run_id))
        table, dates = made[0]
        return validate_forecast_table(table.frame().assign(run_id=run_id)), dates

    with mock.patch.object(walk_forward, "forecast_by_date", forecast):
        yield


def make_plan(root: Path, chosen: dict[str, str], per_season: int) -> h.HoldoutPlan:
    """The plan that belongs to an invented project's selections and runs."""
    finalists = []
    for finalist in h.PLAN.finalists:
        run_id = chosen[finalist.model_id]
        path = root / "experiments" / "selections" / f"{finalist.selection_id}.json"
        finalists.append(
            replace(
                finalist,
                selection_sha256=load_json(path)["content_sha256"],
                run_id=run_id,
                record_sha256=sha256((root / "experiments" / run_id / RECORD_FILE).read_bytes()),
            )
        )
    return h.HoldoutPlan(tuple(finalists), per_season)


def build_project(root: Path) -> h.Workspace:
    copy_source(root)
    facts = {"git_commit": git(root, "rev-parse", "HEAD"), "git_dirty": False}
    data = load_validation_data(write_small_processed(root / "data" / "processed"))
    store, chosen, made = root / "experiments", {}, []
    for finalist in h.PLAN.finalists:
        family, ids = FAMILIES[finalist.model_id], []
        for i, parameters in enumerate(family.approved_grid()):
            run_id = f"{finalist.model_id}-{i:02d}"
            is_chosen = parameters.to_dict() == finalist.parameters
            if is_chosen:
                chosen[finalist.model_id] = run_id
            with nullcontext() if is_chosen else fixed_forecasts(made):
                run = run_model(data, family.fixed(parameters), run_id, **facts)
            write_run(run, store)
            ids.append(run_id)
        record = build_selection(
            store, finalist.selection_id, ids, data, model_id=finalist.model_id, **facts
        )
        write_selection(record, store)
    publish(root, "invented evidence")
    for repository in (root, root.parent / "origin.git"):  # fewer files for every test to copy
        git(repository, "gc", "-q", "--prune=now")
    return h.Workspace(root, make_plan(root, chosen, MATCHES))


@dataclass
class Project:
    """One test's own copy of the invented project, with shortcuts for the published steps."""

    ws: h.Workspace

    @property
    def root(self) -> Path:
        return self.ws.root

    def file(self, name: str) -> Path:
        return self.ws.folder / name

    def hash(self, name: str) -> str:
        return sha256(self.file(name).read_bytes())

    def publish(self) -> str:
        return publish(self.root)

    def freeze(self) -> None:
        h.create_freeze(self.ws, WHEN)
        self.publish()

    def open_unpublished(self, **changes) -> None:
        frozen = self.file(h.FREEZE)
        arguments = {
            "freeze_sha256": self.hash(h.FREEZE) if frozen.exists() else "0" * 64,
            "confirmation": h.CONFIRMATION,
            "created_at_utc": WHEN,
            **APPROVAL,
        }
        h.create_opening(self.ws, **(arguments | changes))

    def open(self) -> None:
        self.freeze()
        self.open_unpublished()
        self.publish()

    def verified(self) -> h.OpenedHoldout:
        return h.verify_opening(self.ws, self.hash(h.OPENING))

    def forecast(self) -> dict[str, str]:
        return h.forecast_holdout(self.ws, self.hash(h.OPENING), created_at_utc=WHEN)

    def score(self) -> Path:
        return h.score_holdout(self.ws, self.hash(h.OPENING), created_at_utc=WHEN)

    def record_path(self, model_id: str) -> Path:
        return self.ws.folder / h.FORECASTS_DIR / model_id / h.FORECAST_RECORD

    def table_path(self, model_id: str) -> Path:
        return self.ws.folder / h.FORECASTS_DIR / model_id / FORECASTS_PATH

    def journal(self) -> str:
        return (self.ws.folder / h.LOCAL / "journal.jsonl").read_text("utf-8")

    def evidence(self) -> dict[str, str]:
        """Every stored file except the holdout's own journal and lock."""
        return {
            name: digest
            for name, digest in file_hashes(self.ws.experiments).items()
            if not name.startswith(f"{h.HOLDOUT_DIR}/{h.LOCAL}/")
        }


def copy_project(source: Path, plan: h.HoldoutPlan, target: Path) -> Project:
    """A copy of the project and its remote (`source` is the folder that holds both)."""
    shutil.copytree(source, target)
    return Project(h.Workspace(target / "project", plan))


def refuses(action, message: str, error: type[Exception] = RunStoreError) -> None:
    with pytest.raises(error, match=message):
        action()


def set_threads(monkeypatch) -> None:
    monkeypatch.setitem(os.environ, *h.THREADS)
