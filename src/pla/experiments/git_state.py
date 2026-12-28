"""The git commit and dirty state recorded with each run (decision D-035).

Changes under `experiments/` are ignored when deciding whether the working tree is dirty:
saving a run record would otherwise make every later run look dirty. Only source changes count.

Git output is read as bytes. Paths that are not valid UTF-8 are decoded with backslash escapes
(for example `\\xff`), so they are still detected and can be printed safely.
"""

from __future__ import annotations

import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

IGNORED_PREFIXES: tuple[str, ...] = ("experiments/",)


class GitStateError(RuntimeError):
    """The git state could not be read (git missing, or not a repository)."""


@dataclass(frozen=True)
class GitState:
    commit: str
    dirty: bool
    changed_paths: tuple[str, ...]


def _decode(raw: bytes) -> str:
    return raw.decode("utf-8", errors="backslashreplace")


def _git(repo_root: Path, *args: str) -> bytes:
    try:
        completed = subprocess.run(["git", *args], cwd=repo_root, capture_output=True, check=False)
    except OSError as exc:
        raise GitStateError(f"cannot run git ({exc})") from None
    if completed.returncode != 0:
        message = _decode(completed.stderr).strip()
        raise GitStateError(f"git {' '.join(args)} failed: {message}")
    return completed.stdout


def changed_source_paths(status: bytes) -> tuple[str, ...]:
    """Paths from `git status --porcelain -z` output, excluding `experiments/`, sorted.

    Each entry is `XY path`; renames and copies are followed by an extra entry with the
    original path, which is skipped (the new path is reported).
    """
    entries = status.split(b"\0")
    changed = []
    i = 0
    while i < len(entries):
        entry = entries[i]
        i += 1
        if not entry:
            continue
        code, path = entry[:2], _decode(entry[3:])
        if b"R" in code or b"C" in code:
            i += 1
        if not path.startswith(IGNORED_PREFIXES):
            changed.append(path)
    return tuple(sorted(changed))


def remote_main(repo_root: Path) -> str:
    """The commit of `main` on `origin`, asked from the remote itself, not from a local copy."""
    lines = _decode(_git(repo_root, "ls-remote", "origin", "refs/heads/main")).split()
    if len(lines) != 2:
        raise GitStateError("the remote has no branch 'main'")
    return lines[0]


def is_shallow(repo_root: Path) -> bool:
    return _decode(_git(repo_root, "rev-parse", "--is-shallow-repository")).strip() != "false"


def object_ids(repo_root: Path, commit: str, paths: Iterable[str]) -> dict[str, str]:
    """The Git object ids of these files or folders at a commit. Paths it lacks are left out."""
    wanted, found = tuple(paths), {}
    for entry in _git(repo_root, "ls-tree", "-z", commit, "--", *wanted).split(b"\0"):
        head, _, name = entry.partition(b"\t")
        if _decode(name) in wanted:
            found[_decode(name)] = _decode(head).split()[2]
    return found


def file_at(repo_root: Path, commit: str, path: str) -> bytes | None:
    """A file's bytes as committed, or None if the commit does not have it."""
    found = object_ids(repo_root, commit, [path]).get(path)
    return None if found is None else _git(repo_root, "cat-file", "blob", found)


def commits_touching(repo_root: Path, path: str) -> tuple[str, ...]:
    """Every commit on any local or remote-tracking branch that added, changed or deleted `path`."""
    return tuple(
        _decode(
            _git(repo_root, "log", "--all", "--full-history", "--format=%H", "--", path)
        ).split()
    )


def hidden_changes(repo_root: Path) -> tuple[str, ...]:
    """Tracked files whose changes `git status` was told not to show."""
    entries = _git(repo_root, "ls-files", "-v", "-z").split(b"\0")
    return tuple(sorted(_decode(e[2:]) for e in entries if e and e[:1] != b"H"))


def changed_records(repo_root: Path) -> tuple[tuple[str, str], ...]:
    """(status, path) of every uncommitted change under `experiments/`, which the dirty state
    leaves out."""
    status = _git(
        repo_root,
        "status",
        "--porcelain",
        "-z",
        "--no-renames",
        "--untracked-files=all",
        "--",
        *IGNORED_PREFIXES,
    )
    return tuple((_decode(e[:2]), _decode(e[3:])) for e in status.split(b"\0") if e)


def read_git_state(repo_root: Path) -> GitState:
    """HEAD commit, and whether tracked or untracked files outside experiments/ have changed."""
    commit = _decode(_git(repo_root, "rev-parse", "HEAD")).strip()
    changed = changed_source_paths(
        _git(repo_root, "status", "--porcelain", "-z", "--untracked-files=all")
    )
    return GitState(commit=commit, dirty=bool(changed), changed_paths=changed)
