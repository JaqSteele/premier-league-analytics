"""The git commit and dirty state recorded with each run (decision D-035).

Changes under `experiments/` are ignored when deciding whether the working tree is dirty:
saving a run record would otherwise make every later run look dirty. Only source changes count.

Git output is read as bytes. Paths that are not valid UTF-8 are decoded with backslash escapes
(for example `\\xff`), so they are still detected and can be printed safely.
"""

from __future__ import annotations

import subprocess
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


def read_git_state(repo_root: Path) -> GitState:
    """HEAD commit, and whether tracked or untracked files outside experiments/ have changed."""
    commit = _decode(_git(repo_root, "rev-parse", "HEAD")).strip()
    changed = changed_source_paths(
        _git(repo_root, "status", "--porcelain", "-z", "--untracked-files=all")
    )
    return GitState(commit=commit, dirty=bool(changed), changed_paths=changed)
