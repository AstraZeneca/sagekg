"""Checkout location and revision, shared across the engine.

  * `repo_root()` — the directory that holds `ekg/`. Used by code that reads engine
    source rather than importing it (`ekg/adapt/verify.py` scans the store DDL and
    `profile_version=` write sites).
  * `git_sha()` — the short commit, optionally marked `-dirty`. Run rows (`runs.git_sha`)
    and profile-assay artefacts stamp it, because cue libraries, scan windows and scoring
    constants live in engine source: a measurement is only interpretable against the
    revision that produced it.

Lives in `core/` so stages that do not otherwise depend on each other share one answer.
Read-only and never fatal: `git` may be absent (a wheel, a tarball, a container without
`.git`), in which case callers get the default. The sha is stamped, never enforced.
"""

from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path


def repo_root() -> Path:
    """The checkout root — this file is `ekg/core/provenance.py`, so parents[2] holds `ekg/`.

    Derived from the file's own location, so it works in a workspace, a container and a
    wheel (where it points at site-packages and source-reading callers find nothing).
    """
    return Path(__file__).resolve().parents[2]


@lru_cache(maxsize=None)
def git_sha(*, mark_dirty: bool = False, default: str | None = None) -> str | None:
    """Short git sha of this checkout, `default` when git cannot answer.

    `mark_dirty=True` appends `-dirty` when the working tree has uncommitted changes, at the
    cost of a second `git status --porcelain`. Use it when stamping a measurement, since
    output from edited source is not reproducible from the sha alone.

    Cached for the process so a run reports one revision for all of its output.
    """
    root = str(repo_root())
    try:
        out = subprocess.run(
            ["git", "-C", root, "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        sha = out.stdout.strip() if out.returncode == 0 else ""
        if not sha:
            return default
        if not mark_dirty:
            return sha
        dirty = subprocess.run(
            ["git", "-C", root, "status", "--porcelain"],
            capture_output=True, text=True, timeout=20, check=False,
        ).stdout.strip()
        return f"{sha}-dirty" if dirty else sha
    except Exception:  # noqa: BLE001 — provenance metadata, never the reason a run fails
        return default
