"""Profile registry: profiles are reusable across projects.

A profile is domain graph vocabulary and is shared; a project binds exactly one profile.

The built-in shelf is JSON data in an explicit name -> path table (`_SEEDS`), not a directory
scan, so:

- nothing is read from the filesystem at import time,
- one malformed file breaks only the profile that names it, not every `ekg` command, and
- a name is bound only because a row says so.

A measured profile is bound by path instead, through `EKG_PROJECT_<NAME>_PROFILE`
(`orchestrate/project.py`). `_SEEDS` is keyed by name alone, so two editions of one measured
profile would collide here; the path binding avoids that. Adding a profile to the shelf means
copying its file in and adding a row.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..core import DomainProfile

_HERE = Path(__file__).resolve().parent

#: The built-in shelf: name -> the file that defines it.
_SEEDS: dict[str, Path] = {
    "drug_regulatory_review": _HERE / "drug_regulatory_review.json",
}

#: Parsed profiles, keyed by name. Populated lazily by `get_profile`, so an `import ekg.profiles`
#: still reads nothing off disk and a broken file is a local failure.
_LOADED: dict[str, DomainProfile] = {}


def load_profile(path: Path | str) -> DomainProfile:
    """Read one profile from a JSON file. Errors name the path, not a bare profile name."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"profile file not readable: {p}: {exc}") from exc
    try:
        return DomainProfile.model_validate_json(text)
    except Exception as exc:
        raise ValueError(f"profile file is not a valid profile: {p}: {exc}") from exc


def get_profile(name: str) -> DomainProfile:
    if name not in _LOADED:
        try:
            path = _SEEDS[name]
        except KeyError:
            raise KeyError(
                f"unknown profile {name!r}; known: {sorted(_SEEDS)}"
            ) from None
        _LOADED[name] = load_profile(path)
    return _LOADED[name]


def list_profiles() -> list[str]:
    return sorted(_SEEDS)


__all__ = ["get_profile", "list_profiles", "load_profile"]
