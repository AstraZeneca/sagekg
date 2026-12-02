"""Project — the unit of isolation: one self-contained wiki.

A project binds exactly one profile and resolves its own roots — the corpus root
(`_SOURCES`) and the data root (`_DATA`: the SQLite store, vector collections). Everything
persisted is relative to those roots. Profiles are shared across projects;
knowledge is never shared across projects. Selected by `--project`.

Config resolves from env: `EKG_PROJECT_<NAME>_SOURCES`, `_DATA`, `_PROFILE`, with
fallbacks under `$EKG_DATA_DIR/<name>`. `_SOURCES` is a folder, or `rclone:<fs>` for a corpus in
remote storage (`decode/provider.py`).

`_PROFILE` takes either a shelf name (`drug_regulatory_review`) or a path to a profile JSON
(`…/profile/<name>@<version>.json`). The shelf is keyed by name only,
so the path form is the way to bind a specific measured edition of a profile.
"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, PrivateAttr

from ..core import DomainProfile
from ..decode.provider import resolve_sources
from ..profiles import get_profile, load_profile
from ..store import SqliteStore


def expand_path(v: str) -> Path:
    """An env value as a path, tolerating `$HOME` / `${HOME}` / `~`.

    Shared by `Project.load` and the `profile-*` subcommands (which take no `--project`), so
    a value resolves the same way everywhere.
    """
    return Path(os.path.expanduser(os.path.expandvars(v)))


class Project(BaseModel):
    name: str
    sources_dir: Path
    data_dir: Path
    profile_name: str

    #: Caches a path-bound profile so `profile` does not re-read the file on every access.
    #: A `PrivateAttr` because pydantic v2 refuses undeclared attribute assignment.
    _profile_cache: DomainProfile | None = PrivateAttr(default=None)

    @property
    def profile_bound(self) -> bool:
        """Whether a profile is bound, without raising when none is.

        The pre-profile stages (`decode`, `profile`) run on a project that has none yet.
        `.profile` raises when unbound; this does not.
        """
        return bool(self.profile_name)

    @property
    def profile(self) -> DomainProfile:
        """The bound profile, by shelf name or by path.

        The discriminator is the `.json` suffix: shelf names are slugs and never contain a
        dot, so no filesystem probe is needed.

        Raises `ConfigurationError` (a `ValueError`) when no profile is bound. The check lives here rather than in
        `load` so stages that run before a profile exists (`decode`, `profile`) can load the
        project.
        """
        if not self.profile_name:
            from .errors import ConfigurationError

            raise ConfigurationError(
                f"project {self.name!r}: no profile bound — set "
                f"EKG_PROJECT_{self.name.upper()}_PROFILE (a shelf name, or a path to a profile "
                f".json; no default, the engine is domain-blind). `sagekg run --project "
                f"{self.name} --through profile` measures one from the corpus"
            )
        if self.profile_name.endswith(".json"):
            if self._profile_cache is None:
                self._profile_cache = load_profile(Path(self.profile_name))
            return self._profile_cache
        return get_profile(self.profile_name)

    def bind(self, path: Path) -> DomainProfile:
        """Bind a measured profile in this process and return it.

        The `profile` stage emits `<data_dir>/profile/<name>@<version>.json`; later stages in the
        same run use it via this binding. Nothing is persisted: the env var remains the durable
        binding.
        """
        self.profile_name = str(path)
        self._profile_cache = None
        return self.profile

    @property
    def store_path(self) -> Path:
        return self.data_dir / "store.sqlite"

    def open_store(self) -> SqliteStore:
        return SqliteStore(self.store_path)

    @classmethod
    def load(cls, name: str) -> "Project":
        up = name.upper()

        _path = expand_path                   # the module-level helper, shared with `ekg/cli.py`
        data_root = _path(os.environ.get("EKG_DATA_DIR", "data/kb"))
        sources = os.environ.get(f"EKG_PROJECT_{up}_SOURCES") or os.environ.get("EKG_SOURCES_DIR")
        data = os.environ.get(f"EKG_PROJECT_{up}_DATA")
        # No default profile: the engine is domain-blind, and a default would silently bind
        # the wrong domain vocabulary. Unbound is carried as "" and raises on first use of
        # `.profile`, not here.
        profile = os.environ.get(f"EKG_PROJECT_{up}_PROFILE") or ""
        # A path binding gets the same `$VAR`/`~` expansion as the other roots; a shelf
        # name is left as written.
        if profile.endswith(".json"):
            profile = str(_path(profile))
        return cls(
            name=name,
            sources_dir=resolve_sources(sources) if sources else data_root / name / "source",
            data_dir=_path(data) if data else data_root / name,
            profile_name=profile,
        )
    