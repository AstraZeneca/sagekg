"""Shared fixtures: an in-memory store, the oncology profile, a scratch project."""

from __future__ import annotations

from pathlib import Path

import pytest

import ekg.profiles as _shelf
from ekg.orchestrate import Project
from ekg.profiles import get_profile
from ekg.store import SqliteStore

#: Profiles the tests use besides the shipped one. They are not published with sagekg: those
#: present in `ekg/profiles/` join the shelf for the tests, and a test that needs a missing one is
#: skipped.
TEST_PROFILES = ("pharma", "manufacturing", "onco_conference")


_SKIP = "test profile, not published with sagekg"


class _Shelf(dict):
    def __missing__(self, name):
        if name in TEST_PROFILES:
            pytest.skip(f"needs the {name!r} {_SKIP}")
        raise KeyError(name)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """A missing test profile first asked for inside a worker thread surfaces as that thread's
    failure; it is the same skip."""
    rep = (yield).get_result()
    if rep.failed and any(_SKIP in t for t in (str(rep.longrepr), *(c for _, c in rep.sections))):
        rep.outcome = "skipped"
        rep.longrepr = (str(item.path), item.location[1] or 0, f"Skipped: needs a {_SKIP}")


_shelf._SEEDS = _Shelf(_shelf._SEEDS)
for _name in TEST_PROFILES:
    _path = Path(_shelf.__file__).parent / f"{_name}.json"
    if _path.exists():
        _shelf._SEEDS[_name] = _path


@pytest.fixture
def store():
    s = SqliteStore(":memory:")
    yield s
    s.close()


@pytest.fixture
def oncology():  # returns the pharma profile
    return get_profile("pharma")


@pytest.fixture
def project(tmp_path):
    get_profile("pharma")   # skips here, not inside a worker thread, when the profile is missing
    src = tmp_path / "source"
    src.mkdir()
    return Project(name="t", sources_dir=src, data_dir=tmp_path / "data", profile_name="pharma")


@pytest.fixture(autouse=True)
def _no_live_embedder(monkeypatch):
    """Embedding is off in tests unless a test turns it on (`ekg.embed.use_embedder`): a shell
    that exports `EKG_EMBED_MODEL` must not make the suite call the gateway."""
    for var in ("EKG_EMBED_MODEL", "EKG_EMBED_BASE_URL", "EKG_EMBED_API_KEY", "EKG_EMBED_DIM"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture(autouse=True)
def _model_ids(monkeypatch):
    """The engine ships no model ids; tests name stand-ins, so a shell's own ids do not leak in."""
    from ekg.llm import TIER_VARS

    for name in {n for names in TIER_VARS.values() for n in names}:
        monkeypatch.setenv(name, f"test-{name[10:].lower()}")


@pytest.fixture(autouse=True)
def _no_preflight(monkeypatch):
    """The CLI's preflight check calls each model once and inspects the machine; tests that drive
    the CLI skip it. Tests of the check itself call `ekg.orchestrate.preflight` directly."""
    from ekg.orchestrate import preflight as pf

    monkeypatch.setattr(pf, "preflight", lambda *a, **k: [])


@pytest.fixture(autouse=True)
def _no_auto_report(monkeypatch):
    """Commands that run stages rewrite report.html when they end; tests that drive the CLI skip
    it so their stdout holds only the stage results. `test_report.py` tests it directly."""
    import ekg.cli as cli

    monkeypatch.setattr(cli, "_auto_report", lambda args, **kw: None)
