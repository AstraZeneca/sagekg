"""`ekg.core.provenance`: the checkout's location and git revision.

Covers the single implementation, the default one-subprocess lookup, and optional dirty marking.
"""

from __future__ import annotations

import subprocess

import pytest

from ekg.core import provenance


@pytest.fixture(autouse=True)
def _clear_cache():
    """Clear the per-process sha cache around each test that stubs `git`."""
    provenance.git_sha.cache_clear()
    yield
    provenance.git_sha.cache_clear()


def test_repo_root_is_the_directory_that_holds_the_package():
    root = provenance.repo_root()
    assert (root / "ekg" / "core" / "provenance.py").is_file()
    assert (root / "pyproject.toml").is_file()


def test_the_default_asks_git_once_and_does_not_mark_dirty(monkeypatch):
    """By default only `git rev-parse` runs; the costlier `git status --porcelain` is opt-in."""
    seen = []

    def fake_run(cmd, **kw):
        seen.append(cmd[3:])
        return subprocess.CompletedProcess(cmd, 0, stdout="abc1234\n", stderr="")

    monkeypatch.setattr(provenance.subprocess, "run", fake_run)
    assert provenance.git_sha() == "abc1234"
    assert seen == [["rev-parse", "--short", "HEAD"]]


def test_mark_dirty_appends_only_when_the_tree_has_changes(monkeypatch):
    def fake_run(cmd, **kw):
        out = "abc1234\n" if "rev-parse" in cmd else " M ekg/core/provenance.py\n"
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    monkeypatch.setattr(provenance.subprocess, "run", fake_run)
    assert provenance.git_sha(mark_dirty=True) == "abc1234-dirty"

    provenance.git_sha.cache_clear()
    monkeypatch.setattr(provenance.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 0, stdout="abc1234\n" if "rev-parse" in cmd else "", stderr=""))
    assert provenance.git_sha(mark_dirty=True) == "abc1234"


@pytest.mark.parametrize("outcome", ["missing_git", "not_a_repo", "empty_stdout"])
def test_no_git_returns_the_callers_default_and_never_raises(monkeypatch, outcome):
    """Without a usable git checkout, `git_sha` returns the caller's `default` instead of raising."""
    def fake_run(cmd, **kw):
        if outcome == "missing_git":
            raise FileNotFoundError("git")
        code = 128 if outcome == "not_a_repo" else 0
        return subprocess.CompletedProcess(cmd, code, stdout="", stderr="not a git repository")

    monkeypatch.setattr(provenance.subprocess, "run", fake_run)
    assert provenance.git_sha() is None
    provenance.git_sha.cache_clear()
    assert provenance.git_sha(default="unknown") == "unknown"


def test_the_real_checkout_answers_with_a_short_sha():
    sha = provenance.git_sha(mark_dirty=True)
    if sha is None:
        pytest.skip("no git checkout here")
    head, _, dirty = sha.partition("-")
    assert 7 <= len(head) <= 12 and all(c in "0123456789abcdef" for c in head)
    assert dirty in ("", "dirty")


def test_there_is_one_implementation_and_the_callers_import_it():
    """Callers import `provenance.git_sha` rather than defining their own helper."""
    from ekg.adapt.ports import store
    from ekg.orchestrate import drivers

    assert drivers.git_sha is provenance.git_sha
    assert store.git_sha is provenance.git_sha
