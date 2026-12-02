"""`--sources`, `--data` and `--profile` configure a project without EKG_PROJECT_<NAME>_* variables;
each wins over its variable, which stays the fallback."""

from __future__ import annotations

import os

import pytest

from ekg import cli
from ekg.claims import ClaimsReport


@pytest.fixture(autouse=True)
def _own_environment(monkeypatch):
    """main() writes the project's settings into os.environ; give each test a copy to write into."""
    monkeypatch.setattr(os, "environ", os.environ.copy())


def _capture(monkeypatch):
    seen = {}

    def fake(project, **_):
        seen.update(sources=project.sources_dir, data=project.data_dir, profile=project.profile_name)
        return ClaimsReport()
    monkeypatch.setattr(cli, "run_claims", fake)
    return seen


def test_arguments_configure_a_project_with_no_variables(tmp_path, monkeypatch):
    for key in ("SOURCES", "DATA", "PROFILE"):
        monkeypatch.delenv(f"EKG_PROJECT_CI-MONTHLIES_{key}", raising=False)
    (tmp_path / "src").mkdir()
    seen = _capture(monkeypatch)
    rc = cli.main(["claims", "--project", "ci-monthlies", "--sources", str(tmp_path / "src"),
                   "--data", str(tmp_path / "data"), "--profile", "pharma"])
    assert rc == 0
    assert seen == {"sources": tmp_path / "src", "data": tmp_path / "data", "profile": "pharma"}, \
        "a hyphenated name works too: no shell variable has to carry it"


def test_an_argument_wins_over_its_variable_and_the_rest_fall_back(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    monkeypatch.setenv("EKG_PROJECT_T_SOURCES", str(tmp_path / "src"))
    monkeypatch.setenv("EKG_PROJECT_T_DATA", str(tmp_path / "env-data"))
    monkeypatch.setenv("EKG_PROJECT_T_PROFILE", "manufacturing")
    seen = _capture(monkeypatch)
    assert cli.main(["claims", "--project", "t", "--profile", "pharma"]) == 0
    assert seen["profile"] == "pharma" and seen["data"] == tmp_path / "env-data"


def test_profile_fit_keeps_its_own_profile_flag(tmp_path, monkeypatch):
    """profile-fit's --profile names the profile under test; it must not bind the project."""
    monkeypatch.delenv("EKG_PROJECT_T_PROFILE", raising=False)
    monkeypatch.setattr(cli, "_cmd_profile_fit", lambda args: 0)
    cli.main(["profile-fit", "--folder", str(tmp_path), "--profile", "pharma"])
    assert "EKG_PROJECT_T_PROFILE" not in os.environ


@pytest.mark.parametrize("command", [["query", "q"], ["export", "--out", "x"]])
@pytest.mark.parametrize("flag", ["--sources", "--profile"])
def test_query_and_export_take_no_corpus_or_profile(command, flag, capsys):
    """They read only the store: a corpus or a profile flag is an unknown argument."""
    with pytest.raises(SystemExit):
        cli.main([command[0], "--project", "t", flag, "x", *command[1:]])
    assert "unrecognized arguments" in capsys.readouterr().err


def test_query_and_export_take_the_data_folder(tmp_path, monkeypatch):
    monkeypatch.delenv("EKG_PROJECT_T_DATA", raising=False)
    monkeypatch.delenv("EKG_PROJECT_T_PROFILE", raising=False)
    seen = {}
    monkeypatch.setattr(cli, "_cmd_export", lambda args: seen.update(data=os.environ.get("EKG_PROJECT_T_DATA")) or 0)
    assert cli.main(["export", "--project", "t", "--data", str(tmp_path), "--out", str(tmp_path / "o")]) == 0
    assert seen["data"] == str(tmp_path)
