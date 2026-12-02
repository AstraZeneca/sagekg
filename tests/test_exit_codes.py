"""A stage command's exit code says what happened, so a scheduler need not read its output.

0: done (quarantined documents are data, not failures) · 3: the systemic-failure breaker stopped the
stage, re-run later · 4: the run cannot proceed as configured, retrying will not help · 2: a usage
error (argparse).
"""

from __future__ import annotations

import pytest

from ekg import cli
from ekg.claims import ClaimsReport
from ekg.orchestrate.errors import EXIT_ABORTED, EXIT_CONFIG, EXIT_OK, ConfigurationError, FatalError


@pytest.fixture
def project_env(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    monkeypatch.setenv("EKG_PROJECT_T_SOURCES", str(tmp_path / "src"))
    monkeypatch.setenv("EKG_PROJECT_T_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("EKG_PROJECT_T_PROFILE", "pharma")


def _claims_returns(monkeypatch, outcome):
    def fake(*a, **k):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    monkeypatch.setattr(cli, "run_claims", fake)


def test_a_finished_stage_exits_0(project_env, monkeypatch):
    _claims_returns(monkeypatch, ClaimsReport(entities_processed=3, failed=1))
    assert cli.main(["claims", "--project", "t"]) == EXIT_OK


def test_a_stage_the_breaker_stopped_exits_3(project_env, monkeypatch, capsys):
    _claims_returns(monkeypatch, ClaimsReport(aborted=True))
    assert cli.main(["claims", "--project", "t"]) == EXIT_ABORTED == 3
    assert "ABORTED" in capsys.readouterr().out, "the result line still says so"


@pytest.mark.parametrize("exc", [
    FatalError("vocab_missing", "resolve: the profile declares controlled vocabularies ..."),
    ConfigurationError("project 't': no profile bound"),
])
def test_a_run_that_cannot_proceed_as_configured_exits_4(project_env, monkeypatch, capsys, exc):
    _claims_returns(monkeypatch, exc)
    assert cli.main(["claims", "--project", "t"]) == EXIT_CONFIG == 4
    assert str(exc) in capsys.readouterr().err


def test_an_unbound_profile_is_a_configuration_error(tmp_path, monkeypatch, capsys):
    (tmp_path / "src").mkdir()
    monkeypatch.setenv("EKG_PROJECT_T_SOURCES", str(tmp_path / "src"))
    monkeypatch.setenv("EKG_PROJECT_T_DATA", str(tmp_path / "data"))
    monkeypatch.delenv("EKG_PROJECT_T_PROFILE", raising=False)
    assert cli.main(["claims", "--project", "t", "--no-preflight"]) == EXIT_CONFIG
    assert "no profile bound" in capsys.readouterr().err


def test_a_half_set_embedder_is_a_configuration_error(project_env, monkeypatch, capsys):
    monkeypatch.setenv("EKG_EMBED_MODEL", "some-model")   # no URL, no key
    assert cli.main(["claims", "--project", "t"]) == EXIT_CONFIG
    assert capsys.readouterr().err


def test_the_run_chain_ends_3_after_a_stopped_stage(project_env, monkeypatch):
    from ekg.generate.generator import GenerateReport
    from ekg.harmonize.stage import HarmonizeReport
    from ekg.resolve.stage import ResolveReport

    monkeypatch.setattr(cli, "run_decode", lambda *a, **k: _Ok())
    monkeypatch.setattr(cli, "_ensure_profile", lambda *a, **k: True)
    monkeypatch.setattr(cli, "run_ingest", lambda *a, **k: _Ok())
    monkeypatch.setattr(cli, "run_resolve", lambda *a, **k: ResolveReport())
    monkeypatch.setattr(cli, "run_harmonize", lambda *a, **k: HarmonizeReport())
    _claims_returns(monkeypatch, ClaimsReport(aborted=True))
    monkeypatch.setattr(cli, "run_generate", lambda *a, **k: GenerateReport())
    assert cli.main(["run", "--project", "t", "--through", "generate"]) == EXIT_ABORTED


class _Ok:
    def coverage(self):
        return "ok"
