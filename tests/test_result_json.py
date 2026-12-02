"""`--result-json FILE`: one machine-readable result per command, the same shape for every stage."""

from __future__ import annotations

import json

import pytest

from ekg import cli
from ekg.claims import ClaimsReport
from ekg.core.enums import JournalStatus
from ekg.llm import UsageTotals
from ekg.orchestrate.errors import FatalError
from ekg.orchestrate.result import SCHEMA, summarize
from ekg.store.sqlite_store import SqliteStore


@pytest.fixture
def project_env(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "data").mkdir()
    monkeypatch.setenv("EKG_PROJECT_T_SOURCES", str(tmp_path / "src"))
    monkeypatch.setenv("EKG_PROJECT_T_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("EKG_PROJECT_T_PROFILE", "pharma")
    return tmp_path


def _run(tmp, argv):
    out = tmp / "result.json"
    rc = cli.main([*argv, "--result-json", str(out)])
    return rc, json.loads(out.read_text())


def test_a_finished_stage_reports_its_counts_journal_and_usage(project_env, monkeypatch):
    seen = {}

    def fake_claims(project, *, run_label=None, **_):
        seen["label"] = run_label
        s = SqliteStore(project.store_path)
        s.set_journal("e1", "claims", JournalStatus.QUARANTINED, reason="llm_error")
        s.record_llm_usage(run_label, "claims", "entity", "e2",
                           UsageTotals(input_tokens=10, output_tokens=5, n_calls=2))
        s.close()
        return ClaimsReport(entities_processed=2, claims_built=7, failed=1,
                            failed_ids=[f"e{i}" for i in range(150)])

    monkeypatch.setattr(cli, "run_claims", fake_claims)
    rc, res = _run(project_env, ["claims", "--project", "t"])
    assert rc == 0 and res["schema"] == SCHEMA and res["outcome"] == "ok" and res["exit_code"] == 0
    assert res["run_label"] == seen["label"] and res["run_label"], "a fixed label, so usage is findable"
    (stage,) = res["stages"]
    assert stage["stage"] == "claims" and stage["aborted"] is False
    assert stage["report"]["claims_built"] == 7
    assert len(stage["report"]["failed_ids"]) == 100 and stage["report"]["failed_ids_total"] == 150
    assert res["journal"] == {"claims/quarantined:llm_error": 1}
    assert res["usage"][0]["stage"] == "claims" and res["usage"][0]["calls"] == 2


def test_an_aborted_stage_says_so(project_env, monkeypatch):
    monkeypatch.setattr(cli, "run_claims", lambda *a, **k: ClaimsReport(aborted=True))
    rc, res = _run(project_env, ["claims", "--project", "t"])
    assert rc == 3 and res["outcome"] == "aborted" and res["stages"][0]["aborted"] is True


def test_a_configuration_error_still_leaves_a_result(project_env, monkeypatch):
    def boom(*a, **k):
        raise FatalError("vocab_missing", "the profile declares vocabularies that did not load")
    monkeypatch.setattr(cli, "run_claims", boom)
    rc, res = _run(project_env, ["claims", "--project", "t"])
    assert rc == 4 and res["outcome"] == "config_error" and res["stages"] == []
    assert "did not load" in res["message"]


def test_harmonize_and_lint_summaries_carry_counts_not_detail():
    from ekg.harmonize.stage import ClusterResult, HarmonizeReport, MergeProposal
    from ekg.lint.stage import LintFindings, LintReport

    h = HarmonizeReport(n_clusters=2, clusters=[
        ClusterResult(entity_type="asset", member_ids=["a", "b"],
                      merges=[MergeProposal(survivor_id="a", merge_ids=["b"], auto_apply=False)])])
    out = summarize(h)
    assert "clusters" not in out and out["n_clusters"] == 2 and out["needs_review"] == 1
    lint = summarize(LintReport(findings=LintFindings(stale_pages=["p1", "p2"])))
    assert lint["findings"]["stale_pages"] == 2
