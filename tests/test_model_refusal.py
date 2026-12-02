"""A model refusal is its own failure: not retried, journalled as `model_refusal`, parked like
`llm_error`, and counted as retried-next-run in the report."""

from __future__ import annotations

import pytest

from ekg import llm
from ekg.llm import (MODEL_FAILURE_REASONS, REFUSAL_REASON, ClaudeError, ClaudeRefusal,
                     failure_reason, is_refusal_text, is_transient)


@pytest.mark.parametrize("text", [
    "API Error: Haiku 5.5 can't help with this. Start a new session to continue.",
    "Some Model can’t help with this",
])
def test_refusal_text_is_recognised(text):
    assert is_refusal_text(text)


def test_other_failures_are_not_refusals():
    assert not is_refusal_text("API Error: 503 overloaded")
    assert not is_refusal_text("")


def test_a_refusal_is_not_transient_and_has_its_own_reason():
    exc = ClaudeRefusal("claude exited 1 (model=m): API Error: M can't help with this.")
    assert isinstance(exc, ClaudeError) and not is_transient(exc)
    assert failure_reason(exc) == REFUSAL_REASON == "model_refusal"
    assert failure_reason(ClaudeError("x")) == "llm_error"
    assert set(MODEL_FAILURE_REASONS) == {"llm_error", "model_refusal"}


def test_the_cli_refusal_exit_raises_claude_refusal(monkeypatch):
    class P:
        returncode, stdout = 1, ""
        stderr = "API Error: Haiku 5.5 can't help with this. Start a new session to continue."
    monkeypatch.setattr(llm, "_run_cli", lambda *a, **k: P())
    with pytest.raises(ClaudeRefusal):
        llm.call_claude_once("hi", tier="RESOLVE", model="m")


def test_an_is_error_refusal_result_raises_claude_refusal(monkeypatch):
    import json

    class P:
        returncode, stderr = 0, ""
        stdout = json.dumps({"is_error": True, "result": "API Error: M can't help with this."})
    monkeypatch.setattr(llm, "_run_cli", lambda *a, **k: P())
    with pytest.raises(ClaudeRefusal):
        llm.call_claude_once("hi", tier="RESOLVE", model="m")


def test_the_report_lists_refusals_as_retried():
    from ekg.report.gather import REASONS, RETRIED
    assert "model_refusal" in REASONS and "model_refusal" in RETRIED


def test_stage_summaries_split_model_errors_from_refusals():
    from ekg.claims.stage import ClaimsReport
    from ekg.generate.generator import GenerateReport
    from ekg.llm import failure_kinds
    assert failure_kinds(0, 0) == ""
    assert failure_kinds(2812, 2810) == " (llm_error=2, model_refusal=2810)"
    assert failure_kinds(3, 3) == " (model_refusal=3)"
    assert "(llm_error=2, model_refusal=2810)" in ClaimsReport(failed=2812, refused=2810).coverage()
    assert "(model_refusal=1)" in GenerateReport(failed=1, refused=1).coverage()
