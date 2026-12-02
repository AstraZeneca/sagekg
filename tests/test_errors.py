"""Error classification: `classify_exception` decides transient-retry vs fatal-quarantine.

A transient gateway or CLI glitch (such as `claude -p` exiting 1 with "no stdin data
received") retries with backoff instead of quarantining on the first failure.
"""

from __future__ import annotations

import json
import subprocess

from ekg.core import JournalStatus
from ekg.llm import ClaudeError
from ekg.orchestrate import FatalError, TransientError, classify_exception

from _fakes import decode_and_ingest, write_doc


def test_no_stdin_data_received_is_transient():
    """The 'no stdin data received' CLI glitch is transient -> retry, not fatal."""
    exc = ClaudeError(
        "claude exited 1 (model=us.anthropic.claude-sonnet-4-6[1m]): Warning: "
        "no stdin data received in 3s, proceeding without it. If piping from a "
        "slow command, redirect stdin explicitly: < /dev/null to skip, or wait longer."
    )
    assert isinstance(classify_exception(exc), TransientError)


def test_known_rate_limit_markers_still_transient():
    """Rate-limit, timeout and overload markers classify as transient."""
    for msg in ("HTTP 429 Too Many Requests", "throttled", "rate limit exceeded",
                "request timeout", "503 Service Unavailable", "overloaded_error"):
        assert isinstance(classify_exception(ClaudeError(msg)), TransientError), msg


def test_unknown_claude_error_stays_fatal_llm_error():
    """A ClaudeError with no transient marker is still fatal (don't over-retry)."""
    err = classify_exception(ClaudeError("claude exited 1: invalid api key / 403 forbidden"))
    assert isinstance(err, FatalError)
    assert err.reason_code == "llm_error"


def test_decode_timeout_still_fatal():
    """A raw subprocess timeout is fatal `decode_timeout`."""
    err = classify_exception(subprocess.TimeoutExpired(cmd="pdf_tool", timeout=900))
    assert isinstance(err, FatalError)
    assert err.reason_code == "decode_timeout"


class _AlwaysTransientExtractLLM:
    """EXTRACT seam that always raises a transient gateway error (the stdin glitch),
    so every attempt fails and the doc exhausts its retries."""

    def __init__(self) -> None:
        self.calls = 0

    def extract(self, system: str, prompt: str, *, tier: str) -> str:
        self.calls += 1
        raise ClaudeError(
            "claude exited 1 (model=us.anthropic.claude-sonnet-4-6[1m]): "
            "Warning: no stdin data received in 3s, proceeding without it."
        )


def test_transient_failure_retries_then_quarantines_exhausted(project, store):
    """A persistent transient failure calls the extractor 1 + max_retries times, then
    quarantines as `transient_exhausted`. A tiny `llm_retry` keeps the real backoff short."""
    write_doc(project.sources_dir, "abstract.md", "TRIAL-9 ORR 30%.")
    llm = _AlwaysTransientExtractLLM()

    report = decode_and_ingest(project, extract_llm=llm, workers=1, store=store,
                        max_retries=3, llm_retry=0.001)

    assert report.quarantined == 1
    # 1 initial attempt + 3 retries = 4 extract calls
    assert llm.calls == 4
    rows = store.list_journal(status=JournalStatus.QUARANTINED)
    assert any(r.reason == "transient_exhausted" for r in rows)


class _FailThenSucceedExtractLLM:
    """Fails (fatal llm_error) on the first run, succeeds on the second — models a
    doc that quarantines, then is reclaimed by a re-ingest sweep."""

    def __init__(self, notes: list[dict]) -> None:
        self._notes = notes
        self.fail_next = True

    def extract(self, system: str, prompt: str, *, tier: str) -> str:
        if self.fail_next:
            raise ClaudeError("claude exited 1: invalid api key / 403 forbidden")  # fatal
        return json.dumps({"notes": self._notes})


def test_recovered_doc_clears_its_stale_quarantine_row(project, store):
    """A doc that quarantines on run 1 and succeeds on run 2 loses its quarantined journal row,
    so coverage does not over-count quarantines."""
    note = [{"body": "TRIAL-9 ORR 30%.", "page": 1,
             "entity_refs": [{"surface": "TRIAL-9", "entity_type": "trial"}]}]
    write_doc(project.sources_dir, "abstract.md", "TRIAL-9 ORR 30%.")
    llm = _FailThenSucceedExtractLLM(note)

    # run 1: fails -> quarantined
    decode_and_ingest(project, extract_llm=llm, workers=1, store=store)
    assert len(store.list_journal(status=JournalStatus.QUARANTINED)) == 1

    # run 2: same doc now succeeds -> stale quarantine row is gone
    llm.fail_next = False
    decode_and_ingest(project, extract_llm=llm, workers=1, store=store)
    assert store.list_journal(status=JournalStatus.QUARANTINED) == []
    assert len(store.list_journal(status=JournalStatus.OK)) >= 1
