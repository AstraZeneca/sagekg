"""Parallel ingest: a ThreadPoolExecutor, one SQLite connection per worker, WAL +
busy_timeout, and the write-after-LLM commit.

A file-backed store is required (`:memory:` cannot be shared across connections).
"""

from __future__ import annotations

import time


from _fakes import decode_and_ingest, FakeExtractLLM, write_doc

_NOTE = [{"body": "TRIAL-X OS HR 0.58.", "page": 1,
          "entity_refs": [{"surface": "TRIAL-X", "entity_type": "trial"}]}]


class _SlowExtractLLM(FakeExtractLLM):
    """A fake whose 'LLM call' takes real time, so worker writes overlap."""

    def extract(self, system, prompt, *, tier):
        time.sleep(0.02)
        return super().extract(system, prompt, tier=tier)


def test_parallel_ingest_no_loss_no_duplication(project):
    n = 24
    for i in range(n):
        write_doc(project.sources_dir, f"poster-{i:02d}.md", f"TRIAL-{i} hazard ratio 0.58.")

    # No injected store -> run_ingest opens one connection per worker thread
    # (reused across that worker's docs) against the project's on-disk store.
    report = decode_and_ingest(project, extract_llm=_SlowExtractLLM(_NOTE), workers=8)

    assert report.ok == n and report.quarantined == 0  # every doc, none lost

    store = project.open_store()
    try:
        notes = store.query(tier="primary")
        assert len(notes) == n  # each doc materialized exactly once (no double-write)
        # all writes committed cleanly — nothing landed in an error/quarantine state
        from ekg.core import JournalStatus
        assert store.list_journal(status=JournalStatus.QUARANTINED) == []
    finally:
        store.close()


def test_parallel_reentry_is_idempotent(project):
    for i in range(12):
        write_doc(project.sources_dir, f"poster-{i:02d}.md", f"TRIAL-{i} hazard ratio 0.58.")
    decode_and_ingest(project, extract_llm=_SlowExtractLLM(_NOTE), workers=8)
    # second parallel pass: store is the resume authority -> all skipped, none redone
    again = decode_and_ingest(project, extract_llm=_SlowExtractLLM(_NOTE), workers=8)
    assert again.ok == 0 and again.skipped == 12


class _ExplodingExtractLLM(FakeExtractLLM):
    """An EXTRACT seam that raises an unclassified exception (not a ClaudeError, not
    transient); the worker turns it into a terminal result."""

    def extract(self, system, prompt, *, tier):
        raise RuntimeError("simulated worker-killing crash")


def test_worker_crash_does_not_hang_the_run(project):
    # Every doc reaches a terminal outcome even when ingest_one's own handling
    # is bypassed: the run completes and accounts for all docs.
    n = 6
    for i in range(n):
        write_doc(project.sources_dir, f"poster-{i:02d}.md", f"TRIAL-{i} hazard ratio 0.58.")

    report = decode_and_ingest(project, extract_llm=_ExplodingExtractLLM(_NOTE), workers=4)

    # FatalError-classified or last-resort-netted, but terminal either way: the
    # run returns, and every doc is accounted for (ok + skipped + quarantined).
    assert report.ok + report.skipped + report.quarantined == n
    assert report.quarantined == n  # all crashed -> all quarantined, none lost
