"""The journal records per-(doc, stage) runtime in `duration_ms`.

The column is nullable and added by migration, so old stores and `set_journal` callers that
omit it still work."""

from __future__ import annotations

import sqlite3

from ekg.core import JournalStatus
from ekg.store import SqliteStore

from _fakes import decode_and_ingest, FakeExtractLLM, write_doc

_GOOD = [{"body": "TRIAL-1 OS HR 0.58.", "page": 1,
          "entity_refs": [{"surface": "TRIAL-1", "entity_type": "trial"}]}]


def test_each_stage_records_duration_for_ingested_doc(project, store):
    write_doc(project.sources_dir, "KEYNOTE-1-poster.md", "TRIAL-1 hazard ratio 0.58.")
    decode_and_ingest(project, extract_llm=FakeExtractLLM(_GOOD), workers=1, store=store)

    rows = store.list_journal(status=JournalStatus.OK)
    stages = {r.stage: r.duration_ms for r in rows}
    assert {"decode", "classify", "extract", "load"} <= set(stages)
    for stage, ms in stages.items():
        assert ms is not None and ms >= 0, f"{stage} has no duration"


def test_quarantine_records_time_to_failure(project, store):
    write_doc(project.sources_dir, "mystery.md", "lorem ipsum dolor sit amet")  # low_confidence_genre
    decode_and_ingest(project, extract_llm=FakeExtractLLM(_GOOD), workers=1, store=store)

    q = store.list_journal(status=JournalStatus.QUARANTINED)
    assert len(q) == 1 and q[0].duration_ms is not None and q[0].duration_ms >= 0


def test_set_journal_without_duration_is_backward_compatible(store):
    # A caller that omits duration_ms still persists; the column reads back None.
    store.set_journal("d_x", "decode", JournalStatus.OK)
    e = store.get_journal("d_x", "decode")
    assert e is not None and e.duration_ms is None


def test_migration_adds_column_to_preexisting_store(tmp_path):
    # Build a store whose journal table predates the duration_ms column, then open
    # it through SqliteStore and confirm the ALTER ran (a timed write succeeds).
    path = tmp_path / "old.sqlite"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE journal (doc_id TEXT NOT NULL, stage TEXT NOT NULL, "
        "status TEXT NOT NULL, reason TEXT, error TEXT, "
        "attempts INTEGER NOT NULL DEFAULT 0, updated_at TEXT, "
        "PRIMARY KEY (doc_id, stage))"
    )
    conn.commit()
    conn.close()

    s = SqliteStore(path)
    try:
        s.set_journal("d_y", "extract", JournalStatus.OK, duration_ms=42)
        e = s.get_journal("d_y", "extract")
        assert e is not None and e.duration_ms == 42
    finally:
        s.close()
