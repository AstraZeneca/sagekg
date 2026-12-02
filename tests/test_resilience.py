"""Resilience: a failing doc quarantines with a reason and does not block siblings;
partial re-entry deletes then completes; wiping the journal and re-running is a no-op."""

from __future__ import annotations

from ekg.core import JournalStatus

from _fakes import decode_and_ingest, FakeExtractLLM, write_doc

_GOOD = [{"body": "TRIAL-1 OS HR 0.58.", "page": 1,
          "entity_refs": [{"surface": "TRIAL-1", "entity_type": "trial"}]}]


def test_failing_doc_quarantines_without_blocking_siblings(project, store):
    write_doc(project.sources_dir, "KEYNOTE-1-poster.md", "TRIAL-1 hazard ratio 0.58.")
    write_doc(project.sources_dir, "KEYNOTE-2-poster.md", "TRIAL-2 hazard ratio 0.71.")
    write_doc(project.sources_dir, "mystery.md", "lorem ipsum dolor sit amet")  # -> low_confidence_genre

    report = decode_and_ingest(project, extract_llm=FakeExtractLLM(_GOOD), workers=1, store=store)
    assert report.ok == 2 and report.quarantined == 1  # siblings unaffected
    q = store.list_journal(status=JournalStatus.QUARANTINED)
    assert len(q) == 1 and q[0].reason == "low_confidence_genre"  # recorded with a reason


def test_partial_reentry_deletes_then_completes(project, store):
    write_doc(project.sources_dir, "KEYNOTE-1-poster.md", "TRIAL-1 hazard ratio 0.58.")

    # First pass quarantines on an empty extraction — leaving partial state.
    bad = decode_and_ingest(project, extract_llm=FakeExtractLLM([]), workers=1, store=store)
    assert bad.quarantined == 1

    # Re-entry with a good extractor: self-healing deletes the partial output, completes.
    good = decode_and_ingest(project, extract_llm=FakeExtractLLM(_GOOD), workers=1, store=store)
    assert good.ok == 1
    # the note is now materialized exactly once (partial state was deleted, not duplicated)
    notes = store.query(tier="primary")
    assert len(notes) == 1 and "0.58" in notes[0].body


def test_reentry_on_changed_content_replaces_not_duplicates(project, store):
    # First pass succeeds and materializes a note, so re-entry has prior output to delete.
    p = write_doc(project.sources_dir, "KEYNOTE-1-poster.md", "TRIAL-1 hazard ratio 0.58.")
    decode_and_ingest(project, extract_llm=FakeExtractLLM(_GOOD), workers=1, store=store)
    first = store.query(tier="primary")
    assert len(first) == 1 and "0.58" in first[0].body

    # Change the file -> new content_hash -> not skipped. Self-healing deletes
    # the prior note before writing the new one.
    p.write_text("TRIAL-1 hazard ratio 0.61.", encoding="utf-8")
    new = [{"body": "TRIAL-1 OS HR 0.61.", "page": 1,
            "entity_refs": [{"surface": "TRIAL-1", "entity_type": "trial"}]}]
    rep = decode_and_ingest(project, extract_llm=FakeExtractLLM(new), workers=1, store=store)
    assert rep.ok == 1
    notes = store.query(tier="primary")
    assert len(notes) == 1 and "0.61" in notes[0].body  # replaced, not duplicated


def test_zero_note_extract_quarantines_and_reattempts(project, store):
    write_doc(project.sources_dir, "KEYNOTE-1-poster.md", "TRIAL-1 hazard ratio 0.58.")

    # Extract yields no notes -> quarantine as empty_extract, not "ingested".
    empty = decode_and_ingest(project, extract_llm=FakeExtractLLM([]), workers=1, store=store)
    assert empty.ok == 0 and empty.quarantined == 1
    assert empty.by_reason.get("empty_extract") == 1
    assert "empty_extract=1" in empty.coverage()
    q = store.list_journal(status=JournalStatus.QUARANTINED)
    assert len(q) == 1 and q[0].reason == "empty_extract"

    # A note-less doc never enters the resume snapshot, so a later run re-attempts it
    # (like decode_timeout), and a run where extract now yields notes materializes them.
    good = decode_and_ingest(project, extract_llm=FakeExtractLLM(_GOOD), workers=1, store=store)
    assert good.ok == 1 and good.skipped == 0  # re-attempted, not skipped
    notes = store.query(tier="primary")
    assert len(notes) == 1 and "0.58" in notes[0].body


def test_journal_wipe_is_a_noop(project, store):
    write_doc(project.sources_dir, "KEYNOTE-1-poster.md", "TRIAL-1 hazard ratio 0.58.")
    decode_and_ingest(project, extract_llm=FakeExtractLLM(_GOOD), workers=1, store=store)
    assert store.has_notes_for_doc(store.list_journal(status=JournalStatus.OK)[0].doc_id)

    store._conn.execute("DELETE FROM journal")  # wipe the audit log
    store._conn.commit()
    assert store.list_journal() == []

    report = decode_and_ingest(project, extract_llm=FakeExtractLLM(_GOOD), workers=1, store=store)
    assert report.ok == 0 and report.skipped == 1  # the store, not the journal, decides resume
