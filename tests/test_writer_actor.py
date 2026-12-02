"""The single writer actor. At workers>1 the compute workers never touch SQLite; one
writer thread owns the only mutating connection and applies each doc in one
`BEGIN IMMEDIATE … COMMIT`.

  * `transaction()` is atomic: a failure mid-unit leaves the store untouched;
  * the resume done-set (`materialized_docs`) lets a worker skip a finished doc
    without opening the store;
  * a writer that cannot commit aborts the run instead of hanging.
"""

from __future__ import annotations

import threading

import pytest

from ekg.core import (
    Authority,
    DocFormat,
    EntityRef,
    Node,
    Source,
    SourceLocus,
    Tier,
)
from ekg.orchestrate import Project, run_decode, run_ingest
from ekg.store import SqliteStore

from _fakes import decode_and_ingest, FakeExtractLLM, write_doc

_NOTE = [{"body": "TRIAL-X OS HR 0.58.", "page": 1,
          "entity_refs": [{"surface": "TRIAL-X", "entity_type": "trial"}]}]


def _src(doc_id: str, chash: str) -> Source:
    return Source(doc_id=doc_id, filename=f"{doc_id}.pdf", rel_path=f"p/{doc_id}.pdf",
                  content_hash=chash, format=DocFormat.PDF, authority=Authority.LOW)


def _node(node_id: str, doc_id: str) -> Node:
    return Node(node_id=node_id, tier=Tier.PRIMARY, type="trial_result", title="HR",
                body="TRIAL-X OS HR 0.58.",
                entity_refs=[EntityRef(surface="TRIAL-X", entity_type="trial")],
                source_provenance=SourceLocus(doc_id=doc_id, page=1))


def test_transaction_commits_all_writes_atomically(tmp_path):
    """On clean exit the whole unit lands together: source and note."""
    s = SqliteStore(tmp_path / "store.sqlite")
    try:
        with s.transaction():
            s.add_source(_src("A", "h1"))
            s.add_nodes([_node("N1", "A")])
        assert s.get_source("A") is not None
        assert s.has_notes_for_doc("A")
    finally:
        s.close()


def test_transaction_rolls_back_on_error(tmp_path):
    """A failure mid-unit rolls back every write in the unit, and the connection stays usable."""
    s = SqliteStore(tmp_path / "store.sqlite")
    try:
        with pytest.raises(RuntimeError):
            with s.transaction():
                s.add_source(_src("A", "h1"))   # would-be partial write
                s.add_nodes([_node("N1", "A")])
                raise RuntimeError("boom mid-doc")
        # Nothing from the aborted unit persisted.
        assert s.get_source("A") is None
        assert not s.has_notes_for_doc("A")
        # And the connection is usable again (not stuck in an open txn).
        s.add_source(_src("B", "h2"))
        assert s.get_source("B") is not None
    finally:
        s.close()


def test_transaction_is_not_reentrant(tmp_path):
    s = SqliteStore(tmp_path / "store.sqlite")
    try:
        with pytest.raises(RuntimeError):
            with s.transaction():
                with s.transaction():
                    pass
    finally:
        s.close()


def test_materialized_docs_is_the_resume_snapshot(tmp_path):
    """Only docs with a recorded source and at least one note count as done; a source
    without notes (quarantined or in flight) is reprocessed."""
    s = SqliteStore(tmp_path / "store.sqlite")
    try:
        with s.transaction():
            s.add_source(_src("A", "h1"))
            s.add_nodes([_node("N1", "A")])
        s.add_source(_src("B", "h2"))            # source only, no notes -> not done
        done = s.materialized_docs()
        assert done == {"A": "h1"}
    finally:
        s.close()


def test_workers_skip_already_done_via_snapshot(project):
    """A second parallel pass skips every finished doc, using the in-memory done-set."""
    for i in range(8):
        write_doc(project.sources_dir, f"poster-{i:02d}.md", f"TRIAL-{i} hazard ratio 0.58.")
    first = decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=4)
    assert first.ok == 8 and first.skipped == 0
    again = decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=4)
    assert again.ok == 0 and again.skipped == 8


class _PoisonStore(SqliteStore):
    """A store whose transactions always fail with a non-transient error, so the writer
    can never commit."""

    def transaction(self):  # type: ignore[override]
        raise sqlite_nonbusy_error()


def sqlite_nonbusy_error() -> Exception:
    import sqlite3
    return sqlite3.OperationalError("disk I/O error")  # not 'locked'/'busy' -> fatal


def test_writer_death_aborts_the_run_not_hangs(project, monkeypatch):
    """If the writer cannot persist, the run raises RuntimeError instead of blocking."""
    for i in range(6):
        write_doc(project.sources_dir, f"poster-{i:02d}.md", f"TRIAL-{i} hazard ratio 0.58.")
    run_decode(project, workers=1)      # decode first: the poison below targets ingest's writer

    # Force the writer's connection to be a poison store that fails every apply.
    # (The resume probe also calls open_store; a _PoisonStore reads fine — only
    # `transaction()` fails, which is the writer's commit path.)
    monkeypatch.setattr(Project, "open_store",
                        lambda self: _PoisonStore(self.store_path))

    done = threading.Event()
    box: list = []

    def _go():
        try:
            run_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=4)
        except BaseException as exc:  # noqa: BLE001
            box.append(exc)
        finally:
            done.set()

    t = threading.Thread(target=_go)
    t.start()
    finished = done.wait(timeout=30)  # generous, but must be finite
    t.join(timeout=5)
    assert finished, "ingest hung after the writer died — the abort path failed"
    assert box and isinstance(box[0], RuntimeError)
    assert "writer" in str(box[0]).lower()
