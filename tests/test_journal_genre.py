"""An OK classify journal row records the assigned genre in `journal.reason`.

The store has no other genre field, so this row is how the store knows which genre each
document was ingested as. Both write paths are covered: the serial `_ingest_pipeline` and the
workers>1 writer actor, which carries the genre to the writer on `_DocResult`.
"""

from __future__ import annotations

from ekg.core import JournalStatus
from ekg.profiles import get_profile
from ekg.store import SqliteStore

from _fakes import decode_and_ingest, FakeExtractLLM, write_doc

_NOTE = [{"body": "TRIAL-1 OS HR 0.58.", "page": 1,
          "entity_refs": [{"surface": "TRIAL-1", "entity_type": "trial"}]}]

#: Three filenames that classify deterministically to three different genres, so the
#: assertion checks a per-doc value.
_DOCS = {"KEYNOTE-1-poster.md": "poster",
         "KEYNOTE-2-press-release.md": "press",
         "KEYNOTE-3-abstract.md": "abstract"}


def _genres(store: SqliteStore) -> dict[str, str | None]:
    return {r.doc_id: r.reason for r in store.list_journal(status=JournalStatus.OK)
            if r.stage == "classify"}


def test_serial_path_records_the_genre_on_the_classify_row(project, store):
    for name, _ in _DOCS.items():
        write_doc(project.sources_dir, name, "TRIAL-1 hazard ratio 0.58.")
    decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=1, store=store)

    got = _genres(store)
    assert len(got) == 3
    assert sorted(got.values()) == sorted(_DOCS.values())


def test_writer_actor_path_records_the_genre_on_the_classify_row(project):
    """At workers>1 the compute thread classifies and the writer journals; the genre survives
    the hand-off on `_DocResult`."""
    for name, _ in _DOCS.items():
        write_doc(project.sources_dir, name, "TRIAL-1 hazard ratio 0.58.")
    res = decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=3)
    assert res.ok == 3

    s = project.open_store()
    try:
        assert sorted(_genres(s).values()) == sorted(_DOCS.values())
    finally:
        s.close()


def test_the_journalled_genre_is_the_one_the_authority_came_from(project, store):
    """The recorded genre maps, through the bound profile, to the authority on the persisted
    Source."""
    write_doc(project.sources_dir, "KEYNOTE-1-poster.md", "TRIAL-1 hazard ratio 0.58.")
    decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=1, store=store)

    profile = get_profile("pharma")
    (doc_id, genre), = _genres(store).items()
    src = store.get_source(doc_id)
    assert src is not None and genre is not None
    assert src.authority == profile.authority_for_genre(genre)


def test_a_quarantined_doc_has_no_classify_row_to_confuse(project, store):
    """A doc with no genre is quarantined under stage `ingest` with a reason code, so `reason`
    on a `classify` row is always a genre."""
    write_doc(project.sources_dir, "mystery.md", "lorem ipsum dolor sit amet")
    decode_and_ingest(project, extract_llm=FakeExtractLLM(_NOTE), workers=1, store=store)

    q = store.list_journal(status=JournalStatus.QUARANTINED)
    assert [(r.stage, r.reason) for r in q] == [("ingest", "low_confidence_genre")]
    assert _genres(store) == {}
