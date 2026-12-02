"""Storage round-trip and JSONL rebuild equality."""

from __future__ import annotations

import io
from datetime import date

from ekg.core import (
    AliasEntry,
    Authority,
    DocFormat,
    Edge,
    EdgeType,
    Entity,
    EntityRef,
    Node,
    ResolutionMethod,
    Source,
    SourceLink,
    SourceLocus,
    Tier,
)
from ekg.store import SqliteStore

_BODY = "TRIAL-123 (Phase III) reported an overall-survival hazard ratio of 0.58."


def _seed(store: SqliteStore) -> None:
    store.add_source(
        Source(doc_id="A", filename="a.pdf", rel_path="posters/a.pdf", content_hash="h1",
               format=DocFormat.PDF, doc_date=date(2024, 6, 1), authority=Authority.LOW,
               source_url="https://example.org/a",
               source_links={"press release": [SourceLink(url="https://example.org/a")],
                             "attachments": [SourceLink(url="https://example.org/f", name="a.pdf")]})
    )
    store.upsert_entity(Entity(entity_id="e_trial_123", type="trial", canonical_name="TRIAL-123"))
    store.upsert_alias(AliasEntry(entity_type="trial", normalized_surface="trial 123", entity_id="e_trial_123"))
    store.add_nodes([
        Node(node_id="N1", tier=Tier.PRIMARY, type="trial_result", title="HR", body=_BODY,
             entity_refs=[EntityRef(surface="TRIAL-123", entity_type="trial")],
             source_provenance=SourceLocus(doc_id="A", page=1))
    ])
    store.set_entity_ref("N1", 0, "e_trial_123", ResolutionMethod.ALIAS, "alias")
    store.add_edges([Edge(type=EdgeType.SUPPORTS, src="N1", dst="N1")])


def test_node_immutable_resolve_only_writes_join(store):
    _seed(store)
    n = store.get_node("N1")
    assert n.body == _BODY  # verbatim prose
    ref = n.entity_refs[0]
    assert ref.surface == "TRIAL-123"  # surface never overwritten
    assert ref.entity_id == "e_trial_123" and ref.resolved


def test_resolve_write_does_not_mutate_immutable_node(store):
    """RESOLVE only writes the join: body and surface stay byte-for-byte, even when an
    entity_id is rewritten."""
    _seed(store)
    before = store.get_node("N1")
    store.set_entity_ref("N1", 0, "e_reassigned", ResolutionMethod.LLM, "re-resolve")
    after = store.get_node("N1")
    assert after.body == before.body == _BODY  # prose untouched
    assert after.entity_refs[0].surface == "TRIAL-123"  # surface never overwritten
    assert after.entity_refs[0].entity_id == "e_reassigned"  # only the join moved
    assert after.version == before.version  # version excludes entity_id


def test_roundtrip_preserves_full_source_and_edges(store):
    """dump/load (the backend-swap seam) returns the whole Source descriptor and the edge set
    unchanged."""
    _seed(store)
    buf = io.StringIO()
    store.dump(buf)
    buf.seek(0)
    fresh = SqliteStore(":memory:")
    fresh.load(buf)
    assert fresh.get_source("A") == store.get_source("A")  # every Source field
    assert fresh.get_edges() == store.get_edges()  # edge set + provenance


def test_jsonl_roundtrip_rebuilds_equal(store):
    _seed(store)
    buf = io.StringIO()
    n = store.dump(buf)
    assert n > 0
    buf.seek(0)
    fresh = SqliteStore(":memory:")
    fresh.load(buf)

    back = fresh.get_node("N1")
    assert back.body == _BODY  # prose survives verbatim
    assert back.entity_refs[0].entity_id == "e_trial_123"  # resolution survives
    assert fresh.get_entity("e_trial_123").canonical_name == "TRIAL-123"
    assert [h.node.node_id for h in fresh.search("hazard ratio")] == ["N1"]


def test_no_absolute_path_persisted_relocates(tmp_path):
    """A Source rejects an absolute path, and its rel_path resolves under a different root."""
    import pytest

    with pytest.raises(ValueError):
        Source(doc_id="X", filename="x", rel_path="/abs/x.pdf", content_hash="h", format=DocFormat.PDF)

    s = Source(doc_id="A", filename="a.pdf", rel_path="posters/a.pdf", content_hash="h", format=DocFormat.PDF)
    machine_b = tmp_path / "other_root"
    (machine_b / "posters").mkdir(parents=True)
    (machine_b / "posters" / "a.pdf").write_text("x")
    assert (machine_b / s.rel_path).exists()  # chain survives relocation


def test_note_is_findable_by_its_source_not_only_its_prose(store):
    """The source card (name, date, year, authority tier) is indexed alongside the prose, so a
    query can find a note by its document's name or date."""
    _seed(store)
    assert store.search("2024")               # the year, which appears in no note body
    assert store.search("a.pdf")              # the document's name
    assert store.search("authority low")      # its authority tier
    assert not store.search("2019")           # and nothing it does not say


def test_source_card_refreshes_when_the_source_is_re_put(store):
    """Re-putting a source after its notes are loaded (e.g. with a resolved date) refreshes the
    indexed source card."""
    store.add_source(Source(doc_id="A", filename="a.pdf", rel_path="posters/a.pdf",
                            content_hash="h1", format=DocFormat.PDF, authority=Authority.LOW))
    store.add_nodes([Node(node_id="N1", tier=Tier.PRIMARY, type="trial_result", body=_BODY,
                          source_provenance=SourceLocus(doc_id="A", page=1))])
    assert not store.search("2026")
    store.add_source(Source(doc_id="A", filename="a.pdf", rel_path="posters/a.pdf",
                            content_hash="h1", format=DocFormat.PDF,
                            doc_date=date(2026, 3, 4), authority=Authority.HIGH))
    assert [h.node.node_id for h in store.search("2026")] == ["N1"]


def test_fts_card_column_is_added_to_an_old_store(tmp_path):
    """A `nodes_fts` without the card column is rebuilt on open from `nodes` and `sources`."""
    path = tmp_path / "old.sqlite"
    store = SqliteStore(str(path))
    _seed(store)
    store._conn.execute("DROP TABLE nodes_fts")
    store._conn.execute("CREATE VIRTUAL TABLE nodes_fts USING fts5(node_id UNINDEXED, body, title, summary)")
    store._conn.execute("INSERT INTO nodes_fts (node_id, body, title, summary) VALUES ('N1', ?, 'HR', '')", (_BODY,))
    store._conn.commit()
    store.close()

    reopened = SqliteStore(str(path))
    assert {r["name"] for r in reopened._conn.execute("PRAGMA table_info(nodes_fts)")} >= {"card"}
    assert [h.node.node_id for h in reopened.search("2024")] == ["N1"]
    assert reopened.search("hazard")  # the prose survived the rebuild


def test_aliases_are_indexed_by_entity_and_an_older_store_gains_the_index(tmp_path):
    """A merge deletes and re-points a loser's aliases by entity_id; without this index each
    merge scans the whole alias table."""
    from ekg.store import SqliteStore
    p = tmp_path / "store.sqlite"
    s = SqliteStore(p)
    names = {r[1] for r in s._conn.execute("PRAGMA index_list(aliases)")}
    assert "ix_aliases_entity" in names
    s._conn.execute("DROP INDEX ix_aliases_entity")
    s._conn.commit()
    s.close()
    s = SqliteStore(p)
    assert "ix_aliases_entity" in {r[1] for r in s._conn.execute("PRAGMA index_list(aliases)")}
    s.close()
