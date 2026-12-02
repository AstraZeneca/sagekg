"""Last seen: a claim only a declared-replaced document carried (`ekg/query/last_seen.py`).

Made-up documents only: monthly Drug X issues, where each issue replaces the one before.
"""

from datetime import date

from ekg.core import (
    LINEAGE_DECLARED, DatePrecision, DateRole, DateSource, DocFormat, Edge, EdgeType, Node, Ordinal,
    Source, SourceLineage, SourceLocus, Strength, TemporalValue, Tier,
)
from ekg.query.last_seen import last_seen


def _issue(store, doc: str, month: int):
    store.add_source(Source(
        doc_id=doc, filename=f"{doc}.pptx", rel_path=f"{doc}.pptx", content_hash=doc, format=DocFormat.PPTX,
        valid_time=TemporalValue(start=date(2026, month, 5), precision=DatePrecision.DAY,
                                 role=DateRole.UPDATED_AT, source=DateSource.CONTENT,
                                 confidence=Ordinal.HIGH)))


def _claim(store, cid: str, *docs: str) -> Node:
    """A claim resting on one note in each of `docs`."""
    for doc in docs:
        store.add_nodes([Node(node_id=f"{doc}:{cid}", tier=Tier.PRIMARY, type="note", body=cid,
                              source_provenance=SourceLocus(doc_id=doc))])
    claim = Node(node_id=cid, tier=Tier.DERIVED, type="claim", proposition=f"Drug X {cid}.", body=cid)
    store.add_nodes([claim])
    store.add_edges([Edge(type=EdgeType.DERIVED_FROM, src=cid, dst=f"{doc}:{cid}", strength=Strength.MEDIUM)
                     for doc in docs])
    return store.get_node(cid)


def _replaces(store, new: str, old: str, method: str = LINEAGE_DECLARED):
    store.put_source_lineage(SourceLineage(new_doc_id=new, old_doc_id=old,
                                           relation="revises",
                                           method=method))


def _series(store):
    for doc, month in (("jan", 1), ("feb", 2), ("mar", 3), ("memo", 2)):
        _issue(store, doc, month)
    _replaces(store, "feb", "jan")
    _replaces(store, "mar", "feb")


def test_a_claim_only_the_old_issue_carried_is_last_seen(store):
    _series(store)
    claim = _claim(store, "c1", "jan")
    seen = last_seen(store, [claim])["c1"]
    assert (seen.doc_id, seen.filename, seen.when, seen.replaced_by, seen.replaced_by_filename) == (
        "jan", "jan.pptx", date(2026, 1, 5), "feb", "feb.pptx")


def test_a_claim_the_new_issue_repeats_is_current(store):
    _series(store)
    assert last_seen(store, [_claim(store, "c1", "jan", "mar")]) == {}


def test_a_claim_another_document_also_states_is_current(store):
    _series(store)
    assert last_seen(store, [_claim(store, "c1", "jan", "memo")]) == {}


def test_along_a_chain_the_newest_issue_that_carried_it_is_named(store):
    _series(store)
    claims = [_claim(store, "c1", "jan", "feb"), _claim(store, "c2", "feb"), _claim(store, "c3", "mar")]
    seen = last_seen(store, claims)
    assert sorted(seen) == ["c1", "c2"]
    assert (seen["c1"].doc_id, seen["c1"].replaced_by) == ("feb", "mar")
    assert (seen["c2"].doc_id, seen["c2"].replaced_by) == ("feb", "mar")


def test_a_superseded_claim_is_superseded_not_last_seen(store):
    _series(store)
    old, new = _claim(store, "c1", "jan"), _claim(store, "c2", "mar")
    store.add_edges([Edge(type=EdgeType.SUPERSEDES, src=new.node_id, dst=old.node_id, strength=Strength.HIGH)])
    assert last_seen(store, [old, new]) == {}


def test_a_revision_the_engine_inferred_retires_nothing(store):
    for doc, month in (("jan", 1), ("feb", 2)):
        _issue(store, doc, month)
    _replaces(store, "feb", "jan", method="llm_adjudicated")
    assert last_seen(store, [_claim(store, "c1", "jan")]) == {}


def test_the_marker_names_both_documents_and_the_text_the_old_one(store):
    _series(store)
    seen = last_seen(store, [_claim(store, "c1", "jan")])["c1"]
    assert seen.marker() == "last_seen:jan>feb"
    assert str(seen) == "Last seen in jan.pptx, 2026-01-05"


def test_the_newest_declaration_wins_by_real_time_not_by_its_text(store):
    """10:30 at +02:00 is earlier than 09:00 UTC, though it sorts later as text."""
    from datetime import datetime, timedelta, timezone
    for doc, month in (("jan", 1), ("feb", 2), ("memo", 2)):
        _issue(store, doc, month)
    store.put_source_lineage(SourceLineage(new_doc_id="feb", old_doc_id="jan", relation="revises",
                                           method=LINEAGE_DECLARED,
                                           decided_at=datetime(2026, 2, 1, 9, tzinfo=timezone.utc)))
    plus_two = timezone(timedelta(hours=2))
    store.put_source_lineage(SourceLineage(new_doc_id="memo", old_doc_id="jan", relation="revises",
                                           method=LINEAGE_DECLARED,
                                           decided_at=datetime(2026, 2, 1, 10, 30, tzinfo=plus_two)))
    assert last_seen(store, [_claim(store, "c1", "jan")])["c1"].replaced_by == "feb"


def _undated(store, doc: str):
    store.add_source(Source(doc_id=doc, filename=f"{doc}.pptx", rel_path=f"{doc}.pptx",
                            content_hash=doc, format=DocFormat.PPTX))


def test_the_end_of_the_chain_wins_over_an_older_dated_issue(store):
    # B replaces A, C replaces B; B has no date. B states the claim, so it was last seen there.
    _issue(store, "a", 1)
    _undated(store, "b")
    _issue(store, "c", 3)
    _replaces(store, "b", "a")
    _replaces(store, "c", "b")
    seen = last_seen(store, [_claim(store, "x", "a", "b")])["x"]
    assert (seen.doc_id, seen.replaced_by) == ("b", "c")


def test_a_same_day_reissue_wins_whatever_its_id(store):
    _issue(store, "z_orig", 2)
    _issue(store, "a_fix", 2)          # same date, the smaller doc_id
    _issue(store, "next", 3)
    _replaces(store, "a_fix", "z_orig")
    _replaces(store, "next", "a_fix")
    assert last_seen(store, [_claim(store, "x", "z_orig", "a_fix")])["x"].doc_id == "a_fix"


def test_a_declared_cycle_falls_back_to_the_date(store):
    _issue(store, "p", 1)
    _issue(store, "q", 2)
    _replaces(store, "q", "p")
    _replaces(store, "p", "q")
    assert last_seen(store, [_claim(store, "x", "p", "q")])["x"].doc_id == "q"
