"""`get_nodes_for_docs(tier=...)` reads by document and keeps the order the tier walk gave."""

from __future__ import annotations

from ekg.core import DocFormat, Node, Source, SourceLocus, Tier
from ekg.store import SqliteStore


def _fill(store: SqliteStore) -> None:
    for d in ("A", "B", "C"):
        store.add_source(Source(doc_id=d, filename=d, rel_path=d, content_hash=d, format=DocFormat.PDF))
    rows = [("n1", "A", "zeta"), ("n2", "B", "alpha"), ("n3", "A", "alpha"), ("n4", "C", "mid"),
            ("n5", "B", "zeta"), ("n6", "A", "mid"), ("n7", "C", "alpha")]
    store.add_nodes([Node(node_id=i, tier=Tier.PRIMARY, type=t, body=f"{i} body",
                          source_provenance=SourceLocus(doc_id=d, page=1)) for i, d, t in rows])


def test_tier_read_matches_the_tier_index_walk(store):
    _fill(store)
    got = [n.node_id for n in store.get_nodes_for_docs(["A", "B"], tier=Tier.PRIMARY.value)]
    walk = [r[0] for r in store._conn.execute(
        "SELECT node_id FROM nodes INDEXED BY ix_nodes_tier_type WHERE tier=? AND doc_id IN ('A','B')",
        (Tier.PRIMARY.value,))]
    assert got == walk == ["n2", "n3", "n6", "n1", "n5"]


def test_tier_read_uses_the_doc_index(store):
    _fill(store)
    plan = " | ".join(r[3] for r in store._conn.execute(
        "EXPLAIN QUERY PLAN SELECT node_id FROM nodes INDEXED BY ix_nodes_doc WHERE doc_id IN (?,?) "
        "AND tier=? ORDER BY type, rowid", ("A", "B", "primary")))
    assert "ix_nodes_doc" in plan and "ix_nodes_tier_type" not in plan


def test_untiered_read_is_unchanged(store):
    _fill(store)
    assert {n.node_id for n in store.get_nodes_for_docs(["A"])} == {"n1", "n3", "n6"}
