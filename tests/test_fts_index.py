"""`nodes_fts` rows are addressed through the `c0` index, never by scanning the FTS table.

`nodes_fts.node_id` is UNINDEXED, so `WHERE node_id=?` reads every row; one such statement per
note made a write grow with the store. Every write-path statement now goes through
`_FTS_ROW`/`_FTS_ROWS`, which an index on `nodes_fts_content(c0)` serves.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from ekg.core import Authority, DocFormat, Node, Source, SourceLocus, Tier
from ekg.store import SqliteStore
from ekg.store import sqlite_store as ss


def _source(doc_id: str, **kw) -> Source:
    return Source(doc_id=doc_id, filename=f"{doc_id}.pdf", rel_path=f"x/{doc_id}.pdf",
                  content_hash=f"h_{doc_id}", format=DocFormat.PDF,
                  authority=kw.pop("authority", Authority.LOW), **kw)


def _note(node_id: str, doc_id: str, body: str, type_: str = "fact") -> Node:
    return Node(node_id=node_id, tier=Tier.PRIMARY, type=type_, body=body,
                source_provenance=SourceLocus(doc_id=doc_id, page=1))


def _fts(store: SqliteStore) -> dict[str, int]:
    out: dict[str, int] = {}
    for (nid,) in store._conn.execute("SELECT c0 FROM nodes_fts_content"):
        out[nid] = out.get(nid, 0) + 1
    return out


def _consistent(store: SqliteStore) -> None:
    """One FTS row per node, none for a node that is gone."""
    fts = _fts(store)
    nodes = {r[0] for r in store._conn.execute("SELECT node_id FROM nodes")}
    assert set(fts) == nodes
    assert all(n == 1 for n in fts.values())


def _two_docs(store: SqliteStore) -> None:
    for d in ("A", "B"):
        store.add_source(_source(d))
        store.add_nodes([_note(f"{d}{i}", d, f"alpha {d} note {i}") for i in range(3)])


def test_the_index_exists_on_a_new_store(store):
    names = {r[0] for r in store._conn.execute(
        "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='nodes_fts_content'")}
    assert "ix_nodes_fts_content_node" in names


def test_the_index_is_rebuilt_after_the_card_migration(tmp_path):
    path = tmp_path / "old.sqlite"
    store = SqliteStore(str(path))
    _two_docs(store)
    store._conn.execute("DROP TABLE nodes_fts")  # drops the shadow tables and the index too
    store._conn.execute("CREATE VIRTUAL TABLE nodes_fts USING fts5(node_id UNINDEXED, body, title, summary)")
    store._conn.commit()
    store.close()
    reopened = SqliteStore(str(path))
    assert reopened._conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name='ix_nodes_fts_content_node'").fetchone()
    _consistent(reopened)


def test_no_write_path_statement_scans_nodes_fts(store):
    """`EXPLAIN QUERY PLAN` shows `INDEX 0:` for a full FTS scan and `INDEX 0:=` for a rowid
    lookup; every statement that addresses rows by node must give the second."""
    stmts = [
        (f"DELETE FROM nodes_fts WHERE {ss._FTS_ROW}", ("x",)),
        ("DELETE FROM nodes_fts WHERE "
         + ss._FTS_ROWS.replace("{nodes}", "SELECT node_id FROM nodes WHERE doc_id=?"), ("A",)),
        ("UPDATE nodes_fts SET card=? WHERE "
         + ss._FTS_ROWS.replace("{nodes}", "SELECT node_id FROM nodes WHERE doc_id=?"), ("c", "A")),
        ("SELECT * FROM nodes_fts WHERE " + ss._FTS_ROWS.replace("{nodes}", "?,?"), ("x", "y")),
    ]
    for sql, params in stmts:
        plan = " | ".join(r[3] for r in store._conn.execute(f"EXPLAIN QUERY PLAN {sql}", params))
        assert re.search(r"VIRTUAL TABLE INDEX 0:(?!=)", plan) is None, (sql, plan)
        assert "ix_nodes_fts_content_node" in plan, (sql, plan)


def test_no_store_statement_filters_nodes_fts_by_node_id():
    src = Path(ss.__file__).read_text()
    assert not re.search(r"nodes_fts\s+WHERE\s+node_id", src)
    assert not re.search(r"nodes_fts\s+SET\s+card=\?\s+WHERE\s+node_id", src)


def test_rewriting_a_node_keeps_one_row_with_the_new_text(store):
    store.add_source(_source("A"))
    store.add_nodes([_note("N1", "A", "old wording zebra")])
    store.add_nodes([_note("N1", "A", "new wording giraffe")])
    assert _fts(store) == {"N1": 1}
    assert not store.search("zebra")
    assert [h.node.node_id for h in store.search("giraffe")] == ["N1"]


def test_delete_doc_and_delete_node_remove_their_rows(store):
    _two_docs(store)
    store.delete_doc("A")
    _consistent(store)
    assert not [h for h in store.search("alpha") if h.node.node_id.startswith("A")]
    store.delete_node("B1")
    _consistent(store)
    assert {h.node.node_id for h in store.search("alpha")} == {"B0", "B2"}


def test_bulk_resets_remove_their_rows(store):
    _two_docs(store)
    store.add_nodes([Node(node_id="claim_1", tier=Tier.DERIVED, type="claim", body="alpha claim"),
                     Node(node_id="page_x", tier=Tier.DERIVED, type="page", body="alpha page")])
    store.reset_claims()
    _consistent(store)
    store.reset_generate()
    _consistent(store)
    store.reset_ingest(["A"])
    _consistent(store)
    assert {h.node.node_id for h in store.search("alpha")} == {"B0", "B1", "B2"}


def test_card_refresh_reaches_every_note_of_the_doc_and_only_those(store):
    _two_docs(store)
    store.add_source(_source("A", authority=Authority.HIGH, doc_date=date(2031, 1, 2)))
    assert {h.node.node_id for h in store.search("2031")} == {"A0", "A1", "A2"}
    _consistent(store)


def test_purge_source_removes_rows_and_refreshes_partners(store):
    _two_docs(store)
    store.purge_source("A")
    _consistent(store)
    assert {h.node.node_id for h in store.search("alpha")} == {"B0", "B1", "B2"}


def test_search_is_unchanged_by_the_index(tmp_path):
    """The same store answers the same queries with and without the index."""
    store = SqliteStore(str(tmp_path / "s.sqlite"))
    _two_docs(store)
    queries = ("alpha", "note", "A", "B")
    with_index = [[h.node.node_id for h in store.search(q)] for q in queries]
    store._conn.execute("DROP INDEX ix_nodes_fts_content_node")
    without = [[h.node.node_id for h in store.search(q)] for q in queries]
    assert with_index == without
