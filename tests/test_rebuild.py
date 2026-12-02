"""`--rebuild`: a stage runs as if for the first time, leaves upstream alone, and makes downstream
stale instead of deleting it. One section per stage."""

from __future__ import annotations

from datetime import date

import pytest

from ekg.claims import ClaimsStage
from ekg.core import (
    Authority,
    DatePrecision,
    DateRole,
    DateSource,
    DocFormat,
    Edge,
    EdgeType,
    Entity,
    EntityRef,
    Node,
    Ordinal,
    ResolutionMethod,
    Source,
    SourceLineage,
    SourceLocus,
    TemporalValue,
    Tier,
)
from ekg.core.enums import JournalStatus
from ekg.generate import PageGenerator
from ekg.lineage import adjudicate as adj
from ekg.lint import sweep
from ekg.orchestrate.drivers import run_claims
from ekg.orchestrate.rebuild import marker, prepare_rebuild


def _vt(d: date) -> TemporalValue:
    return TemporalValue(start=d, precision=DatePrecision.DAY, role=DateRole.UPDATED_AT,
                         source=DateSource.CONTENT, confidence=Ordinal.HIGH)


def _note(store, nid, doc, body, d, entity="e1"):
    if store.get_source(doc) is None:
        store.add_source(Source(doc_id=doc, filename=f"{doc}.pdf", rel_path=f"{doc}.pdf",
                                content_hash=doc, format=DocFormat.PDF, doc_date=d,
                                valid_time=_vt(d), authority=Authority.HIGH))
    store.add_nodes([Node(node_id=nid, tier=Tier.PRIMARY, type="trial_result", body=body,
                          entity_refs=[EntityRef(surface="TRIAL-1", entity_type="trial",
                                                 entity_id=entity, resolution=ResolutionMethod.ALIAS)],
                          source_provenance=SourceLocus(doc_id=doc, page=1))])


@pytest.fixture
def built(store, oncology, monkeypatch):
    """Two entities with claims, a page built on one, a lineage relation and a claims journal row."""
    monkeypatch.setattr(adj, "adjudicate", lambda *a, **k: (adj.DISTINCT, ""))  # no model calls
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    store.upsert_entity(Entity(entity_id="e2", type="trial", canonical_name="TRIAL-2"))
    _note(store, "A:n0", "A", "TRIAL-1 OS HR 0.58.", date(2024, 1, 1))
    _note(store, "B:n0", "B", "TRIAL-2 enrolled 300 patients.", date(2025, 1, 1), entity="e2")
    ClaimsStage(store, oncology).run(["e1", "e2"])
    PageGenerator(store, oncology).generate(["e1"])
    store.put_source_lineage(SourceLineage(new_doc_id="B", old_doc_id="A", method="test",
                                           basis="amendment 2 of the same record"))
    store.set_journal("e9", "claims", JournalStatus.QUARANTINED, reason="llm_error")
    return store


def _claims(store):
    return store.query(tier=Tier.DERIVED.value, type="claim")


# --------------------------------------------------------------------------- claims
def test_reset_deletes_what_claims_wrote_and_nothing_else(built):
    s = built
    notes = {n.node_id for n in s.query(tier=Tier.PRIMARY.value)}
    page_edges = s.get_edges(src="page_e1", type=EdgeType.DERIVED_FROM)
    assert _claims(s) and page_edges and s.list_source_lineage()

    counts = s.reset_claims()

    assert not _claims(s) and counts["claims"] == 2
    assert s.get_claims_input("e1") == set() and s.get_claims_input("e2") == set()
    assert s.list_source_lineage() == [] and s.get_journal("e9", "claims") is None
    assert not s.get_edges(type=EdgeType.SUPPORTS)
    # upstream untouched
    assert {n.node_id for n in s.query(tier=Tier.PRIMARY.value)} == notes
    assert s.get_entity("e1") is not None
    # downstream kept: the page and its edges to the claims it was built from
    assert s.get_node("page_e1") is not None
    assert s.get_edges(src="page_e1", type=EdgeType.DERIVED_FROM) == page_edges
    # the source cards no longer carry the lineage clause
    assert not s.search("amendment")


def test_a_rebuild_redoes_every_entity_and_stales_only_pages_whose_claims_changed(
        built, project, oncology):
    """Claim versions are content hashes, so a rebuilt claim that reads the same leaves its page
    fresh; one that reads differently makes the page stale. The page is never deleted."""
    s = built
    assert run_claims(project, store=s, run_label="r1").entities_processed == 0  # nothing changed
    rep = run_claims(project, store=s, run_label="r1", rebuild=True)
    assert rep.entities_processed == 2 and len(_claims(s)) == 2
    assert s.get_artefact(marker("claims")) is None, "a finished rebuild leaves no marker"
    assert "page_e1" not in sweep(s, oncology).stale_pages, "same claims -> the page stays fresh"

    class Reworded:
        def judge(self, notes):
            from ekg.claims.judge import ClaimSpec, ClusterJudgment
            return ClusterJudgment(claims=[ClaimSpec(proposition=f"Reworded: {n.body}",
                                                     support_note_ids=[n.node_id]) for n in notes],
                                   contradictions=[])

    run_claims(project, store=s, judge=Reworded(), run_label="r2", rebuild=True)
    assert "page_e1" in sweep(s, oncology).stale_pages, "changed claims -> the page is stale"
    assert s.get_node("page_e1") is not None


def test_a_stopped_rebuild_resumes_under_its_label_and_a_finished_one_starts_over(built, project):
    s = built
    first = {c.node_id for c in _claims(s)}
    assert prepare_rebuild(s, "claims", "r1")  # the reset ran, then the run stopped
    s.set_journal("e9", "claims", JournalStatus.QUARANTINED, reason="llm_error")
    resumed = run_claims(project, store=s, run_label="r1", rebuild=True)
    assert resumed.entities_processed == 2, "the stopped rebuild carries on"
    assert s.get_journal("e9", "claims") is not None, "a resumed rebuild does not reset again"
    assert s.get_artefact(marker("claims")) is None
    again = run_claims(project, store=s, run_label="r1", rebuild=True)
    assert again.entities_processed == 2 and s.get_journal("e9", "claims") is None, \
        "the same label after a finished rebuild resets again"
    assert {c.node_id for c in _claims(s)} == first


def test_a_rebuild_the_breaker_stopped_keeps_its_marker_and_resumes(built, project, monkeypatch):
    from ekg.claims.stage import ClaimsReport
    from ekg.orchestrate import drivers
    s = built
    run = drivers.ClaimsStage.run
    monkeypatch.setattr(drivers.ClaimsStage, "run",
                        lambda self, ids, workers=1: ClaimsReport(aborted=True))
    run_claims(project, store=s, run_label="r1", rebuild=True)
    assert s.get_artefact(marker("claims")) == "r1", "an aborted run has not finished"
    s.set_journal("e9", "claims", JournalStatus.QUARANTINED, reason="llm_error")
    monkeypatch.setattr(drivers.ClaimsStage, "run", run)
    assert run_claims(project, store=s, run_label="r1", rebuild=True).entities_processed == 2
    assert s.get_journal("e9", "claims") is not None, "the resume did not reset"
    assert s.get_artefact(marker("claims")) is None


def test_a_finished_rebuild_key_does_not_block_a_reset(built, project):
    s = built
    s.set_artefact("rebuild:claims", "r1")
    rep = run_claims(project, store=s, run_label="r1", rebuild=True)
    assert rep.entities_processed == 2 and s.get_journal("e9", "claims") is None
    assert s.get_artefact("rebuild:claims") is None, "the reset deletes the key"


# --------------------------------------------------------------------------- generate
def _answer_on(store, page_id):
    from ekg.core import Edge, Strength
    page = store.get_node(page_id)
    store.add_nodes([Node(node_id="answer_q1", tier=Tier.DERIVED, type="page", title="q",
                          body="An answer built on the page.")])
    store.add_edges([Edge(type=EdgeType.DERIVED_FROM, src="answer_q1", dst=page_id,
                          strength=Strength.MEDIUM, consumed_version=page.version)])


def test_generate_reset_deletes_pages_only(built):
    s = built
    _answer_on(s, "page_e1")
    claims = {c.node_id for c in _claims(s)}
    s.set_journal("e1", "generate", JournalStatus.QUARANTINED, reason="llm_error")
    counts = s.reset_generate()
    assert counts["pages"] == 1 and s.get_node("page_e1") is None
    assert s.get_journal("e1", "generate") is None
    assert {c.node_id for c in _claims(s)} == claims, "upstream claims untouched"
    assert s.get_node("answer_q1") is not None, "a query answer is not a generate output"
    assert s.get_edges(src="answer_q1", type=EdgeType.DERIVED_FROM), "kept, so the answer sees it"


def test_generate_rebuild_rewrites_pages_and_stales_the_answers_built_on_them(built, project):
    from ekg.orchestrate.drivers import run_generate
    from ekg.query.query import is_answer_stale

    s = built
    _answer_on(s, "page_e1")
    assert run_generate(project, store=s, run_label="g1").generated == 1  # only e2 lacked a page
    before = s.get_node("page_e1").version
    rep = run_generate(project, store=s, run_label="g2", rebuild=True)
    assert rep.generated == 2, "every entity with claims gets its page written again"
    assert s.get_artefact(marker("generate")) is None
    assert run_generate(project, store=s, run_label="g2", rebuild=True).generated == 2, \
        "a second rebuild under the same label writes every page again"
    # Page versions are content hashes: the same page leaves the answer fresh, a different
    # one makes it stale. Either way the answer is kept.
    assert s.get_node("answer_q1") is not None
    assert is_answer_stale(s, s.get_node("answer_q1")) == (s.get_node("page_e1").version != before)
    s.delete_node("page_e1")
    assert is_answer_stale(s, s.get_node("answer_q1")), "a vanished page stales its answer"


# --------------------------------------------------------------------------- ingest
def _ingested(project, n=3):
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from _fakes import FakeExtractLLM, write_doc
    from ekg.orchestrate import run_decode, run_ingest

    for i in range(n):
        write_doc(project.sources_dir, f"poster-{i:02d}.md", f"TRIAL-{i} hazard ratio 0.58 body text.")
    run_decode(project, workers=1)
    note = [{"body": "TRIAL-X OS HR 0.58.", "page": 1,
             "entity_refs": [{"surface": "TRIAL-X", "entity_type": "trial"}]}]
    assert run_ingest(project, extract_llm=FakeExtractLLM(note)).ok == n
    return run_ingest, FakeExtractLLM, note


def test_ingest_rebuild_re_extracts_every_document(project):
    run_ingest, Fake, note = _ingested(project)
    assert run_ingest(project, extract_llm=Fake(note)).skipped == 3, "unchanged -> skipped"
    llm = Fake([{**note[0], "body": "TRIAL-X OS HR 0.61."}])
    rep = run_ingest(project, extract_llm=llm, run_label="i1", rebuild=True)
    assert rep.ok == 3 and rep.skipped == 0
    s = project.open_store()
    try:
        bodies = {n.body for n in s.query(tier=Tier.PRIMARY.value)}
        assert bodies == {"TRIAL-X OS HR 0.61."}, "the old notes are gone, the new ones written"
        assert s.get_artefact(marker("ingest")) is None
        assert s.get_journal(s.query(tier=Tier.PRIMARY.value)[0].source_provenance.doc_id,
                             "decode") is not None, "decode's journal is upstream and stays"
    finally:
        s.close()
    again = run_ingest(project, extract_llm=llm, run_label="i1", rebuild=True)
    assert again.ok == 3 and again.skipped == 0, "a second rebuild under the same label resets"


def test_ingest_rebuild_with_a_selection_resets_only_those_documents(project):
    from ekg.orchestrate.drivers import discover
    run_ingest, Fake, note = _ingested(project)
    first = sorted(discover(project.sources_dir))[:1]
    llm = Fake([{**note[0], "body": "TRIAL-X OS HR 0.61."}])
    rep = run_ingest(project, first, extract_llm=llm, run_label="i1", rebuild=True)
    assert rep.ok == 1
    s = project.open_store()
    try:
        bodies = sorted(n.body for n in s.query(tier=Tier.PRIMARY.value))
        assert bodies == ["TRIAL-X OS HR 0.58.", "TRIAL-X OS HR 0.58.", "TRIAL-X OS HR 0.61."]
    finally:
        s.close()


def test_ingest_reset_leaves_claims_to_go_stale(store, oncology):
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    _note(store, "A:n0", "A", "TRIAL-1 OS HR 0.58.", date(2024, 1, 1))
    ClaimsStage(store, oncology).run(["e1"])
    from ekg.claims.stage import claims_stale_for_entity
    store.reset_ingest(["A"])
    assert _claims(store), "claims are downstream: kept"
    _note(store, "A:n0", "A", "TRIAL-1 OS HR 0.61.", date(2024, 1, 1))
    assert claims_stale_for_entity(store, "e1")


# --------------------------------------------------------------------------- resolve
def test_resolve_reset_unlinks_every_mention_and_keeps_the_notes(store):
    from ekg.store.base import HarmonizeDecision
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    _note(store, "A:n0", "A", "TRIAL-1 OS HR 0.58.", date(2024, 1, 1))
    store.put_harmonize_decision(HarmonizeDecision(cluster_key="k", entity_type="trial",
                                                   member_ids=["e1"], verdict={}, status="auto"))
    counts = store.reset_resolve()
    assert counts["entities"] == 1 and counts["node_entity_refs"] == 1
    assert store.get_entity("e1") is None
    assert store.get_node("A:n0") is not None, "notes are upstream"
    assert [r.surface for r in store.get_unresolved_refs()] == ["TRIAL-1"]
    assert store.get_harmonize_decision("k") is not None, "harmonize's cache is downstream"


def test_resolve_rebuild_links_the_same_mentions_to_the_same_ids(project):
    from ekg.orchestrate.drivers import run_resolve
    _ingested(project)
    run_resolve(project, vocabularies={}, allow_missing_vocab=True, run_label="r0")
    s = project.open_store()
    try:
        before = {(r[0], r[1]) for r in s._conn.execute("SELECT node_id, entity_id FROM node_entity_refs")}
    finally:
        s.close()
    run_resolve(project, vocabularies={}, allow_missing_vocab=True, run_label="r1", rebuild=True)
    s = project.open_store()
    try:
        after = {(r[0], r[1]) for r in s._conn.execute("SELECT node_id, entity_id FROM node_entity_refs")}
        assert after == before and after, "ids are minted from the surface, so they come back the same"
        assert s.get_artefact(marker("resolve")) is None
    finally:
        s.close()


def test_harmonize_merges_an_approved_cluster_again_when_it_comes_back(store):
    """After a resolve rebuild an approved cluster returns unmerged under the same key; harmonize
    re-applies the human's approval from its cache, without asking the model."""
    from test_harmonize import _CountingLLM, _ent, _note as _hnote, _profile
    from ekg.harmonize import approve_review, block, entity_facts, run_harmonize
    from ekg.harmonize.stage import cluster_key

    def two():
        _ent(store, "A1", "acme drug", typ="asset", aliases=["AD"])
        _ent(store, "A2", "acme drug (AD)", typ="asset", aliases=["AD"])
        _hnote(store, "N1", "acme drug", "A1")
        _hnote(store, "N2", "acme drug (AD)", "A2")

    two()
    run_harmonize(store, _profile(), llm=_CountingLLM("medium"), apply=True)  # deferred to review
    key = cluster_key(block(entity_facts(store))[0])
    assert approve_review(store, key) == 1 and store.get_entity("A2") is None

    store.reset_resolve()
    store.delete_node("N1")
    store.delete_node("N2")
    two()  # as a rebuilt resolve would leave it: both entities, unmerged
    llm = _CountingLLM("medium")
    rep = run_harmonize(store, _profile(), llm=llm, apply=True)
    assert llm.calls == 0, "a cache hit"
    assert rep.applied_merges == 1 and store.get_entity("A2") is None
    assert "human-approved" in (store.get_entity("A1").resolver_provenance or "")


# --------------------------------------------------------------------------- decode (+ text hash)
def test_ingest_redoes_a_document_whose_decoded_text_changed(project):
    """The bytes are the same, but decode now records different text: the notes read the old
    text, so ingest extracts the document again. A NULL hash on either side (a store from before
    the column) compares the bytes only."""
    run_ingest, Fake, note = _ingested(project, n=2)
    s = project.open_store()
    try:
        doc = sorted(r[0] for r in s._conn.execute("SELECT doc_id FROM sources"))[0]
        assert s.get_source(doc).text_hash, "decode records the text it wrote"
        assert {r[0] for r in s._conn.execute("SELECT source_text_hash FROM nodes")} == \
            {s.get_source(d).text_hash for d in [r[0] for r in s._conn.execute("SELECT doc_id FROM sources")]}
        s._conn.execute("UPDATE sources SET text_hash='other' WHERE doc_id=?", (doc,))
        s._conn.commit()
    finally:
        s.close()
    rep = run_ingest(project, extract_llm=Fake(note))
    assert rep.ok == 1 and rep.skipped == 1
    s = project.open_store()
    try:
        s._conn.execute("UPDATE sources SET text_hash=NULL")
        s._conn.execute("UPDATE nodes SET source_text_hash='stale'")
        s._conn.commit()
    finally:
        s.close()
    assert run_ingest(project, extract_llm=Fake(note)).skipped == 2, "unknown text -> bytes decide"


def test_decode_rebuild_redecodes_and_ingest_skips_unchanged_text(project):
    from ekg.orchestrate import run_decode
    run_ingest, Fake, note = _ingested(project, n=2)
    s = project.open_store()
    try:
        doc = sorted(r[0] for r in s._conn.execute("SELECT doc_id FROM sources"))[0]
        s.set_journal(doc, "gigo", JournalStatus.OK, reason="reviewed_keep")
        notes_before = {n.node_id for n in s.query(tier=Tier.PRIMARY.value)}
    finally:
        s.close()
    assert run_decode(project, workers=1).skipped == 2, "unchanged -> skipped"
    rep = run_decode(project, workers=1, run_label="d1", rebuild=True)
    assert rep.ok == 2 and rep.skipped == 0
    s = project.open_store()
    try:
        assert s.get_artefact(marker("decode")) is None
        assert (s.get_journal(doc, "gigo").reason or "") != "reviewed_keep", "the ruling is erased"
        assert {n.node_id for n in s.query(tier=Tier.PRIMARY.value)} == notes_before, \
            "notes are downstream: kept"
    finally:
        s.close()
    assert run_ingest(project, extract_llm=Fake(note)).skipped == 2, "same text -> nothing to redo"
    again = run_decode(project, workers=1, run_label="d1", rebuild=True)
    assert again.ok == 2 and again.skipped == 0, "a second rebuild under the same label resets"


# --------------------------------------------------------------------------- harmonize (+ merge record)
def _tables(store):
    q = lambda sql: sorted(tuple(r) for r in store._conn.execute(sql))
    return (q("SELECT entity_id, type, canonical_name, aliases, resolver_provenance FROM entities"),
            q("SELECT node_id, ref_index, entity_id FROM node_entity_refs"),
            q("SELECT entity_type, normalized_surface, entity_id, provenance FROM aliases"))


def _three(store):
    from ekg.core import AliasEntry
    from test_harmonize import _ent, _note as _hnote
    for eid, name, alias in (("A1", "acme drug", "ad"), ("A2", "acme drug (AD)", "acme"),
                             ("A3", "acme-drug", "ad")):
        _ent(store, eid, name, typ="asset", aliases=[alias], prov="alias-db")
        store.upsert_alias(AliasEntry(entity_type="asset", normalized_surface=alias, entity_id=eid,
                                      provenance="alias-db"))
        _hnote(store, f"N{eid}", name, eid)


def test_a_merge_is_recorded_and_undone_exactly(store):
    _three(store)
    before = _tables(store)
    store.merge_entity("A2", "A1", provenance="harmonize:high:same drug", run_label="h1")
    row = store._conn.execute("SELECT loser_id, survivor_id, run_label FROM entity_merges").fetchone()
    assert tuple(row) == ("A2", "A1", "h1")
    assert store.get_entity("A1").resolver_provenance.endswith("#m1"), "the merge is tagged"
    assert store.unrecorded_merges() == 0
    assert store.undo_merges() == 1
    assert _tables(store) == before
    assert not store._conn.execute("SELECT 1 FROM entity_merges").fetchone()


def test_a_chain_of_merges_is_undone_newest_first(store):
    _three(store)
    before = _tables(store)
    store.merge_entity("A2", "A1", provenance="harmonize:high:x")
    store.merge_entity("A1", "A3", provenance="harmonize:high:y")   # the survivor is merged on
    assert store.get_entity("A1") is None and store.get_entity("A2") is None
    assert store.undo_merges() == 2
    assert _tables(store) == before


_PAGE_TABLES = ("nodes", "node_refs", "node_entity_refs", "nodes_fts", "node_vectors", "edges")


def _rows(store):
    """Every row of the tables a page has rows in, for byte-for-byte comparison."""
    return {t: sorted(tuple(r) for r in store._conn.execute(f"SELECT * FROM {t}")) for t in _PAGE_TABLES}


def _page(store, eid, name, *, answer=False):
    """A claim and the page `generate` would write for `eid`, with a vector; with `answer`, also a
    filed answer built on the page."""
    from ekg.store import NodeVectors
    claim = Node(node_id=f"claim_{eid}_0", tier=Tier.DERIVED, type="claim", body=f"{name} claim",
                 entity_refs=[EntityRef(surface=name, entity_type="asset", entity_id=eid)])
    page = Node(node_id=f"page_{eid}", tier=Tier.DERIVED, type="page", title=name, body=f"{name} page",
                entity_refs=[EntityRef(surface=name, entity_type="asset", entity_id=eid,
                                       resolution=ResolutionMethod.ALIAS)])
    store.add_nodes([claim])
    store.add_nodes([page], vectors=NodeVectors(model="m@2", dim=2, by_node={page.node_id: [0.6, 0.8]}))
    store.add_edges([Edge(type=EdgeType.DERIVED_FROM, src=page.node_id, dst=claim.node_id,
                          consumed_version=claim.version)])
    if answer:
        # a filed answer is an anchorless page (`query.file_answer`)
        store.add_nodes([Node(node_id=f"answer_{eid}", tier=Tier.DERIVED, type="page", body="a")])
        store.add_edges([Edge(type=EdgeType.DERIVED_FROM, src=f"answer_{eid}", dst=page.node_id)])


def test_a_merge_deletes_the_losers_page_and_its_edges(store):
    _three(store)
    _page(store, "A2", "acme drug (AD)", answer=True)
    store.merge_entity("A2", "A1", provenance="harmonize:high:same drug")
    assert store.get_node("page_A2") is None
    assert store.pages_of("A1") == [] and store.pages_of("A2") == []
    for t in _PAGE_TABLES[1:5]:
        assert not store._conn.execute(f"SELECT 1 FROM {t} WHERE node_id='page_A2'").fetchone(), t
    assert store.get_edges(src="page_A2") == []
    # the answer built on the page keeps its edge, so it reads as stale, as after `delete_node`
    assert [e.src for e in store.get_edges(dst="page_A2")] == ["answer_A2"]
    # the loser's claim still moves to the survivor; `claims` rebuilds it there
    assert store.get_node("claim_A2_0").entity_refs[0].entity_id == "A1"


def test_undo_puts_the_losers_page_back_byte_for_byte(store):
    _three(store)
    _page(store, "A2", "acme drug (AD)", answer=True)
    _page(store, "A3", "acme-drug")
    before = _rows(store), _tables(store)
    store.merge_entity("A2", "A1", provenance="harmonize:high:x")
    store.merge_entity("A1", "A3", provenance="harmonize:high:y")
    assert store.get_node("page_A2") is None and store.get_node("page_A3") is not None
    assert store.undo_merges() == 2
    assert (_rows(store), _tables(store)) == before


def test_a_merge_leaves_the_survivors_own_page_alone(store):
    _three(store)
    _page(store, "A1", "acme drug")
    _page(store, "A2", "acme drug (AD)")
    survivor_page = {t: [r for r in rows if "page_A1" in r] for t, rows in _rows(store).items()}
    store.merge_entity("A2", "A1", provenance="harmonize:high:x")
    assert {t: [r for r in rows if "page_A1" in r] for t, rows in _rows(store).items()} == survivor_page
    assert store.pages_of("A1") == ["page_A1"]


def test_a_loser_without_a_page_still_merges(store):
    _three(store)
    _page(store, "A1", "acme drug")
    store.merge_entity("A2", "A1", provenance="harmonize:high:x")
    assert store.get_entity("A2") is None and store.get_node("page_A1") is not None
    (raw,) = store._conn.execute("SELECT removed_pages FROM entity_merges").fetchone()
    assert raw is None
    assert store.undo_merges() == 1 and store.get_entity("A2") is not None


def test_an_older_merge_record_gains_the_pages_column_and_still_undoes(tmp_path):
    """A store whose `entity_merges` predates `removed_pages` opens with the column added, NULL
    on its rows, and those merges undo as before."""
    from ekg.store import SqliteStore
    path = tmp_path / "old.sqlite"
    s = SqliteStore(path)
    _three(s)
    before = _tables(s)
    s.merge_entity("A2", "A1", provenance="harmonize:high:x")
    s._conn.execute("ALTER TABLE entity_merges DROP COLUMN removed_pages")
    s._conn.commit()
    s.close()
    s = SqliteStore(path)
    assert s._conn.execute("SELECT removed_pages FROM entity_merges").fetchone()[0] is None
    assert s.undo_merges() == 1 and _tables(s) == before
    s.close()


def test_harmonize_reset_refuses_a_merge_made_before_merges_were_recorded(store):
    from ekg.store.base import HarmonizeDecision
    _three(store)
    store._conn.execute("UPDATE entities SET resolver_provenance='alias-db | harmonize:high:old' "
                        "WHERE entity_id='A1'")
    store.put_harmonize_decision(HarmonizeDecision(cluster_key="k", entity_type="asset",
                                                   member_ids=["A1"], verdict={}, status="approved"))
    before = _tables(store)
    with pytest.raises(ValueError, match="resolve --rebuild"):
        store.reset_harmonize()
    assert _tables(store) == before and store.get_harmonize_decision("k") is not None


def test_harmonize_rebuild_undoes_merges_and_decides_again(store, project):
    from test_harmonize import _CountingLLM
    from ekg.harmonize import list_review_items
    from ekg.orchestrate.drivers import run_harmonize
    _three(store)
    before = _tables(store)
    first = run_harmonize(project, store=store, llm=_CountingLLM("high"), apply=True, run_label="h1")
    assert first.applied_merges >= 1
    merged = _tables(store)
    assert merged != before
    llm = _CountingLLM("medium")  # this time the model is unsure: nothing auto-applies
    rep = run_harmonize(project, store=store, llm=llm, apply=True, run_label="h2", rebuild=True)
    assert llm.calls >= 1, "the cached decisions are gone, so the model is asked again"
    assert rep.applied_merges == 0 and _tables(store) == before, "back to resolve's entities"
    assert list_review_items(store, status="pending"), "the new run's decisions await review"
    assert store.get_artefact(marker("harmonize")) is None
    llm = _CountingLLM("medium")
    run_harmonize(project, store=store, llm=llm, apply=True, run_label="h2", rebuild=True)
    assert llm.calls >= 1, "a second rebuild under the same label decides every cluster again"


def test_resolve_reset_drops_the_merge_record(store):
    _three(store)
    store.merge_entity("A2", "A1", provenance="harmonize:high:x")
    assert store.reset_resolve()["entity_merges"] == 1


def test_a_tag_whose_record_is_gone_counts_as_unrecorded(store):
    """A store rebuilt from a dump keeps the provenance tags but not the record."""
    _three(store)
    store.merge_entity("A2", "A1", provenance="harmonize:high:x")
    assert store.unrecorded_merges() == 0
    store._conn.execute("DELETE FROM entity_merges")
    assert store.unrecorded_merges() == 1
