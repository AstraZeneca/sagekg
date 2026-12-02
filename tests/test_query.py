"""Query and the compounding loop: a filed answer's provenance is the primary notes it used
(not the derived pages), so a note correction or a vanished endpoint invalidates it."""

from __future__ import annotations

from datetime import date

from ekg.claims import ClaimsStage
from ekg.core import (
    Authority,
    Confidence,
    DocFormat,
    Edge,
    EdgeType,
    Entity,
    EntityRef,
    Node,
    ResolutionMethod,
    Source,
    SourceLocus,
    Strength,
    Tier,
)
from ekg.generate import PageGenerator
from ekg.query import answer, apply_correction, is_answer_stale
from ekg.query.query import answer_node_id


def _kb(store, oncology):
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    store.add_source(Source(doc_id="A", filename="a", rel_path="a", content_hash="a",
                            format=DocFormat.PDF, doc_date=date(2024, 1, 1), authority=Authority.LOW))
    store.add_nodes([Node(node_id="N1", tier=Tier.PRIMARY, type="trial_result",
                          body="TRIAL-1 OS HR 0.58.",
                          entity_refs=[EntityRef(surface="TRIAL-1", entity_type="trial",
                                                 entity_id="e1", resolution=ResolutionMethod.ALIAS)],
                          source_provenance=SourceLocus(doc_id="A", page=1))])
    ClaimsStage(store, oncology).run(["e1"])
    PageGenerator(store, oncology).generate(["e1"])


def _ruled_pair(store):
    """Two claims where 200 mg supersedes 300 mg, with a written basis. Worded so a query for one
    half does not lexically match the other."""
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    for doc, day in (("A", date(2019, 3, 14)), ("B", date(2021, 6, 2))):
        store.add_source(Source(doc_id=doc, filename=doc.lower(), rel_path=doc.lower(),
                                content_hash=doc.lower(), format=DocFormat.PDF, doc_date=day,
                                authority=Authority.MEDIUM))
    ref = [EntityRef(surface="TRIAL-1", entity_type="trial", entity_id="e1",
                     resolution=ResolutionMethod.ALIAS)]
    store.add_nodes([
        Node(node_id="c_old", tier=Tier.DERIVED, type="claim", entity_refs=ref,
             body="The dose is three hundred milligrams once daily.",
             proposition="The dose is three hundred milligrams once daily.",
             confidence=Confidence.LOW, contested=True),
        Node(node_id="c_new", tier=Tier.DERIVED, type="claim", entity_refs=ref,
             body="The dosage is two hundred mg taken every morning.",
             proposition="The dosage is two hundred mg taken every morning.",
             confidence=Confidence.MEDIUM),
    ])
    store.add_edges([Edge(type=EdgeType.SUPERSEDES, src="c_new", dst="c_old",
                          strength=Strength.HIGH,
                          provenance="the later revision of this document replaced the earlier "
                                     "statement")])


def test_adjudication_closure_reaches_the_model_from_either_side(store, oncology, project):
    """When retrieval returns either side of a `supersedes` edge, the other side is added to the
    context with the edge's basis. Both directions are checked."""
    _ruled_pair(store)

    tr: dict = {}
    answer(project, "two hundred mg every morning", store=store, limit=1, trace=tr)
    assert tr["hits"] and [h["node_id"] for h in tr["hits"]] == ["c_new"]  # only the winner matched
    assert "c_old" in tr["context_node_ids"]                              # the loser was pulled in
    marked = [c for c in tr["contexts"] if "STATUS: SUPERSEDED" in c]
    assert marked and "the later revision" in marked[0]  # ... carrying the edge's own basis

    tr2: dict = {}
    answer(project, "three hundred milligrams once daily", store=store, limit=1, trace=tr2)
    assert [h["node_id"] for h in tr2["hits"]] == ["c_old"]
    assert "c_new" in tr2["context_node_ids"]  # and the reverse direction closes too


def test_adjudication_closure_appends_so_existing_indices_do_not_move(store, oncology, project):
    """Closure items are appended, so retrieved items keep their index; citation binding (L4)
    maps a citation `[i]` to `ctx_nodes[i-1]`."""
    _ruled_pair(store)
    tr: dict = {}
    answer(project, "two hundred mg every morning", store=store, limit=1, trace=tr)
    ids = tr["context_node_ids"]
    assert ids[0] == "c_new"          # the retrieved item is still first
    assert ids[-1] == "c_old"         # the closure lands at the end


def test_adjudication_closure_is_a_noop_without_a_ruling(store, oncology, project):
    """With no `supersedes`/`contradicts` edge in the store, the context is exactly the retrieval."""
    _kb(store, oncology)
    tr: dict = {}
    answer(project, "What is the TRIAL-1 hazard ratio?", store=store, trace=tr)
    assert not any("STATUS: SUPERSEDED" in c for c in tr["contexts"])
    assert not store.get_edges(type=EdgeType.SUPERSEDES)


def test_answer_provenance_is_primary_notes(store, oncology, project):
    """The filed answer cites the primary notes behind the retrieved pages, so a note change
    can invalidate it."""
    _kb(store, oncology)
    q = "What is the TRIAL-1 hazard ratio?"
    answer(project, q, store=store, file_back=True)
    prov = store.get_edges(src=answer_node_id(q), type=EdgeType.DERIVED_FROM)
    endpoints = [store.get_node(e.dst) for e in prov]
    assert endpoints and all(n is not None and n.tier is Tier.PRIMARY for n in endpoints)
    assert "N1" in {n.node_id for n in endpoints}


def test_answer_stale_on_corrected_note(store, oncology, project):
    _kb(store, oncology)
    q = "What is the TRIAL-1 hazard ratio?"
    answer(project, q, store=store, file_back=True)
    aid = answer_node_id(q)
    assert not is_answer_stale(store, store.get_node(aid))
    apply_correction(store, "N1", "TRIAL-1 OS HR 0.61 (corrected).")
    assert is_answer_stale(store, store.get_node(aid))


def test_answer_cites_source_documents(store, oncology, project):
    """The answer ends with a Sources footer naming each evidence note's document
    (filename, doc_id, page)."""
    _kb(store, oncology)
    q = "What is the TRIAL-1 hazard ratio?"
    out = answer(project, q, store=store)
    assert "Sources (" in out                       # footer present
    assert "[A]" in out and "a" in out              # names the source doc_id + filename
    assert "p. 1" in out                            # and the page locus


def test_citation_footer_not_persisted_in_filed_page(store, oncology, project):
    """file_back stores the raw answer; the footer is appended only to the returned text,
    never to the persisted page body."""
    _kb(store, oncology)
    q = "What is the TRIAL-1 hazard ratio?"
    answer(project, q, store=store, file_back=True)
    filed = store.get_node(answer_node_id(q))
    assert "Sources (" not in filed.body           # footer not in the stored page


def test_bare_query_is_read_only_no_accounting(store, oncology, project):
    """A bare query (no --file-back) records no token usage and adds no nodes or edges; token
    accounting covers build stages only."""
    _kb(store, oncology)
    q = "What is the TRIAL-1 hazard ratio?"
    before_usage = store.llm_usage_rollup()
    out = answer(project, q, store=store)                 # no file_back
    assert out                                            # still answers
    assert store.llm_usage_rollup() == before_usage       # recorded no usage row
    assert store.get_node(answer_node_id(q)) is None      # persisted no answer node


def test_answer_stale_on_vanished_endpoint(store, oncology, project):
    """A deleted endpoint makes the answer stale. The inbound `derived_from` edge is not
    cascade-deleted with the note, so the check sees the missing endpoint."""
    _kb(store, oncology)
    q = "What is the TRIAL-1 hazard ratio?"
    answer(project, q, store=store, file_back=True)
    aid = answer_node_id(q)
    assert not is_answer_stale(store, store.get_node(aid))
    store.delete_node("N1")  # the cited evidence vanishes
    assert is_answer_stale(store, store.get_node(aid))


def test_context_items_name_their_source_and_the_trace_records_them(store, oncology, project):
    """Each context item is prefixed with its source card (`core.source_card`, the same text the
    store indexes), and `answer` fills the caller's `trace` dict with what each layer saw."""
    _kb(store, oncology)
    tr: dict = {}
    answer(project, "What is the TRIAL-1 hazard ratio?", store=store, trace=tr)
    assert tr["context_node_ids"]
    # a primary note is carded from its one source; a derived page is carded from its
    # `derived_from` closure, so every item the model reads names the documents behind it.
    carded = [c for c in tr["contexts"] if c.startswith("SOURCE: ")]
    assert carded and any("2024-01-01" in c for c in carded)
    assert any("TRIAL-1 OS HR 0.58." in c for c in carded)
    assert tr["retrieval_query"] and "hits" in tr


# ---- declared replacements: what only a replaced issue says is marked, not presented as current
def _declared_issues(store):
    """Drug X in two monthly issues; the February one is declared to replace January's. January
    alone states the phase 2 trial; both state the oral dosing."""
    from ekg.core import (LINEAGE_DECLARED, DatePrecision, DateRole, DateSource, Ordinal, SourceLineage,
                          TemporalValue)
    store.upsert_entity(Entity(entity_id="e1", type="asset", canonical_name="Drug X"))
    for doc, day in (("jan", date(2026, 1, 5)), ("feb", date(2026, 2, 5))):
        store.add_source(Source(doc_id=doc, filename=f"{doc}.pptx", rel_path=f"{doc}.pptx", content_hash=doc,
                                format=DocFormat.PPTX, authority=Authority.MEDIUM,
                                valid_time=TemporalValue(start=day, precision=DatePrecision.DAY,
                                                         role=DateRole.UPDATED_AT, source=DateSource.CONTENT,
                                                         confidence=Ordinal.HIGH)))
    ref = [EntityRef(surface="Drug X", entity_type="asset", entity_id="e1", resolution=ResolutionMethod.ALIAS)]
    claims = {"c_gone": ("Drug X has a phase 2 trial in Indication Y.", ("jan",)),
              "c_kept": ("Drug X is given orally once a week.", ("jan", "feb"))}
    for cid, (prop, docs) in claims.items():
        for doc in docs:
            store.add_nodes([Node(node_id=f"{doc}:{cid}", tier=Tier.PRIMARY, type="note", body=prop,
                                  entity_refs=ref, source_provenance=SourceLocus(doc_id=doc, page=1))])
        store.add_nodes([Node(node_id=cid, tier=Tier.DERIVED, type="claim", entity_refs=ref, body=prop,
                              proposition=prop, confidence=Confidence.MEDIUM)])
        store.add_edges([Edge(type=EdgeType.DERIVED_FROM, src=cid, dst=f"{doc}:{cid}", strength=Strength.MEDIUM)
                         for doc in docs])
    store.put_source_lineage(SourceLineage(new_doc_id="feb", old_doc_id="jan", relation="revises",
                                           method=LINEAGE_DECLARED,
                                           basis="the corpus's lineage manifest declares that feb.pptx "
                                                 "replaces jan.pptx"))


def test_a_last_seen_claim_is_marked_not_in_the_latest_document(store):
    from ekg.query.query import _carded_contexts
    _declared_issues(store)
    gone, kept = _carded_contexts(store, [store.get_node("c_gone"), store.get_node("c_kept")])
    assert gone.startswith("STATUS: NOT IN THE LATEST DOCUMENT")
    assert "jan.pptx" in gone and "feb.pptx" in gone and "2026-01-05" in gone
    assert "STATUS" not in kept


def test_superseded_wins_over_not_in_the_latest_document(store):
    from ekg.query.query import _carded_contexts
    _declared_issues(store)
    store.add_edges([Edge(type=EdgeType.SUPERSEDES, src="c_kept", dst="c_gone", strength=Strength.HIGH)])
    assert _carded_contexts(store, [store.get_node("c_gone")])[0].startswith("STATUS: SUPERSEDED")


def test_a_note_from_a_replaced_issue_says_its_values_are_no_longer_current(store):
    from ekg.query.query import _carded_contexts
    _declared_issues(store)
    ctx = _carded_contexts(store, [store.get_node("jan:c_gone")])[0]
    assert ctx.startswith("STATUS: FROM A SUPERSEDED REVISION")
    assert "feb.pptx replaces it" in ctx and "no longer current" in ctx
    assert "may have been changed" not in ctx


def test_last_seen_claims_rank_like_superseded_ones(store, oncology):
    """Ranked after a current claim the question matches as well, and never taken as the state of
    a record whose latest document was replaced."""
    from ekg.query.query import _aspect_claims, _record_state_claims
    _declared_issues(store)
    PageGenerator(store, oncology).generate(["e1"])
    assert [c.node_id for c in _aspect_claims(store, "e1", ["indication", "orally"])] == ["c_kept", "c_gone"]
    ref = [EntityRef(surface="Drug Q", entity_type="asset", entity_id="e2", resolution=ResolutionMethod.ALIAS)]
    store.upsert_entity(Entity(entity_id="e2", type="asset", canonical_name="Drug Q"))
    store.add_nodes([Node(node_id="jan:c_lone", tier=Tier.PRIMARY, type="note", body="Drug Q is in phase 1.",
                          entity_refs=ref, source_provenance=SourceLocus(doc_id="jan", page=2)),
                     Node(node_id="c_lone", tier=Tier.DERIVED, type="claim", entity_refs=ref,
                          body="Drug Q is in phase 1.", proposition="Drug Q is in phase 1.")])
    store.add_edges([Edge(type=EdgeType.DERIVED_FROM, src="c_lone", dst="jan:c_lone", strength=Strength.MEDIUM)])
    assert _record_state_claims(store, "e2", ["drug", "phase"]) == []


def test_the_grounded_prompt_explains_the_new_label():
    from ekg.query import guardrails as gr
    p = gr.build_grounded_prompt("q", ["c"])
    assert "NOT IN THE LATEST DOCUMENT" in p
    assert '"<fact> (last stated in <document>, <date>) [n]"' in p and "do not repeat the marker" in p
    assert '"<fact> (last stated in <document>) [n]"' in p and "Never infer a date" in p
    assert gr.GROUNDED_PROMPT_VERSION == "grounded-answer@5"


def test_a_declared_replacement_outranks_a_newer_inferred_revision(store):
    from datetime import datetime, timezone

    from ekg.core import SourceLineage
    from ekg.query.query import _carded_contexts
    _declared_issues(store)
    store.add_source(Source(doc_id="mem", filename="mem.pdf", rel_path="mem.pdf", content_hash="mem",
                            format=DocFormat.PDF, doc_date=date(2026, 3, 1), authority=Authority.MEDIUM))
    store.put_source_lineage(SourceLineage(new_doc_id="mem", old_doc_id="jan", method="llm_adjudicated",
                                           basis="one record at two versions",
                                           decided_at=datetime(2030, 1, 1, tzinfo=timezone.utc)))
    ctx = _carded_contexts(store, [store.get_node("jan:c_gone")])[0]
    assert "feb.pptx replaces it" in ctx and "mem.pdf" not in ctx.split("SOURCE:")[0]


def test_a_question_reads_the_declared_replacements_once(store, oncology, project, monkeypatch):
    """Every last-seen check of one question shares one read of the declared replacements."""
    from ekg.query import query as q
    _declared_issues(store)
    PageGenerator(store, oncology).generate(["e1"])
    calls = []
    real = q.declared_replacements

    def counting(s):
        calls.append(1)
        return real(s)
    monkeypatch.setattr(q, "declared_replacements", counting)
    monkeypatch.setattr("ekg.query.last_seen.declared_replacements", counting)
    answer(project, "Drug X indication orally", store=store, limit=3)
    assert len(calls) == 1


def test_the_checker_accepts_a_last_seen_fact_as_the_answer_prompt_writes_it(store):
    """The answer prompt writes a last-seen fact with its document and date; the deterministic
    number check finds those numbers in the item's card, so a correct answer is not flagged."""
    from ekg.query import guardrails as gr
    from ekg.query.query import _carded_contexts
    _declared_issues(store)
    card = _carded_contexts(store, [store.get_node("c_gone")])[0]
    sentence = "Drug X has a phase 2 trial in Indication Y (last stated in jan.pptx, 2026-01-05) [1]."
    assert gr.citation_supported(sentence, [card])
    assert not gr.citation_supported(sentence.replace("2026-01-05", "2026-03-09"), [card])


def test_a_broken_page_is_rebuilt_on_the_generate_path(store, oncology):
    """A page body that is a cut-off model reply is stale for `generate` itself, not only for lint."""
    _declared_issues(store)
    gen = PageGenerator(store, oncology)
    gen.generate(["e1"])
    page = store.get_node("page_e1")
    store.add_nodes([page.model_copy(update={"body": '{"type":"result","subtype":"success","result":"# Dr'})])
    rep = gen.generate(["e1"])
    assert rep.generated == 1 and not store.get_node("page_e1").body.startswith('{"type":"result"')


# --- a query reads the store, not a profile ---------------------------------------------------
def _unbound(tmp_path):
    from ekg.orchestrate import Project
    return Project(name="t", sources_dir=tmp_path / "source", data_dir=tmp_path / "data", profile_name="")


def test_a_query_needs_no_profile_and_answers_the_same(store, oncology, project, tmp_path):
    _kb(store, oncology)
    q = "What is the TRIAL-1 hazard ratio?"
    bound, unbound, none = {}, {}, {}
    answer(project, q, store=store, trace=bound)
    answer(_unbound(tmp_path), q, store=store, trace=unbound)
    answer(None, q, store=store, trace=none)
    assert bound["context_node_ids"] and bound["contexts"]
    for tr in (unbound, none):
        assert (tr["context_node_ids"], tr["contexts"]) == (bound["context_node_ids"], bound["contexts"])


def test_file_back_takes_the_version_the_store_was_built_with(store, oncology, tmp_path):
    _kb(store, oncology)
    q = "What is the TRIAL-1 hazard ratio?"
    answer(_unbound(tmp_path), q, store=store, file_back=True)
    assert store.get_node(answer_node_id(q)).profile_version is None      # no stamp yet
    store.stamp_profile("r1", name="p", version="v1", content_digest="d1")
    store.stamp_profile("r2", name="p", version="v2", content_digest="d2")
    answer(_unbound(tmp_path), q, store=store, file_back=True)
    assert store.get_node(answer_node_id(q)).profile_version == "v2"
