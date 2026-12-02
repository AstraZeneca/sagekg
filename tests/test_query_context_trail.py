"""Context assembly for a named entity: its claims about what is asked join the context with the
claims they replaced, each claim quotes its own notes, entities named together are joined through
the documents that mention both, a term found only inside a longer name is not retrieved on, and
the grounded prompt treats "not among the recorded values" as an answer."""

from __future__ import annotations

from datetime import date

from ekg.core import (
    Authority,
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
    TemporalValue,
    Tier,
)
from ekg.query import answer
from ekg.query import guardrails as gr
from ekg.query.query import (
    GuardConfig,
    SimpleAnswerLLM,
    _aspect_claims,
    _carded_contexts,
    _context_nodes,
    joined_entities,
)


def _ref(eid: str, surface: str, etype: str = "trial") -> EntityRef:
    return EntityRef(surface=surface, entity_type=etype, entity_id=eid, resolution=ResolutionMethod.ALIAS)


def _src(store, doc_id: str, day: date) -> None:
    store.add_source(Source(doc_id=doc_id, filename=f"{doc_id}.txt", rel_path=f"{doc_id}.txt",
                            content_hash=doc_id, format=DocFormat.TXT, authority=Authority.MEDIUM,
                            valid_time=TemporalValue(start=day, end=day)))


def _trial_kb(store):
    """A trial whose status changed across two revisions (claim c_new supersedes c_old), plus an
    unrelated claim, all under the trial's page."""
    store.upsert_entity(Entity(entity_id="e_t", type="trial", canonical_name="ABC-123"))
    _src(store, "v1", date(2015, 1, 1))
    _src(store, "v2", date(2020, 6, 1))
    ref = [_ref("e_t", "ABC-123")]
    store.add_nodes([
        Node(node_id="n_old", tier=Tier.PRIMARY, type="trial_status", entity_refs=ref,
             body="The overall status of ABC-123 is recruiting.", source_provenance=SourceLocus(doc_id="v1")),
        Node(node_id="n_new", tier=Tier.PRIMARY, type="trial_status", entity_refs=ref,
             body="The overall status of ABC-123 is completed.", source_provenance=SourceLocus(doc_id="v2")),
        Node(node_id="c_old", tier=Tier.DERIVED, type="claim", entity_refs=ref,
             body="The overall status of ABC-123 is recruiting.", proposition="Status is recruiting."),
        Node(node_id="c_new", tier=Tier.DERIVED, type="claim", entity_refs=ref,
             body="The overall status of ABC-123 is completed.", proposition="Status is completed."),
        Node(node_id="c_other", tier=Tier.DERIVED, type="claim", entity_refs=ref,
             body="ABC-123 enrolls adults.", proposition="Enrolls adults."),
        Node(node_id="page_e_t", tier=Tier.DERIVED, type="page", entity_refs=ref,
             body="ABC-123 is a trial."),
    ])
    d = lambda s, t: Edge(type=EdgeType.DERIVED_FROM, src=s, dst=t, strength=Strength.MEDIUM)  # noqa: E731
    store.add_edges([
        d("c_old", "n_old"), d("c_new", "n_new"),
        d("page_e_t", "c_old"), d("page_e_t", "c_new"), d("page_e_t", "c_other"),
        Edge(type=EdgeType.SUPERSEDES, src="c_new", dst="c_old", strength=Strength.HIGH,
             provenance="the 2020 revision replaced the 2015 status"),
    ])


def test_a_named_entitys_claims_about_the_question_join_current_first(store):
    _trial_kb(store)
    got = [c.node_id for c in _aspect_claims(store, "e_t", ["what", "the", "status", "abc"])]
    assert got == ["c_new", "c_old"]          # the enrolment claim shares no useful word
    assert _aspect_claims(store, "e_t", []) == []


def test_the_claims_a_named_claim_replaced_join_marked(store):
    _trial_kb(store)
    aspect = _aspect_claims(store, "e_t", ["status"], k=1)       # only the current claim
    ctx = _context_nodes(store, [], anchored=["e_t"], aspect=aspect)
    ids = [n.node_id for n in ctx]
    assert ids[:2] == ["page_e_t", "c_new"] and "c_old" in ids  # predecessor via the closure
    cards = dict(zip(ids, _carded_contexts(store, ctx)))
    assert cards["c_old"].startswith("STATUS: SUPERSEDED")


def test_a_claim_item_quotes_its_notes_newest_first(store):
    _trial_kb(store)
    store.add_edges([Edge(type=EdgeType.DERIVED_FROM, src="c_new", dst="n_old", strength=Strength.MEDIUM)])
    item = _carded_contexts(store, [store.get_node("c_new")])[0]
    ev = item.split("EVIDENCE", 1)[1]
    assert ev.index("v2.txt, 2020-06-01") < ev.index("v1.txt, 2015-01-01")


def test_entities_named_together_join_through_shared_documents(store):
    store.upsert_entity(Entity(entity_id="e_drug", type="drug", canonical_name="Zumab"))
    store.upsert_entity(Entity(entity_id="e_cond", type="condition", canonical_name="Lymphoma"))
    store.upsert_entity(Entity(entity_id="e_t", type="trial", canonical_name="ABC-123"))
    for d in ("r1", "r2", "label"):
        _src(store, d, date(2020, 1, 1))
    store.add_nodes([
        Node(node_id="r1:n0", tier=Tier.PRIMARY, type="x", body="Zumab in lymphoma.",
             entity_refs=[_ref("e_drug", "Zumab", "drug"), _ref("e_cond", "lymphoma", "condition")],
             source_provenance=SourceLocus(doc_id="r1")),
        Node(node_id="label:n0", tier=Tier.PRIMARY, type="x", body="Zumab label.",
             entity_refs=[_ref("e_drug", "Zumab", "drug")], source_provenance=SourceLocus(doc_id="label")),
        Node(node_id="r2:n0", tier=Tier.PRIMARY, type="x", body="Other lymphoma study.",
             entity_refs=[_ref("e_cond", "lymphoma", "condition")], source_provenance=SourceLocus(doc_id="r2")),
    ])
    store.set_document_subjects({"r1": ("e_t", "opening identifier"), "r2": ("e_t2", "x")})
    assert joined_entities(store, [["e_drug"], ["e_cond"]]) == ["e_t"]
    assert joined_entities(store, [["e_drug"]]) == []   # one name: nothing to join


class _Frag:
    """Name index + FTS counts: 'corpus' occurs only inside 'corpus christi'."""

    def __init__(self, outside):
        self._outside = outside

    def surfaces_with_token(self, t):
        return ["corpus christi"] if t == "corpus" else []

    def term_doc_freq(self, t):
        return 5

    def term_doc_freq_outside(self, t, names):
        return self._outside

    def node_count(self):
        return 1000


def test_a_term_found_only_inside_a_longer_name_is_a_fragment():
    assert gr.name_fragments(_Frag(0), "Answer using this corpus.", ["corpus", "answer"]) == ["corpus"]
    assert gr.name_fragments(_Frag(3), "Answer using this corpus.", ["corpus"]) == []   # also used alone
    assert gr.name_fragments(_Frag(0), "Sites in Corpus Christi?", ["corpus"]) == []    # the question names it


def test_the_store_counts_a_term_outside_names(store):
    _src(store, "a", date(2020, 1, 1))
    store.upsert_entity(Entity(entity_id="e_s", type="site", canonical_name="Corpus Christi"))
    store.add_nodes([Node(node_id="a:n0", tier=Tier.PRIMARY, type="x", body="A site in Corpus Christi.",
                          source_provenance=SourceLocus(doc_id="a"))])
    assert store.surfaces_with_token("corpus") == ["corpus christi"]
    assert store.term_doc_freq_outside("corpus", ["corpus christi"]) == 0
    store.add_nodes([Node(node_id="a:n1", tier=Tier.PRIMARY, type="x", body="The corpus holds labels.",
                          source_provenance=SourceLocus(doc_id="a"))])
    assert store.term_doc_freq_outside("corpus", ["corpus christi"]) == 1


def test_the_grounded_prompt_answers_a_value_missing_from_a_list():
    p = gr.build_grounded_prompt("q", ["c"])
    assert "not among the recorded values" in p
    assert "revisions of one record are a change over time" in p
    assert gr.GROUNDED_PROMPT_VERSION == "grounded-answer@5"


def test_answer_records_the_new_steps(store, project):
    _trial_kb(store)
    tr: dict = {}
    answer(project, "What is the status of ABC-123?", store=store, trace=tr, limit=3,
           llm=SimpleAnswerLLM(), guard=GuardConfig(l3_verify=False))
    assert tr["aspect_claims"][0] == "c_new"
    assert "c_old" in tr["context_node_ids"]
    assert tr["joined_entities"] == [] and tr["name_fragments"] == []
