"""Query anchors: the names a question mentions are searched on their own and
their pages join the context, so a named entity is found even when rarer instruction words in the
question outrank it in the BM25 search."""

from __future__ import annotations

from datetime import date

from ekg.core import (
    Authority,
    DocFormat,
    Entity,
    EntityRef,
    Node,
    ResolutionMethod,
    Source,
    SourceLocus,
    Tier,
)
from ekg.query import answer
from ekg.query import guardrails as gr
from ekg.query.query import GuardConfig, SearchHit, SimpleAnswerLLM, _context_nodes, retrieve


class _FakeStore:
    """node_count + term→doc-freq + the name index: enough for `question_anchors`."""

    def __init__(self, total, df, surfaces=None):
        self._total, self._df, self._surfaces = total, df, surfaces or {}

    def node_count(self):
        return self._total

    def term_doc_freq(self, term):
        return self._df.get(term.lower(), 0)

    def entity_surfaces(self):
        return self._surfaces


def test_identifier_anchor_survives_rarer_instruction_words():
    # the 2e shape: "rests"/"piece" are rarer in the store than the trial id
    store = _FakeStore(300_000, {"nct00945724": 13, "piece": 3, "corpus": 5, "trial": 90_000},
                       {"nct00945724": ("e_t",), "trial": ("e_junk",)})
    q = "Using only this corpus, is trial NCT00945724 at risk? Name each piece of evidence it rests on."
    anchors = gr.question_anchors(store, q)
    assert [a.surface for a in anchors] == ["nct00945724"]
    assert anchors[0].identifier and anchors[0].entity_ids == ("e_t",)


def test_identifier_without_an_entity_is_still_an_anchor():
    store = _FakeStore(1000, {"avzo 021": 4}, {})
    assert [a.surface for a in gr.question_anchors(store, "Who enrolled in AVZO-021?")] == ["avzo 021"]


def test_generic_and_short_names_are_not_anchors():
    store = _FakeStore(10_000, {"trial": 4000, "who": 2, "lymphoma": 40, "atezolizumab": 30},
                       {"trial": ("e1",), "who": ("e2",), "lymphoma": ("e3",), "atezolizumab": ("e4",)})
    anchors = gr.question_anchors(store, "Who says the trial of atezolizumab covers lymphoma?")
    assert [a.surface for a in anchors] == ["atezolizumab", "lymphoma"]  # rarer first


def test_longest_name_wins_and_the_cap_holds():
    surf = {"non small cell lung cancer": ("e_nsclc",), "lung cancer": ("e_lc",), "cancer": ("e_c",),
            "pembrolizumab": ("e_p",), "docetaxel": ("e_d",), "cisplatin": ("e_x",)}
    df = {"non small cell lung cancer": 20, "lung cancer": 60, "pembrolizumab": 15, "docetaxel": 18,
          "cisplatin": 25}
    store = _FakeStore(10_000, df, surf)
    q = "Do pembrolizumab, docetaxel and cisplatin trials in non-small cell lung cancer agree?"
    anchors = gr.question_anchors(store, q)
    assert len(anchors) == gr.MAX_ANCHORS
    assert anchors[0].surface == "non small cell lung cancer"
    assert "lung cancer" not in [a.surface for a in anchors]  # consumed by the longer match


def test_a_name_no_node_mentions_is_not_an_anchor():
    store = _FakeStore(1000, {}, {"cvl006": ("e1",)})
    assert gr.question_anchors(store, "What is the dose of CVL006?") == []


def test_l0_drops_a_token_no_node_has():
    store = _FakeStore(100_000, {"surovatamig": 3, "rests": 0})
    assert gr.informative_terms(store, "what rests on surovatamig") == ["surovatamig"]


# --------------------------------------------------------------- a rare-word store
def _kb(store):
    """One trial (entity, page, long notes) and a few short notes made of the question's rarest
    words; the trial id is in more nodes than any of those words."""
    store.upsert_entity(Entity(entity_id="e_t", type="trial", canonical_name="NCT00945724"))
    store.add_source(Source(doc_id="A", filename="a", rel_path="a", content_hash="a",
                            format=DocFormat.PDF, doc_date=date(2020, 1, 1), authority=Authority.MEDIUM))
    ref = [EntityRef(surface="NCT00945724", entity_type="trial", entity_id="e_t",
                     resolution=ResolutionMethod.ALIAS)]
    filler = " ".join(f"site{i} enrolled patients under protocol amendment" for i in range(8))
    store.add_nodes([Node(node_id=f"N_t{i}", tier=Tier.PRIMARY, type="trial_status", entity_refs=ref,
                          body=f"NCT00945724 overall status is RECRUITING. {filler}",
                          source_provenance=SourceLocus(doc_id="A")) for i in range(6)])
    store.add_nodes([Node(node_id="page_e_t", tier=Tier.DERIVED, type="page", entity_refs=ref,
                          body=f"NCT00945724 is a recruiting trial. {filler}")])
    store.add_nodes([Node(node_id=f"N_{i}", tier=Tier.PRIMARY, type="other",
                          body="A corpus answer rests on each piece.",
                          source_provenance=SourceLocus(doc_id="A")) for i in range(3)])
    store.add_nodes([Node(node_id=f"N_x{i}", tier=Tier.PRIMARY, type="other",
                          body=f"Unrelated statement number {i} about dosing.",
                          source_provenance=SourceLocus(doc_id="A")) for i in range(30)])


TRIAL = {f"N_t{i}" for i in range(6)} | {"page_e_t"}
Q = "Using only this corpus, is NCT00945724 at risk? Answer and name the piece it rests on."


def test_without_the_anchor_the_trial_is_outranked(store):
    _kb(store)
    hits = retrieve(store, "rests piece corpus answer nct00945724", limit=3, semantic=None)
    assert not TRIAL & {h.node.node_id for h in hits}


def test_the_anchor_search_brings_the_trial_back(store):
    _kb(store)
    hits = retrieve(store, "rests piece corpus answer nct00945724", limit=3, semantic=None,
                    anchors=["nct00945724"])
    assert TRIAL & {h.node.node_id for h in hits}


def test_no_anchors_means_retrieval_is_unchanged(store):
    _kb(store)
    a = retrieve(store, "corpus answer", limit=5, semantic=None)
    b = retrieve(store, "corpus answer", limit=5, semantic=None, anchors=())
    assert [(h.node.node_id, h.score) for h in a] == [(h.node.node_id, h.score) for h in b]


def test_an_anchored_page_joins_without_consensus(store):
    _kb(store)
    one = [SearchHit(node=store.get_node("N_t0"), score=1.0)]  # one hit: below _MIN_ENTITY_SUPPORT
    assert "page_e_t" not in [n.node_id for n in _context_nodes(store, one)]
    assert [n.node_id for n in _context_nodes(store, one, anchored=["e_t"])][0] == "page_e_t"


def test_answer_records_its_anchors_and_reaches_the_trial(store, project):
    _kb(store)
    tr: dict = {}
    answer(project, Q, store=store, trace=tr, limit=3, llm=SimpleAnswerLLM(),
           guard=GuardConfig(l3_verify=False))
    assert [a["surface"] for a in tr["anchors"]] == ["nct00945724"]
    assert tr["informative_terms"][0] == "nct00945724"
    assert "page_e_t" in tr["context_node_ids"]
