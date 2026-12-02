"""The hallucination guardrails are domain-agnostic: L0 (IDF term ranking), L1 (context gate),
L3 (grounding verification) and L4 (citation binding) run on a small cooking knowledge base.

The guardrails check grounding in retrieved evidence, not truth, so they need no domain knowledge.
"""
from __future__ import annotations

import pytest

from ekg.core.enums import Authority, DocFormat, Tier
from ekg.core.models import Node, Source, SourceLocus
from ekg.query import guardrails as gr
from ekg.store import SqliteStore


@pytest.fixture
def cooking_store():
    """A small cooking KB: common words repeated across many nodes, a few rare dish names in one
    node each."""
    s = SqliteStore(":memory:")
    s.add_source(Source(doc_id="d_cook", filename="recipes.pdf", rel_path="recipes.pdf",
                         content_hash="h1", format=DocFormat.PDF, authority=Authority.HIGH))
    loc = SourceLocus(doc_id="d_cook", page=1)
    # 40 filler notes so "the/recipe/with" are corpus-common (low IDF); each rare dish appears once.
    nodes = []
    for i in range(40):
        nodes.append(Node(node_id=f"f{i}", tier=Tier.PRIMARY, type="note",
                          title="recipe note", body=f"This recipe is made with butter and flour, note {i}.",
                          source_provenance=loc))
    # the one node that actually grounds a "ratatouille" query, with a checkable number
    nodes.append(Node(node_id="dish_rat", tier=Tier.PRIMARY, type="note", title="Ratatouille",
                      body="Ratatouille is a Provencal stew that simmers for 45 minutes with eggplant "
                           "and zucchini.", source_provenance=loc))
    nodes.append(Node(node_id="dish_pho", tier=Tier.PRIMARY, type="note", title="Pho",
                      body="Pho is a Vietnamese noodle soup whose broth simmers for 6 hours.",
                      source_provenance=loc))
    s.add_nodes(nodes)
    yield s
    s.close()


def test_l0_finds_rare_dish_over_common_words(cooking_store):
    # "what is the recipe for ratatouille" → the rare dish survives; the corpus-common domain word
    # "recipe" (in ~all nodes) is dropped by IDF. Stopwords such as "the" may survive in a tiny
    # store because they rarely occur in the bodies; the rare term still dominates ranking.
    terms = gr.informative_terms(cooking_store, "what is the recipe for ratatouille?")
    assert "ratatouille" in terms          # rare, informative → kept
    assert "recipe" not in terms           # in ~every node → dropped by the absolute df cap


def test_l1_gate_refuses_on_absent_dish(cooking_store):
    # a dish not in the KB: the gate refuses before any LLM call
    terms = gr.informative_terms(cooking_store, "how do I make bouillabaisse?")
    bodies = [h.node.body for h in cooking_store.search(" ".join(terms) or "bouillabaisse", limit=8)]
    gate = gr.context_gate(terms, bodies)
    assert not gate.grounded  # "bouillabaisse" appears in no node


def test_l1_gate_grounded_on_present_dish(cooking_store):
    terms = gr.informative_terms(cooking_store, "how long does ratatouille simmer?")
    bodies = [h.node.body for h in cooking_store.search(" ".join(terms) or "ratatouille", limit=8)]
    gate = gr.context_gate(terms, bodies)
    assert gate.grounded and "ratatouille" in gate.covered


def test_l4_citation_binding_on_cooking_numbers():
    # a fabricated cook time is caught; the real one passes — pure number-in-body, no domain input
    assert gr.citation_supported("Ratatouille simmers for 45 minutes.",
                                 ["Ratatouille ... simmers for 45 minutes with eggplant"])
    assert not gr.citation_supported("Ratatouille simmers for 90 minutes.",
                                     ["Ratatouille ... simmers for 45 minutes with eggplant"])


def test_l3_flags_ungrounded_cooking_claim(monkeypatch):
    # the verifier flags a plausible but unsourced cooking claim as UNSUPPORTED
    fake = '[{"verdict":"GROUNDED","support":[1]},{"verdict":"UNSUPPORTED","support":[]}]'
    monkeypatch.setattr(gr, "call_claude", lambda *a, **k: fake)
    answer = ("Ratatouille simmers for 45 minutes with eggplant and zucchini. "
              "It was invented by a famous chef in Paris in 1903.")  # 2nd claim not in evidence
    rep = gr.GroundingVerifier().verify(answer, ["Ratatouille simmers for 45 minutes with eggplant and zucchini."])
    assert rep.faithfulness == 0.5
    assert rep.unsupported and rep.unsupported[0].verdict is gr.Verdict.UNSUPPORTED
