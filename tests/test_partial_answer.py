"""The abstention contract (L2 rule 2) and the STATUS a context item carries.

Covers two behaviours:

  1. The prompt separates "no evidence about the subject" from "the subject is recorded but this
     part is not", so a partially answerable question gets a cited partial answer.
  2. Context cards surface the store's `supersedes` edges, contested flags and document revisions
     as STATUS markers, so the model sees which of two disagreeing claims is current.
"""

from __future__ import annotations

import inspect
from datetime import date

from ekg.core import (
    Authority,
    DocFormat,
    Edge,
    EdgeType,
    EntityRef,
    Node,
    Ordinal,
    ResolutionMethod,
    Source,
    SourceLineage,
    SourceLocus,
    Tier,
)
from ekg.query import guardrails as gr
from ekg.query.query import _carded_contexts


# --------------------------------------------------------------------------- the L2 contract
def test_the_prompt_separates_the_two_kinds_of_missing_answer():
    prompt = gr.build_grounded_prompt("what changed?", ["[item]"])
    assert "ANSWER FIRST" in prompt
    assert "no evidence to answer this" in prompt          # nothing about the subject
    assert "not recorded in the knowledge base" in prompt   # the subject is here, the change is not
    assert "Do NOT withhold a fact you can cite" in prompt


def test_the_obligation_to_answer_is_stated_before_the_refusal():
    """The answer-first instruction precedes the refusal sentence; the model tends to follow
    whichever branch it reads first."""
    prompt = gr.build_grounded_prompt("what changed?", ["[item]"])
    assert prompt.index("ANSWER FIRST") < prompt.index("contains no evidence to answer this")


def test_the_prompt_tells_the_model_what_a_status_marker_means():
    prompt = gr.build_grounded_prompt("q", ["c"])
    assert "SUPERSEDED" in prompt and "CONTESTED" in prompt
    assert "Never present a superseded value as the current one" in prompt


def test_a_pure_refusal_is_still_an_abstention():
    assert gr._is_abstention("The SAGE knowledge base contains no evidence to answer this.")
    assert gr._is_abstention("There is no information on that subject.")


def test_a_cited_answer_is_never_an_abstention():
    """A cited fact plus a reported gap (rule 2(b)) is not an abstention, so L3 and L4 still run."""
    partial = ("The trial's primary measure is overall survival [2]. The knowledge base has no "
               "record of a change to it.")
    assert not gr._is_abstention(partial)


def test_a_footer_does_not_turn_a_refusal_into_an_answer():
    """The Sources footer is appended after the fact and its [n] markers are not the model's."""
    refusal = ("The SAGE knowledge base contains no evidence to answer this."
               "\n\n## Sources\n[1] a.pdf\n")
    assert gr._is_abstention(refusal)


def test_a_partial_answer_is_decomposed_and_verified():
    """A partial answer decomposes into claims for the verifier, the gap sentence included."""
    partial = ("The trial's primary measure is overall survival [2]. The knowledge base has no "
               "record of a change to it.")
    claims = gr._decompose(partial)
    assert len(claims) == 2 and "overall survival" in claims[0]


# ------------------------------------------------------- the verifier must not punish the gap half
_SELF_CORRECTING_REPLY = """```json
[
  {"verdict":"GROUNDED","support":[4],"note":"first attempt, one verdict too many"},
  {"verdict":"GROUNDED","support":[1],"note":"second"},
  {"verdict":"GROUNDED","support":[2],"note":"third"}
]
```

Note: there were 2 claims listed but I produced 3 verdicts above; reconciling to the requested 2:

```json
[
  {"verdict":"GROUNDED","support":[4],"note":"corrected first"},
  {"verdict":"GROUNDED","support":[1],"note":"corrected second"}
]
```"""


def test_a_self_correcting_auditor_reply_is_read_from_its_correction(monkeypatch):
    """An auditor reply with a miscounted array, prose, then a corrected array parses from the
    corrected array, not from a span across both."""
    monkeypatch.setattr(gr, "call_claude", lambda *a, **k: _SELF_CORRECTING_REPLY)
    rep = gr.GroundingVerifier().verify("The dose is 200 mg [1]. The measure is survival [2].",
                                        ["a", "b"])
    assert rep.parse_ok is True
    assert rep.faithfulness == 1.0
    assert [c.note for c in rep.claims] == ["corrected first", "corrected second"]


def test_a_reply_with_no_array_still_fails_closed(monkeypatch):
    monkeypatch.setattr(gr, "call_claude", lambda *a, **k: "I could not do this.")
    rep = gr.GroundingVerifier().verify("The dose is 200 mg [1]. The measure is survival [2].", ["a"])
    assert rep.parse_ok is False and rep.faithfulness == 0.0


def test_a_claim_about_the_knowledge_base_is_not_audited(monkeypatch):
    """The verifier skips the gap half of a rule-2(b) answer; no item can ground an absence."""
    seen = {}

    def _fake(prompt, **kw):
        seen["prompt"] = prompt
        return '[{"verdict":"GROUNDED","support":[1],"note":"ok"}]'

    monkeypatch.setattr(gr, "call_claude", _fake)
    rep = gr.GroundingVerifier().verify(
        "The primary measure is overall survival [1]. "
        "The knowledge base has no record of a change to it.", ["overall survival"])
    assert len(rep.claims) == 1, "only the world claim is audited"
    assert "no record" not in seen["prompt"]
    assert rep.faithfulness == 1.0


def test_what_counts_as_a_claim_about_the_knowledge_base():
    assert gr._is_meta_claim("The knowledge base has no record of a change to it.")
    assert gr._is_meta_claim("There is no disagreement in the record about the dose.")
    assert not gr._is_meta_claim("The recommended dose is 200 mg once daily.")
    assert not gr._is_meta_claim("The knowledge base records a dose of 200 mg once daily.")


def test_the_sentences_rule_2_actually_produces_are_exempt():
    """Gap sentences of the kind rule 2 asks the model to write are recognized as meta claims."""
    assert gr._is_meta_claim(
        "There is no statement in the context indicating that this endpoint was ever changed, nor "
        "any record of a prior or different endpoint it might have been changed from [2][3][4].")
    assert gr._is_meta_claim("The context does not address whether a change occurred.")
    assert gr._is_meta_claim("The retrieved evidence is silent on the reason for the amendment.")


def test_a_claim_about_an_absent_status_marker_is_exempt():
    """A sentence saying no item carries a status marker is a meta claim and is not audited.

    Such sentences name the store by its items and negate an annotation rather than an assertion.
    """
    assert gr._is_meta_claim(
        "None of the items are marked SUPERSEDED, FROM A SUPERSEDED REVISION, or CONTESTED with "
        "respect to the primary endpoint.")
    assert gr._is_meta_claim("None of the items mention a change to the primary endpoint.")
    assert gr._is_meta_claim("No context item is flagged as contested on this point.")
    # The positive is still audited: the label is in the item's text, so it is checkable.
    assert not gr._is_meta_claim("Item [6] is marked SUPERSEDED by the later revision.")


def test_the_status_labels_have_one_definition():
    """The card writer in `query` uses `gr.STATUS_LABELS` rather than literal labels, so cards and
    the meta-claim recognizer always spell the labels the same way."""
    from ekg.query import query as q
    assert gr.STATUS_LABELS == ("SUPERSEDED", "NOT IN THE LATEST DOCUMENT", "FROM A SUPERSEDED REVISION",
                                "CONTESTED")
    src = inspect.getsource(q._carded_contexts)
    assert "gr.STATUS_LABELS" in src
    for lbl in gr.STATUS_LABELS:
        assert f"STATUS: {lbl}" not in src, f"{lbl} is spelled literally in the card writer"


def test_a_negation_about_the_world_is_still_audited():
    """A sentence that names the store but negates a fact is a world claim and is still audited.

    The exemption requires the negation to attach to the assertion word, not merely be present.
    """
    assert not gr._is_meta_claim("The knowledge base states the dose is not 300 mg [1].")
    assert not gr._is_meta_claim(
        "The context states that treatment did not continue beyond progression [2].")


# --------------------------------------------------------------------------- the STATUS marker
def _src(store, doc_id: str):
    store.add_source(Source(doc_id=doc_id, filename=f"{doc_id}.pdf", rel_path=f"{doc_id}.pdf",
                            content_hash=doc_id, format=DocFormat.PDF, doc_date=date(2020, 1, 1),
                            authority=Authority.HIGH))


def _claim(store, nid: str, body: str, *, contested: bool = False) -> Node:
    n = Node(node_id=nid, tier=Tier.DERIVED, type="claim", title=body[:40], body=body,
             proposition=body, contested=contested,
             entity_refs=[EntityRef(surface="VOL-301", entity_type="trial", entity_id="e1",
                                    resolution=ResolutionMethod.ALIAS)])
    store.add_nodes([n])
    return n


def test_a_superseded_claim_reaches_the_model_marked_with_its_basis(store):
    old = _claim(store, "c_old", "The primary measure is overall survival.")
    new = _claim(store, "c_new", "The primary measure is progression-free survival.")
    store.add_edges([Edge(type=EdgeType.SUPERSEDES, src="c_new", dst="c_old",
                          strength=Ordinal.HIGH,
                          provenance="amendment 2 replaced the primary measure")])
    ctx = _carded_contexts(store, [old, new])
    assert ctx[0].startswith("STATUS: SUPERSEDED")
    assert "amendment 2 replaced the primary measure" in ctx[0]
    assert "STATUS" not in ctx[1], "the current claim carries no marker"


def test_a_bare_supersedes_edge_still_marks_the_node(store):
    """A `supersedes` edge with no recorded basis still marks the superseded claim."""
    old = _claim(store, "c_old", "The primary measure is overall survival.")
    store.add_edges([Edge(type=EdgeType.SUPERSEDES, src="c_new", dst="c_old", strength=Ordinal.HIGH)])
    assert "STATUS: SUPERSEDED" in _carded_contexts(store, [old])[0]


def test_a_contested_claim_is_marked_as_unresolved(store):
    c = _claim(store, "c1", "The primary measure is overall survival.", contested=True)
    ctx = _carded_contexts(store, [c])[0]
    assert "STATUS: CONTESTED" in ctx and "unresolved disagreement" in ctx


def test_a_note_from_a_revised_document_says_so_even_with_no_edge(store):
    """A note whose document has a later revision in `source_lineage` is marked, with no edge.

    `supersedes` joins claims only, so a note that never became part of a claim relies on this.
    """
    _src(store, "old_doc")
    _src(store, "new_doc")
    store.put_source_lineage(SourceLineage(new_doc_id="new_doc", old_doc_id="old_doc",
                                           relation="revises", method="llm_adjudicated",
                                           basis="both are the same registry record",
                                           signals=["ordered_time"]))
    note = Node(node_id="n_old", tier=Tier.PRIMARY, type="trial_registration",
                body="The primary endpoint of the trial is overall survival.",
                source_provenance=SourceLocus(doc_id="old_doc", page=1))
    store.add_nodes([note])
    ctx = _carded_contexts(store, [note])[0]
    assert ctx.startswith("STATUS: FROM A SUPERSEDED REVISION")
    assert "new_doc.pdf" in ctx and "both are the same registry record" in ctx
    # Weaker than the claim-level marker: a revision does not change every sentence it revises.
    assert "may have been changed" in ctx


def test_a_note_from_the_current_revision_carries_no_marker(store):
    """A note from the newer document of a revision pair carries no marker."""
    _src(store, "old_doc")
    _src(store, "new_doc")
    store.put_source_lineage(SourceLineage(new_doc_id="new_doc", old_doc_id="old_doc",
                                           relation="revises", method="llm_adjudicated", basis="",
                                           signals=["ordered_time"]))
    note = Node(node_id="n_new", tier=Tier.PRIMARY, type="trial_registration",
                body="The primary endpoint of the trial is progression-free survival.",
                source_provenance=SourceLocus(doc_id="new_doc", page=1))
    store.add_nodes([note])
    assert "STATUS" not in _carded_contexts(store, [note])[0]


def test_the_two_markers_can_never_collide_on_one_node():
    """The document-level and claim-level markers reach disjoint nodes.

    A DERIVED node cannot carry `source_provenance`, so `_revised_docs` marks only PRIMARY notes,
    while `supersedes` edges join claims. The weaker document-level wording therefore never
    replaces a claim-level marker.
    """
    import pytest
    with pytest.raises(ValueError, match="derived nodes carry no source_provenance"):
        Node(node_id="c_old", tier=Tier.DERIVED, type="claim", title="dose", body="The dose is 300 mg.",
             proposition="The dose is 300 mg.", source_provenance=SourceLocus(doc_id="old_doc", page=1))


def test_an_ordinary_note_still_carries_only_its_source(store):
    """A note with no supersession, contest or revision carries only its SOURCE line."""
    _src(store, "A")
    note = Node(node_id="n1", tier=Tier.PRIMARY, type="trial_result", body="A dose of 200 mg.",
                source_provenance=SourceLocus(doc_id="A", page=1))
    store.add_nodes([note])
    ctx = _carded_contexts(store, [note])[0]
    assert ctx.startswith("SOURCE: ") and "STATUS" not in ctx


# ------------------------------------------------------- the SOURCE a DERIVED node carries
def test_a_claim_reaches_the_model_carrying_the_documents_it_was_built_from(store):
    """A claim's card names the documents in its `derived_from` closure, so the model can cite them
    the way it cites a primary note."""
    _src(store, "old_doc")
    note = Node(node_id="n_dose", tier=Tier.PRIMARY, type="trial_registration",
                body="The dose is 300 mg once daily.",
                source_provenance=SourceLocus(doc_id="old_doc", page=1))
    store.add_nodes([note])
    claim = _claim(store, "c_dose", "The dose is 300 mg once daily.")
    store.add_edges([Edge(type=EdgeType.DERIVED_FROM, src="c_dose", dst="n_dose",
                         strength=Ordinal.HIGH)])
    ctx = _carded_contexts(store, [claim])[0]
    assert "SOURCE: synthesized from 1 note(s) in 1 document(s)" in ctx
    assert "old_doc.pdf" in ctx, "the card names the document, so the model can cite it"
    assert "authority high" in ctx


def test_a_derived_node_whose_closure_reaches_no_source_is_passed_through(store):
    """A derived node whose closure reaches no source (e.g. a filed-back answer) gets no SOURCE card
    and passes through unchanged."""
    claim = _claim(store, "c_bare", "The dose is 300 mg once daily.")
    ctx = _carded_contexts(store, [claim])[0]
    assert "SOURCE" not in ctx and ctx.startswith("The dose is 300 mg")


def test_the_card_counts_every_document_even_when_it_names_only_some(store):
    """The card names at most four documents but counts all of them, and summarizes the rest."""
    for i in range(6):
        _src(store, f"d{i}")
        store.add_nodes([Node(node_id=f"n{i}", tier=Tier.PRIMARY, type="trial_result",
                              body=f"Observation {i}.",
                              source_provenance=SourceLocus(doc_id=f"d{i}", page=1))])
    claim = _claim(store, "c_many", "Six documents agree.")
    store.add_edges([Edge(type=EdgeType.DERIVED_FROM, src="c_many", dst=f"n{i}",
                          strength=Ordinal.HIGH) for i in range(6)])
    ctx = _carded_contexts(store, [claim])[0]
    assert "synthesized from 6 note(s) in 6 document(s)" in ctx
    assert "and 2 further document(s)" in ctx
    assert sum(f"d{i}.pdf" in ctx for i in range(6)) == 4
