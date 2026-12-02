"""Tiering: a derived node traces to its primary notes; changing a primary note flags
the derived one stale."""

from __future__ import annotations

from datetime import date

from ekg.claims import ClaimsStage
from ekg.core import (
    Authority,
    DocFormat,
    EdgeType,
    Entity,
    EntityRef,
    Node,
    ResolutionMethod,
    Source,
    SourceLocus,
    Tier,
)
from ekg.generate import PageGenerator
from ekg.lint.stage import _claims_stale
from ekg.query import apply_correction


def _kb(store):
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    store.add_source(Source(doc_id="A", filename="a", rel_path="a", content_hash="a",
                            format=DocFormat.PDF, doc_date=date(2024, 1, 1), authority=Authority.LOW))
    store.add_nodes([Node(node_id="N1", tier=Tier.PRIMARY, type="trial_result",
                          body="TRIAL-1 OS HR 0.58.",
                          entity_refs=[EntityRef(surface="TRIAL-1", entity_type="trial",
                                                 entity_id="e1", resolution=ResolutionMethod.ALIAS)],
                          source_provenance=SourceLocus(doc_id="A", page=1))])


def test_derived_traces_to_primary(store, oncology):
    _kb(store)
    ClaimsStage(store, oncology).run(["e1"])
    PageGenerator(store, oncology).generate(["e1"])

    # page --derived_from--> claim --derived_from--> note --(provenance)--> Source
    claim = store.get_nodes_for_entity("e1", tier="derived", type="claim")[0]
    page_to_claim = [e.dst for e in store.get_edges(src="page_e1", type=EdgeType.DERIVED_FROM)]
    claim_to_note = [e.dst for e in store.get_edges(src=claim.node_id, type=EdgeType.DERIVED_FROM)]
    assert claim.node_id in page_to_claim
    assert "N1" in claim_to_note
    assert store.get_node("N1").source_provenance.doc_id == "A"


def test_changing_primary_note_flags_derived_stale(store, oncology):
    _kb(store)
    ClaimsStage(store, oncology).run(["e1"])
    PageGenerator(store, oncology).generate(["e1"])
    assert not _claims_stale(store, "e1")  # in sync

    apply_correction(store, "N1", "TRIAL-1 OS HR 0.61 (corrected).")
    assert _claims_stale(store, "e1")  # the note version changed -> claims stale

    # Recomputing claims off the corrected note changes the claim's version, which
    # makes the existing page stale (set-equality mismatch) -> regeneration.
    ClaimsStage(store, oncology).run_for_entity("e1")
    page = store.get_node("page_e1")
    assert PageGenerator(store, oncology).is_stale("e1", page)
