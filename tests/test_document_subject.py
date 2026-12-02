"""A document's subject, read from how it opens, anchors the notes that name no subject."""

from __future__ import annotations

from ekg.claims import ClaimsStage, NumericClaimJudge
from ekg.claims.stage import claims_stale_for_entity, entity_has_notes
from ekg.claims.subject import names_only_its_kind, record_shaped, subject_of_opening
from ekg.core import (
    AliasEntry,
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
from ekg.decode import artefact


def test_a_record_identifier_has_letters_and_digits_and_no_spaces():
    assert record_shaped("nct01234567") and record_shaped("anda203687") and record_shaped("mmy-3001")
    assert not record_shaped("her2") and not record_shaped("2019") and not record_shaped("21 cfr 314")


def test_the_subject_is_what_the_first_record_identifier_names():
    names = {"nct01234567": {"e_trial"}, "nct07654321": {"e_other"}, "abc12345": {"e1", "e2"}}
    assert subject_of_opening("NCT01234567 — A study of X. See also NCT07654321.", names) == \
        ("e_trial", "nct01234567")
    assert subject_of_opening("Protocol ZZ99999 (not an entity), NCT01234567", names) is None
    assert subject_of_opening("ABC12345 names two entities", names) is None       # ambiguous
    assert subject_of_opening("HER2-positive disease, 2019", names) is None        # nothing record-shaped


def test_a_mention_of_its_own_kind_is_not_a_name():
    assert names_only_its_kind("the clinical trial", "clinical_trial")
    assert names_only_its_kind("Trials", "clinical_trial")
    assert not names_only_its_kind("NCT01234567", "clinical_trial")
    assert not names_only_its_kind("the study drug", "clinical_trial")


def _store_with_a_record(store, tmp_path):
    root = tmp_path / "decoded_text" / "md"
    artefact.write_txt(root, "D1", "NCT01234567\n\nA Phase 3 study of Drug X.\n\nStatus: recruiting")
    store.set_artefact("decoded_text", root)
    store.add_source(Source(doc_id="D1", filename="D1.txt", rel_path="D1.txt", content_hash="h",
                            format=DocFormat.TXT, authority=Authority.MEDIUM))
    store.upsert_entity(Entity(entity_id="e_trial", type="trial", canonical_name="NCT01234567"))
    store.upsert_entity(Entity(entity_id="e_generic", type="trial", canonical_name="the trial"))
    store.upsert_entity(Entity(entity_id="e_drug", type="asset", canonical_name="Drug X"))
    store.upsert_alias(AliasEntry(entity_type="trial", normalized_surface="nct01234567",
                                  entity_id="e_trial"))

    def note(nid, body, refs):
        return Node(node_id=nid, tier=Tier.PRIMARY, type="trial_result", body=body,
                    entity_refs=[EntityRef(surface=s, entity_type=t, entity_id=e,
                                           resolution=ResolutionMethod.ALIAS) for s, t, e in refs],
                    source_provenance=SourceLocus(doc_id="D1"))
    store.add_nodes([
        note("D1:n0", "The overall status is recruiting.", []),                          # names nothing
        note("D1:n1", "The trial enrolls 300 participants.", [("the trial", "trial", "e_generic")]),
        note("D1:n2", "Drug X is given at 200 mg.", [("Drug X", "asset", "e_drug")]),     # its own name
    ])


def test_notes_that_name_no_subject_or_another_kind_are_built_under_the_documents_subject(store, oncology, tmp_path):
    _store_with_a_record(store, tmp_path)
    ClaimsStage(store, oncology, judge=NumericClaimJudge()).run()
    assert store.document_subjects()["D1"][0] == "e_trial"
    trial_claims = store.get_nodes_for_entity("e_trial", tier=Tier.DERIVED.value, type="claim")
    cited = {e.dst for c in trial_claims for e in store.get_edges(src=c.node_id)}
    # A note naming another kind of entity (the record's drug) is a fact about the record too,
    # so it is filed under both: the trial's claims cite it, and so do the drug's.
    assert {"D1:n0", "D1:n1", "D1:n2"} <= cited
    drug_claims = store.get_nodes_for_entity("e_drug", tier=Tier.DERIVED.value, type="claim")
    assert "D1:n2" in {e.dst for c in drug_claims for e in store.get_edges(src=c.node_id)}
    assert entity_has_notes(store, "e_trial") and not entity_has_notes(store, "e_generic")
    assert entity_has_notes(store, "e_drug")
    # what the build consumed is what the staleness check sees, so nothing is stale after it
    assert not claims_stale_for_entity(store, "e_trial") and not claims_stale_for_entity(store, "e_drug")


def test_the_subject_anchor_can_be_turned_off(store, oncology, tmp_path, monkeypatch):
    _store_with_a_record(store, tmp_path)
    monkeypatch.setenv("EKG_DOCUMENT_SUBJECTS", "0")
    ClaimsStage(store, oncology, judge=NumericClaimJudge()).run()
    assert store.document_subjects() == {}
    assert not entity_has_notes(store, "e_trial") and entity_has_notes(store, "e_generic")


def _ref(surface, etype, eid, how=ResolutionMethod.ALIAS):
    return EntityRef(surface=surface, entity_type=etype, entity_id=eid, resolution=how)


def test_a_same_kind_mention_without_an_identifier_stands_for_the_subject():
    from ekg.claims.stage import _anchor
    subjects = {"D1": ("e_trial_nct01234567", "nct01234567", "trial")}

    def note(ref):
        return Node(node_id="D1:n", tier=Tier.PRIMARY, type="x", body="b", entity_refs=[ref],
                    source_provenance=SourceLocus(doc_id="D1"))
    # minted from the record's title: a stand-in for the subject
    assert _anchor(note(_ref("Phase 3 Study of Drug X", "trial", "e_trial_phase_3_study_of_drug_x")),
                   subjects).entity_id == "e_trial_nct01234567"
    # another record, named by its own identifier, keeps its anchor
    assert _anchor(note(_ref("NCT07654321", "trial", "e_trial_nct07654321")), subjects).entity_id == \
        "e_trial_nct07654321"
    # a vocabulary-resolved entity of the subject's kind keeps its anchor
    assert _anchor(note(_ref("Comparator", "trial", "VOCAB1", ResolutionMethod.TREE)), subjects).entity_id == "VOCAB1"
    # no subject: nothing moves
    assert _anchor(note(_ref("Phase 3 Study of Drug X", "trial", "e_t2")), {}).entity_id == "e_t2"
