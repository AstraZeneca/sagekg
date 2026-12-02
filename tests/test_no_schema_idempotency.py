"""An unexpected prose shape is accepted (no payload to validate); an unknown entity type
quarantines; re-running an unchanged stage is a no-op."""

from __future__ import annotations


from ekg.core import DocFormat, Source
from ekg.decode.types import DecodedDocument, DecodedUnit
from ekg.extract import build_default_registry
from ekg.orchestrate import run_claims, run_generate, run_resolve

from _fakes import decode_and_ingest, FakeExtractLLM, write_doc


def _decoded():
    src = Source(doc_id="d_a", filename="a.md", rel_path="a.md", content_hash="h", format=DocFormat.MD)
    return DecodedDocument(source=src, text="x", units=[DecodedUnit(kind="document", text="x")])


def test_unexpected_prose_shape_is_accepted(oncology):
    # A "weird" note — rambling prose, no recognizable structure. There is no
    # payload schema, so it is accepted as-is.
    reg = build_default_registry(oncology, llm=FakeExtractLLM([
        {"body": "qwerty :: 0.58 // {not a record} <<>>", "entity_refs": []},
    ]))
    notes = reg.extract("abstract", _decoded(), oncology).nodes
    assert notes[0].body == "qwerty :: 0.58 // {not a record} <<>>"


def test_an_undeclared_entity_type_drops_the_mention_not_the_note(oncology):
    """A mention tagged with a type the profile does not declare is dropped and counted; the
    note, its prose and its declared mentions are kept."""
    reg = build_default_registry(oncology, llm=FakeExtractLLM([
        {"body": "M31 was observed with TRIAL-1's instrument.",
         "entity_refs": [{"surface": "M31", "entity_type": "galaxy"},
                         {"surface": "TRIAL-1", "entity_type": "trial"}]},
    ]))
    res = reg.extract("abstract", _decoded(), oncology)
    assert len(res.nodes) == 1 and "M31" in res.nodes[0].body
    assert [r.surface for r in res.nodes[0].entity_refs] == ["TRIAL-1"]
    assert res.dropped_entity_types == {"galaxy": 1}


def test_an_undeclared_entity_type_does_not_quarantine_the_document(project, store):
    write_doc(project.sources_dir, "KEYNOTE-poster.md", "TRIAL-1 hazard ratio 0.58.")
    llm = FakeExtractLLM([{"body": "x", "entity_refs": [{"surface": "M31", "entity_type": "galaxy"}]}])
    report = decode_and_ingest(project, extract_llm=llm, workers=1, store=store)
    assert report.quarantined == 0 and report.ok == 1


def test_rerunning_unchanged_stage_is_noop(project, store):
    write_doc(project.sources_dir, "KEYNOTE-poster.md", "TRIAL-1 hazard ratio 0.58.")
    llm = FakeExtractLLM([{"body": "TRIAL-1 OS HR 0.58.", "page": 1,
                           "entity_refs": [{"surface": "TRIAL-1", "entity_type": "trial"}]}])
    first = decode_and_ingest(project, extract_llm=llm, workers=1, store=store)
    assert first.ok == 1
    second = decode_and_ingest(project, extract_llm=llm, workers=1, store=store)
    assert second.ok == 0 and second.skipped == 1  # idempotent no-op


def test_claims_and_generate_reruns_are_noops(project, store):
    write_doc(project.sources_dir, "KEYNOTE-poster.md", "TRIAL-1 hazard ratio 0.58.")
    llm = FakeExtractLLM([{"body": "TRIAL-1 OS HR 0.58.", "page": 1,
                           "entity_refs": [{"surface": "TRIAL-1", "entity_type": "trial"}]}])
    decode_and_ingest(project, extract_llm=llm, workers=1, store=store)
    # this test exercises claims/generate idempotency with a single alias-typed (trial)
    # entity and no ontologies loaded -> opt into the alias-only resolve deliberately.
    run_resolve(project, store=store, allow_missing_vocab=True)

    c1 = run_claims(project, store=store)
    assert c1.entities_processed >= 1 and c1.claims_built >= 1
    # nothing changed -> the incremental driver does no work
    c2 = run_claims(project, store=store)
    assert c2.entities_processed == 0 and c2.claims_built == 0

    g1 = run_generate(project, store=store)
    assert g1.generated >= 1
    # set-equality skip: no claim's (node, version) moved -> regenerate nothing
    g2 = run_generate(project, store=store)
    assert g2.generated == 0 and g2.skipped >= 1
