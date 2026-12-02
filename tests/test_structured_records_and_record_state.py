"""Records exported as nested labelled fields are read by rule, one note per record carrying its
group's identifiers; a note stating a date its document does not contain is dropped when the
profile asks; the new profile options leave an existing profile's digest alone; and a question
naming a record can see that record's current claims from its latest document."""

from __future__ import annotations

import json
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
from ekg.core.profile import DateRules, GenreSpec, profile_digest
from ekg.decode.types import DecodedDocument
from ekg.extract.base import ExtractorSpec
from ekg.extract.dates import calendar_dates, unverified_dates
from ekg.extract.llm_extractor import LlmExtractor
from ekg.extract.registry import build_default_registry
from ekg.extract.structured import StructuredRecordExtractor
from ekg.profiles import get_profile
from ekg.query.query import GuardConfig, _record_state_claims

# ── dates ────────────────────────────────────────────────────────────────────────────────────────


def test_dates_are_read_in_every_common_form():
    got = calendar_dates("on 2024-03-07, 20240920, March 7, 2024, 7 March 2024, 03/07/2024 and June 2025")
    assert got == {(2024, 3, 7), (2024, 3, None), (2024, 9, 20), (2025, 6, None)}
    assert calendar_dates("in 2024, NCT01234567, 1,234 patients") == set(), "bare years and ids are not dates"


def test_a_date_is_checked_at_the_precision_the_note_states():
    doc = calendar_dates("Completion Date: 2024-08 (ACTUAL). Last update 2025-11-05.")
    assert unverified_dates("completed in August 2024", doc) == []
    assert unverified_dates("completed on August 28, 2024", doc) == [], "the document states only the month"
    assert unverified_dates("estimated completion March 1, 2024", doc) == [(2024, 3, 1)]
    assert unverified_dates("updated 2025-11-06", calendar_dates("updated 2025-11-05")) == [(2025, 11, 6)]
    both = calendar_dates("Start Date: 2008-04. First posted 2008-04-15.")
    assert unverified_dates("The study started on April 1, 2008.", both) == [], \
        "a month the document states alone still counts beside another day in that month"
    assert unverified_dates("Approved on 7 March 2024.", calendar_dates("2024-03-07")) == []


class _OneCallLLM:
    def __init__(self, notes):
        self._notes = notes

    def extract(self, system, prompt, *, tier):
        return json.dumps({"notes": [{"body": b} for b in self._notes], "dates": []})


def _decoded(text, doc_id="d1", fmt=DocFormat.TXT):
    return DecodedDocument(source=Source(doc_id=doc_id, filename=f"{doc_id}.txt", rel_path=f"{doc_id}.txt",
                                         content_hash="h", format=fmt), text=text)


def test_a_note_stating_a_date_the_document_lacks_is_dropped_only_when_asked():
    base = get_profile("pharma")
    spec = ExtractorSpec(genre="memo", prompt="Extract.", entity_types=base.entity_types)
    llm = _OneCallLLM(["The trial completed on 2024-08-28.", "Completion is estimated for March 1, 2024."])
    doc = _decoded("Primary completion: 2024-08-28 (actual).")
    assert len(LlmExtractor(spec, llm).extract(doc, base).nodes) == 2, "off by default"
    on = base.model_copy(update={"date_rules": DateRules(verify_extracted_dates=True)})
    res = LlmExtractor(spec, llm).extract(doc, on)
    assert [n.body for n in res.nodes] == ["The trial completed on 2024-08-28."]
    assert res.dropped_unverified_dates == 1


# ── structured records ───────────────────────────────────────────────────────────────────────────

_EXPORT = """### Item 1

- **Submissions**:

  - **Submission 1**:

**Submission type**: ORIG

**Submission number**: 1

**Submission status date**: 20200101

    - **Application docs**:

      - **Application doc 1**:

**Type**: Letter

**Date**: 20200102

  - **Submission 2**:

**Submission type**: SUPPL

**Submission number**: 14

**Submission class code description**: Labeling

**Application number**: APP000123

**Sponsor name**: ACME PHARMA

- **Summary**:

**Application number**: APP000123

**Generic name**: widgetmab

**Manufacturer name**: A Ltd, B Inc

### Item 2

- **Submissions**:

  - **Submission 1**:

**Submission type**: ORIG

**Submission number**: 1

**Application number**: APP000999
"""


def _structured():
    profile = get_profile("pharma")
    spec = ExtractorSpec(genre="application_history", prompt="Extract.", entity_types=profile.entity_types)
    return StructuredRecordExtractor(spec, entity_fields={"generic name": "asset"}), profile


def test_each_record_becomes_a_note_carrying_its_groups_identifier():
    ex, profile = _structured()
    notes = ex.extract(_decoded(_EXPORT), profile).nodes
    assert [n.title for n in notes] == ["APP000123 · Item 1 · Submission 1", "APP000123 · Item 1 · Submission 2",
                                       "APP000999 · Item 2 · Submission 1"]
    first, second = notes[0].body, notes[1].body
    assert first.startswith("Application number: APP000123. Generic name: widgetmab.")
    assert "Sponsor name: ACME PHARMA" in first, "a group field after the last record is the group's"
    assert "Submission class code description" not in first, "a record's own field stays with it"
    assert "Submission class code description: Labeling" in second
    assert "Manufacturer name" not in first, "a value listing several things is not copied"
    assert "Application doc 1: Type: Letter. Date: 20200102." in first, "a nested record joins its parent"
    assert ("widgetmab", "asset") in {(r.surface, r.entity_type) for r in notes[0].entity_refs}


def test_a_document_without_records_goes_to_the_fallback():
    ex, profile = _structured()
    spec = ex.spec
    fallback = LlmExtractor(spec, _OneCallLLM(["A letter about the application."]))
    res = StructuredRecordExtractor(spec, fallback=fallback).extract(_decoded("Dear sponsor, ..."), profile)
    assert [n.body for n in res.nodes] == ["A letter about the application."]


def test_a_structured_genre_is_routed_to_the_record_extractor():
    profile = get_profile("pharma")
    g = profile.genres[0].model_copy(update={"structured": True})
    reg = build_default_registry(profile.model_copy(update={"genres": (g, *profile.genres[1:])}),
                                 llm=_OneCallLLM([]))
    assert isinstance(reg.get(g.name), StructuredRecordExtractor)
    assert not isinstance(reg.get(profile.genres[1].name), StructuredRecordExtractor)


# ── profile digest ───────────────────────────────────────────────────────────────────────────────


def test_the_new_options_at_their_defaults_leave_the_digest_alone():
    base = get_profile("pharma")
    explicit = base.model_copy(update={
        "genres": tuple(g.model_copy(update={"structured": False, "field_entity_types": {}}) for g in base.genres),
        "date_rules": (base.date_rules or DateRules()).model_copy(update={"verify_extracted_dates": False})
        if base.date_rules is not None else None})
    assert profile_digest(explicit) == profile_digest(base)
    on = base.model_copy(update={"genres": (base.genres[0].model_copy(update={"structured": True}),
                                            *base.genres[1:])})
    assert profile_digest(on) != profile_digest(base)
    assert GenreSpec(name="x").structured is False


# ── record state at query time ───────────────────────────────────────────────────────────────────


def _src(store, doc_id, day):
    store.add_source(Source(doc_id=doc_id, filename=f"{doc_id}.txt", rel_path=f"{doc_id}.txt", content_hash=doc_id,
                            format=DocFormat.TXT, authority=Authority.MEDIUM,
                            valid_time=TemporalValue(start=day, end=day)))


def test_a_named_records_claims_from_its_latest_document_are_found(store):
    store.upsert_entity(Entity(entity_id="e_t", type="trial", canonical_name="ABC-1234"))
    for doc, day in (("v1", date(2019, 1, 1)), ("v2", date(2021, 1, 1)), ("v3", date(2024, 9, 1))):
        _src(store, doc, day)
    ref = [EntityRef(surface="ABC-1234", entity_type="trial", entity_id="e_t", resolution=ResolutionMethod.ALIAS)]
    rows = [("v1", "c1", "The completion date is estimated for 2022-01."),
            ("v2", "c2", "The completion date is estimated for March 1, 2024."),
            ("v3", "c3", "The completion date was 2024-08-28, actual."),
            ("v3", "c4", "The trial enrolled 120 participants.")]
    nodes, edges = [], []
    for doc, cid, text in rows:
        nodes += [Node(node_id=f"n_{cid}", tier=Tier.PRIMARY, type="trial_timeline", entity_refs=ref, body=text,
                       source_provenance=SourceLocus(doc_id=doc)),
                  Node(node_id=cid, tier=Tier.DERIVED, type="claim", entity_refs=ref, body=text, proposition=text)]
        edges.append(Edge(type=EdgeType.DERIVED_FROM, src=cid, dst=f"n_{cid}", strength=Strength.MEDIUM))
    store.add_nodes(nodes)
    store.add_edges(edges)
    got = [c.node_id for c in _record_state_claims(store, "e_t", ["when", "did", "completion", "date"])]
    assert got == ["c3"], "only the latest document's claims, and only those about what is asked"
    assert _record_state_claims(store, "e_t", []) == []
    assert GuardConfig().record_state is False
