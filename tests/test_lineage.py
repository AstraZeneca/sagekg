"""Source lineage — the third identity: is this document a later revision of that one?

Covers the propose / veto / adjudicate / persist chain (`ekg/lineage/`), the source card's lineage
clause, and the claims stage's revision pass. No LLM: `resolve_lineage(use_llm=False)` takes the
signals-unanimous route, and the claims stage falls back to `numeric_revision_verdicts`.
"""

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
    source_card,
)
from ekg.lineage import REVISION_ROLES, SourceView, build_views, propose, resolve_lineage
from ekg.lineage.signals import LineageCandidate
from ekg.lineage import adjudicate as adj
from ekg.lineage.adjudicate import _describe, lineage_from, signals_unanimous
from ekg.lineage.guard import veto, veto_reason


def _vt(d: date, *, role: DateRole = DateRole.UPDATED_AT, conf: Ordinal = Ordinal.HIGH) -> TemporalValue:
    return TemporalValue(start=d, precision=DatePrecision.DAY, role=role,
                         source=DateSource.CONTENT, confidence=conf)


def _view(doc_id: str, d: date, *, tokens: set[str], ids: set[str] = frozenset(),
          ents: set[str] = frozenset({"e1"}), role: str = DateRole.UPDATED_AT.value,
          conf: Ordinal = Ordinal.HIGH, chash: str | None = None, head: str = "") -> SourceView:
    return SourceView(doc_id=doc_id, filename=f"{doc_id}.pdf", content_hash=chash or doc_id,
                      valid_time=_vt(d, conf=conf), date_role=role, tokens=set(tokens),
                      ids=set(ids), entity_ids=set(ents), note_titles=[f"{doc_id} title"], head=head)


# --------------------------------------------------------------------------- signals (propose)
_BODY = {"dose", "milligrams", "primary", "measure", "cohort", "schedule", "eligible", "site"}


def test_a_document_and_its_own_revision_are_proposed():
    old = _view("A", date(2019, 3, 14), tokens=_BODY | {"survival"}, ids={"vol-301"})
    new = _view("B", date(2021, 6, 2), tokens=_BODY | {"progression"}, ids={"vol-301"})
    other = _view("C", date(2020, 1, 5), tokens={"unrelated", "quarterly", "revenue", "segment"},
                  ids={"fy-2020"}, ents={"e9"})
    cands = propose([old, new, other], revision_roles=REVISION_ROLES)
    assert [(c.new.doc_id, c.old.doc_id) for c in cands] == [("B", "A")]
    c = cands[0]
    assert "ordered_time" in c.signals and "near_duplicate_content" in c.signals
    assert c.shared_ids == ["vol-301"]


def test_time_order_alone_never_proposes_a_pair():
    """Every corpus has two documents with different dates; that is not a revision relation."""
    a = _view("A", date(2019, 1, 1), tokens={"alpha", "beta", "gamma", "delta"})
    b = _view("B", date(2020, 1, 1), tokens={"epsilon", "zeta", "eta", "theta"})
    assert propose([a, b], revision_roles=REVISION_ROLES) == []


def test_same_day_documents_do_not_order():
    a = _view("A", date(2020, 1, 1), tokens=_BODY, ids={"vol-301"})
    b = _view("B", date(2020, 1, 1), tokens=_BODY, ids={"vol-301"})
    assert propose([a, b], revision_roles=REVISION_ROLES) == []


def test_a_weak_date_cannot_propose_a_lineage():
    """The gate matches the claims stage's: a metadata-floor date may not drive a hard edge."""
    a = _view("A", date(2019, 1, 1), tokens=_BODY, ids={"vol-301"}, conf=Ordinal.LOW)
    b = _view("B", date(2021, 1, 1), tokens=_BODY, ids={"vol-301"}, conf=Ordinal.LOW)
    assert propose([a, b], revision_roles=REVISION_ROLES) == []


def test_revision_role_is_only_a_signal_when_the_caller_declares_it():
    """The engine must not name the roles that mean 'this document has versions'."""
    a = _view("A", date(2019, 1, 1), tokens=_BODY, ids={"vol-301"})
    b = _view("B", date(2021, 1, 1), tokens=_BODY, ids={"vol-301"})
    assert "revision_role" not in propose([a, b])[0].signals
    assert "revision_role" in propose([a, b], revision_roles=REVISION_ROLES)[0].signals


# --------------------------------------------------------------------------- guard (veto)
def test_identical_content_is_a_duplicate_not_a_revision():
    a = _view("A", date(2019, 1, 1), tokens=_BODY, ids={"vol-301"}, chash="same")
    b = _view("B", date(2021, 1, 1), tokens=_BODY, ids={"vol-301"}, chash="same")
    cands = propose([a, b], revision_roles=REVISION_ROLES)
    survivors, blocked = veto(cands)
    assert survivors == [] and "duplicate" in blocked[("B", "A")]


def test_sibling_records_of_one_programme_are_vetoed():
    """Template-written siblings can look more alike than a document and its revision; competing
    rare identifiers are what rule them out."""
    a = _view("A", date(2019, 1, 1), tokens=_BODY, ids={"vol-301"})
    b = _view("B", date(2021, 1, 1), tokens=_BODY, ids={"vol-302"})
    cands = propose([a, b], revision_roles=REVISION_ROLES)
    assert cands, "the pair must be PROPOSED — the veto, not the blocker, is what rejects it"
    survivors, blocked = veto(cands)
    assert survivors == [] and "distinct records" in blocked[("B", "A")]


_EVENT = frozenset({DateRole.PRESENTED_AT.value})


def _event_pair(role: str = DateRole.PRESENTED_AT.value):
    a = _view("A", date(2023, 6, 2), tokens=_BODY, ids={"vol-301"}, role=role)
    b = _view("B", date(2024, 6, 1), tokens=_BODY, ids={"vol-301"}, role=role)
    cands = propose([a, b], revision_roles=REVISION_ROLES)
    assert cands, "the pair must be PROPOSED — the veto is what rejects it"
    return cands


def test_two_documents_dated_at_two_separate_events_are_vetoed_when_the_profile_says_so():
    """A deck from one meeting is never a revision of a deck from another meeting."""
    survivors, blocked = veto(_event_pair(), event_roles=_EVENT)
    assert survivors == [] and "two separate events" in blocked[("B", "A")]


def test_event_dated_documents_are_not_vetoed_by_default():
    survivors, blocked = veto(_event_pair())
    assert len(survivors) == 1 and blocked == {}


def test_a_role_the_profile_does_not_name_is_not_an_event():
    survivors, _ = veto(_event_pair(DateRole.UPDATED_AT.value), event_roles=_EVENT)
    assert len(survivors) == 1


def test_overlapping_event_dates_are_not_two_separate_events():
    cand = _event_pair()[0]
    cand.old.valid_time = cand.new.valid_time
    assert veto_reason(cand, event_roles=_EVENT) is None


def test_two_days_of_one_congress_are_two_events():
    """Day-dated decks from two days of one multi-day congress are separate meetings (the
    Saturday and the Monday debrief), so they are vetoed too (human call)."""
    sat = _view("A", date(2025, 6, 1), tokens=_BODY, ids={"vol-301"}, role=DateRole.PRESENTED_AT.value)
    mon = _view("B", date(2025, 6, 3), tokens=_BODY, ids={"vol-301"}, role=DateRole.PRESENTED_AT.value)
    assert propose([sat, mon], revision_roles=REVISION_ROLES, event_roles=_EVENT) == []
    cand = propose([sat, mon], revision_roles=REVISION_ROLES)[0]
    assert "two separate events" in (veto_reason(cand, event_roles=_EVENT) or "")


def test_two_events_do_not_crowd_a_real_revision_out_of_the_proposals():
    """Each source gets few proposals. Decks from other meetings, more alike than the source's
    real revision, are dropped before that cap, so they cannot take the revision's place."""
    ev = DateRole.PRESENTED_AT.value
    deck = _view("X", date(2024, 6, 1), tokens=_BODY, role=ev)
    others = [_view(f"E{y}", date(y, 6, 1), tokens=_BODY | {f"note{y}"}, role=ev) for y in (2020, 2021, 2022)]
    revised = _view("R", date(2025, 3, 1), tokens=_BODY - {"site"} | {"amended"})
    # Unrelated sources, so the shared wording is not this corpus's stopwords.
    filler = [_view(f"F{i}", date(2018, 1, 1), tokens={f"other{i}", f"words{i}"}) for i in range(3)]
    views = [deck, *others, revised, *filler]
    pairs = lambda cands: {(c.new.doc_id, c.old.doc_id) for c in cands}
    assert ("R", "X") not in pairs(propose(views))   # the other meetings' decks take X's places
    kept = pairs(propose(views, event_roles=_EVENT))
    assert ("R", "X") in kept and not any(n in {"X", "E2021", "E2022"} for n, _ in kept)


def test_resolve_lineage_without_an_llm_obeys_the_event_roles(store):
    """The no-LLM path is vetoed the same way: a unanimous pair dated in an event role is not
    recorded."""
    _pair_store(store)
    assert resolve_lineage(store, use_llm=False, event_roles=frozenset({DateRole.UPDATED_AT.value})) == []
    assert [(l.new_doc_id, l.old_doc_id) for l in resolve_lineage(store, use_llm=False)] == [("B", "A")]


def _event_store(store, days=(date(2023, 6, 2), date(2024, 6, 1))):
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="VOL-301"))
    for doc, d in zip(("A", "B"), days):
        store.add_source(Source(doc_id=doc, filename=f"{doc}.pdf", rel_path=f"{doc}.pdf", content_hash=doc,
                                format=DocFormat.PDF, valid_time=_vt(d, role=DateRole.PRESENTED_AT)))
    _note(store, "N1", "A", "VOL-301 assigns 200 milligrams once daily to the experimental cohort.")
    _note(store, "N2", "B", "VOL-301 assigns 300 milligrams once daily to the experimental cohort.")


def test_two_events_never_reach_the_adjudicator(store, monkeypatch):
    _event_store(store)
    calls = _answers(monkeypatch, adj.REVISION)
    assert resolve_lineage(store, use_llm=True, event_roles=_EVENT) == [] and calls == []
    assert [(l.new_doc_id, l.old_doc_id) for l in resolve_lineage(store, use_llm=True)] == [("B", "A")]


def test_a_stored_revision_the_guard_now_vetoes_is_removed(store):
    """A relation recorded before the profile named its event roles goes at the next lineage
    pass; with the default it stays."""
    _event_store(store)
    store.put_source_lineage(SourceLineage(new_doc_id="B", old_doc_id="A", method="llm_adjudicated",
                                           basis="the 2024 deck revises the 2023 deck"))
    assert len(resolve_lineage(store, use_llm=False)) == 1
    assert resolve_lineage(store, use_llm=False, event_roles=_EVENT) == []
    assert store.get_source_lineage("A") is None


def test_with_default_settings_no_stored_revision_is_removed(store):
    """The stored-relation pass checks only the event roles: with none set, a recorded revision
    stays even when another guard check would now refuse it as a new proposal."""
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="VOL-301"))
    store.upsert_entity(Entity(entity_id="e2", type="trial", canonical_name="VOL-302"))
    _src(store, "A", date(2019, 3, 14))
    _src(store, "B", date(2021, 6, 2))
    _note(store, "N1", "A", "VOL-301 assigns 200 milligrams once daily to the experimental cohort.")
    store.add_nodes([Node(node_id="N2", tier=Tier.PRIMARY, type="trial_result",
                          body="VOL-302 assigns 300 milligrams once daily to the experimental cohort.",
                          entity_refs=[EntityRef(surface="VOL-302", entity_type="trial", entity_id="e2",
                                                 resolution=ResolutionMethod.ALIAS)],
                          source_provenance=SourceLocus(doc_id="B", page=1))])
    store.put_source_lineage(SourceLineage(new_doc_id="B", old_doc_id="A", method="llm_adjudicated",
                                           basis="amendment 2 of the same record"))
    views = {v.doc_id: v for v in build_views(store)}
    cand = LineageCandidate(new=views["B"], old=views["A"], signals=[], score=0.0)
    assert "barely overlap" in (veto_reason(cand) or "")   # a new proposal would be refused
    assert [(l.new_doc_id, l.old_doc_id) for l in resolve_lineage(store, use_llm=False)] == [("B", "A")]


def test_different_subjects_are_vetoed_however_similar_the_wording():
    a = _view("A", date(2019, 1, 1), tokens=_BODY, ids={"vol-301"}, ents={"e1", "e2", "e3"})
    b = _view("B", date(2021, 1, 1), tokens=_BODY, ids={"vol-301"}, ents={"e7", "e8", "e9"})
    cand = propose([a, b], revision_roles=REVISION_ROLES)[0]
    assert "barely overlap" in (veto_reason(cand) or "")


# --------------------------------------------------------------------------- adjudicate
def test_signals_unanimous_is_stricter_than_the_adjudicated_path():
    a = _view("A", date(2019, 1, 1), tokens=_BODY, ids={"vol-301"})
    b = _view("B", date(2021, 1, 1), tokens=_BODY, ids={"vol-301"})
    with_role = propose([a, b], revision_roles=REVISION_ROLES)[0]
    without_role = propose([a, b])[0]
    assert signals_unanimous(with_role)
    assert not signals_unanimous(without_role)  # a missing signal is declined, not assumed


def test_a_missing_identifier_is_not_a_disagreement():
    """An identifier present in only one version does not block unanimity; an earlier version may
    name its subject by title alone."""
    old = _view("A", date(2019, 1, 1), tokens=_BODY, ids=set())
    new = _view("B", date(2021, 1, 1), tokens=_BODY, ids={"vol-301"})
    cand = propose([old, new], revision_roles=REVISION_ROLES)[0]
    assert "shared_rare_identifier" not in cand.signals
    assert signals_unanimous(cand)


def test_competing_identifiers_are_never_unanimous():
    """Each document carrying its own identifier marks two sibling records; the rule agrees with
    the guard's veto regardless of shared wording."""
    a = _view("A", date(2019, 1, 1), tokens=_BODY, ids={"vol-301"})
    b = _view("B", date(2021, 1, 1), tokens=_BODY, ids={"vol-302"})
    assert not signals_unanimous(propose([a, b], revision_roles=REVISION_ROLES)[0])


def test_the_basis_never_falls_back_to_empty():
    """The basis lands on a `supersedes` edge, and an unlabelled supersession is an assertion."""
    a = _view("A", date(2019, 1, 1), tokens=_BODY, ids={"vol-301"})
    b = _view("B", date(2021, 1, 1), tokens=_BODY, ids={"vol-301"})
    lin = lineage_from(propose([a, b], revision_roles=REVISION_ROLES)[0],
                       method="signals_unanimous", basis="")
    assert lin.basis and lin.new_doc_id == "B" and lin.old_doc_id == "A"


def test_the_adjudicator_is_shown_how_each_document_opens():
    """The adjudicator prompt includes a truncated sample of each document's opening, since a
    content-hash filename does not identify the document."""
    head = ("Trial Overview: The study titled 'Volnaratinib in Previously Treated Advanced Solid "
            "Tumours (VOL-301)' is a Phase 3 trial. " + "padding. " * 100)
    shown = _describe(_view("B", date(2021, 1, 1), tokens=_BODY, head=head), "card")
    assert "opens: Trial Overview" in shown and "VOL-301" in shown
    assert len(shown) < len(head), "the opening is a sample, not the document"
    assert "padding" not in shown[-1 - len("padding"):]  # truncated, not sent whole
    assert len([l for l in shown.splitlines() if "opens:" in l]) == 1


def test_the_detectors_reach_the_prompt_as_meanings_not_as_names():
    """Every signal a candidate can carry has a prose description for the prompt, and the prose
    does not just repeat the signal name."""
    from ekg.lineage.adjudicate import _SIGNAL_PROSE
    every_signal = {"ordered_time", "revision_role", "near_duplicate_content",
                    "shared_rare_identifier", "identifier_assisted_content"}
    assert every_signal <= set(_SIGNAL_PROSE), "a signal with no prose reaches the model as a name"
    assert not any(k in v for k, v in _SIGNAL_PROSE.items()), "prose that repeats the name explains nothing"


def test_the_adjudicator_is_told_that_a_revision_differs_from_what_it_revises():
    """The system prompt states that content differences are not evidence of distinct documents,
    since every real revision differs from what it revises."""
    from ekg.lineage.adjudicate import _SYSTEM
    assert "Content differences are NOT evidence for DISTINCT" in _SYSTEM
    # The prompt does not add a general preference for DISTINCT.
    assert _SYSTEM.count("Prefer DISTINCT") == 0


def test_a_document_with_no_opening_fact_simply_omits_the_line():
    """A view with no opening text omits the 'opens:' line rather than showing an empty label."""
    shown = _describe(_view("B", date(2021, 1, 1), tokens=_BODY), "card")
    assert "opens:" not in shown and "states:" in shown


# --------------------------------------------------------------------------- the store + the card
def _src(store, doc_id: str, d: date, *, authority=Authority.HIGH, chash: str | None = None):
    store.add_source(Source(doc_id=doc_id, filename=f"{doc_id}.pdf", rel_path=f"{doc_id}.pdf",
                            content_hash=chash or doc_id, format=DocFormat.PDF, doc_date=d,
                            valid_time=_vt(d), authority=authority))


def _note(store, nid: str, doc: str, body: str, note_type: str = "trial_result"):
    store.add_nodes([Node(node_id=nid, tier=Tier.PRIMARY, type=note_type, title=body[:40], body=body,
                          entity_refs=[EntityRef(surface="VOL-301", entity_type="trial",
                                                 entity_id="e1", resolution=ResolutionMethod.ALIAS)],
                          source_provenance=SourceLocus(doc_id=doc, page=1))])


def test_lineage_round_trips_and_is_readable_from_either_side(store):
    _src(store, "A", date(2019, 3, 14))
    _src(store, "B", date(2021, 6, 2))
    store.put_source_lineage(SourceLineage(new_doc_id="B", old_doc_id="A", method="test",
                                           basis="version 2 of the same record"))
    assert store.get_source_lineage("B").old_doc_id == "A"
    assert store.get_source_lineage("A").new_doc_id == "B"
    assert len(store.list_source_lineage()) == 1


def test_the_source_card_states_the_revision_relation_in_prose(store):
    _src(store, "A", date(2019, 3, 14))
    _src(store, "B", date(2021, 6, 2))
    lin = SourceLineage(new_doc_id="B", old_doc_id="A", method="test",
                        basis="version 2 of the same record")
    later = source_card(store.get_source("B"), lin)
    earlier = source_card(store.get_source("A"), lin)
    assert "revises" in later and "version 2 of the same record" in later
    assert "EARLIER version" in earlier
    # a card must never expose an internal identifier to a reader
    assert "old_doc_id" not in later and "doc_id" not in earlier


def test_putting_lineage_refreshes_the_indexed_cards(store):
    """Recording a lineage refreshes the indexed source cards, so the relation is searchable."""
    _src(store, "A", date(2019, 3, 14))
    _src(store, "B", date(2021, 6, 2))
    _note(store, "N1", "A", "VOL-301 dose is 200 mg.")
    _note(store, "N2", "B", "VOL-301 dose is 300 mg.")
    store.put_source_lineage(SourceLineage(new_doc_id="B", old_doc_id="A", method="test",
                                           basis="amendment 2 of the same record"))
    hits = store.search("amendment")
    assert hits, "the recorded relation must be searchable"


def test_resolve_lineage_end_to_end_without_an_llm(store):
    """`use_llm=False` exercises the whole chain on the signals-unanimous rule."""
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="VOL-301"))
    _src(store, "A", date(2019, 3, 14))
    _src(store, "B", date(2021, 6, 2))
    _note(store, "N1", "A", "VOL-301 assigns 200 milligrams once daily to the experimental cohort.")
    _note(store, "N2", "B", "VOL-301 assigns 300 milligrams once daily to the experimental cohort.")
    out = resolve_lineage(store, use_llm=False)
    assert [(l.new_doc_id, l.old_doc_id) for l in out] == [("B", "A")]
    assert "revision_role" in out[0].signals


def test_resolve_lineage_is_idempotent(store):
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="VOL-301"))
    _src(store, "A", date(2019, 3, 14))
    _src(store, "B", date(2021, 6, 2))
    _note(store, "N1", "A", "VOL-301 assigns 200 milligrams once daily to the experimental cohort.")
    _note(store, "N2", "B", "VOL-301 assigns 300 milligrams once daily to the experimental cohort.")
    first = resolve_lineage(store, use_llm=False)
    second = resolve_lineage(store, use_llm=False)
    assert len(first) == len(second) == 1
    assert first[0].decided_at == second[0].decided_at  # not re-adjudicated


def test_build_views_carries_each_documents_opening_fact(store):
    """A view's head is the document's first note in reading order."""
    _src(store, "A", date(2019, 3, 14))
    _note(store, "A:n0", "A", "VOL-301 is a randomised phase 3 study of volnaratinib.")
    _note(store, "A:n5", "A", "The dose is 200 milligrams once daily.")
    view = build_views(store)[0]
    assert view.head.endswith("randomised phase 3 study of volnaratinib.")
    assert "200 milligrams" not in view.head


def test_build_views_opens_with_the_documents_own_text_when_it_is_recorded(store, tmp_path):
    """With decoded text recorded, a view's head is how the text opens, without the decoder's
    annotations: a document's first note can be a value that changes between revisions."""
    from ekg.decode import artefact

    root = tmp_path / "decoded_text" / "md"
    artefact.write_txt(root, "A", "=== Document parser messages ===\nOCR on page 1.\n\n"
                                  "<!-- pdf-page: 1 -->\nVOL-301 Protocol\n\nStatus: recruiting")
    store.set_artefact("decoded_text", root)
    _src(store, "A", date(2019, 3, 14))
    _note(store, "A:n0", "A", "The status is recruiting.")
    head = build_views(store)[0].head
    assert head.startswith("VOL-301 Protocol") and "parser messages" not in head


def test_an_unsure_adjudicator_falls_back_to_the_detectors(store, monkeypatch):
    """An UNSURE verdict falls back to the signals-unanimous rule, and `method` records that
    route."""
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="VOL-301"))
    _src(store, "A", date(2019, 3, 14))
    _src(store, "B", date(2021, 6, 2))
    _note(store, "N1", "A", "VOL-301 assigns 200 milligrams once daily to the experimental cohort.")
    _note(store, "N2", "B", "VOL-301 assigns 300 milligrams once daily to the experimental cohort.")
    monkeypatch.setattr(adj, "adjudicate", lambda *a, **k: (adj.UNSURE, ""))
    out = resolve_lineage(store, use_llm=True)
    assert [(l.new_doc_id, l.old_doc_id) for l in out] == [("B", "A")]
    assert out[0].method == "signals_unanimous_after_unsure"
    assert out[0].basis, "a supersession the model did not rule on still owes a reader its basis"


def test_a_distinct_verdict_is_obeyed_however_much_the_detectors_agree(store, monkeypatch):
    """A DISTINCT verdict rejects the pair even when the signals are unanimous."""
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="VOL-301"))
    _src(store, "A", date(2019, 3, 14))
    _src(store, "B", date(2021, 6, 2))
    _note(store, "N1", "A", "VOL-301 assigns 200 milligrams once daily to the experimental cohort.")
    _note(store, "N2", "B", "VOL-301 assigns 300 milligrams once daily to the experimental cohort.")
    monkeypatch.setattr(adj, "adjudicate", lambda *a, **k: (adj.DISTINCT, "two sibling records"))
    assert resolve_lineage(store, use_llm=True) == []


def _revision_pairs(store, n: int) -> None:
    """`n` independent records, each with one revision: `B<i>` revises `A<i>`."""
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="VOL-301"))
    for i in range(n):
        _src(store, f"A{i}", date(2019, 3, 1 + i))
        _src(store, f"B{i}", date(2021, 6, 1 + i))
        _note(store, f"NA{i}", f"A{i}", f"VOL-30{i} assigns 200 milligrams once daily to the cohort.")
        _note(store, f"NB{i}", f"B{i}", f"VOL-30{i} assigns 300 milligrams once daily to the cohort.")


def test_parallel_adjudication_records_what_the_serial_pass_records(monkeypatch):
    """The calls run concurrently and finish out of order; the store still receives the same
    relations in the same order as a one-at-a-time pass."""
    import random
    import threading
    import time

    from ekg.store import SqliteStore

    verdict_of = [adj.REVISION, adj.DISTINCT, adj.UNSURE, adj.REVISION, adj.UNREACHED]
    lock, live, peak = threading.Lock(), [0], [0]

    def fake(cand, **_):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(random.uniform(0.0, 0.03))
        with lock:
            live[0] -= 1
        i = int(cand.new.doc_id[1:])
        return verdict_of[i % len(verdict_of)], f"basis {i}"

    monkeypatch.setattr(adj, "adjudicate", fake)
    out = {}
    for workers in (1, 4):
        s = SqliteStore(":memory:")
        _revision_pairs(s, 10)
        out[workers] = [(l.new_doc_id, l.old_doc_id, l.method, l.basis)
                        for l in resolve_lineage(s, use_llm=True, workers=workers)]
        s.close()
    assert peak[0] > 1, "the calls never overlapped"
    assert out[4] == out[1]
    assert [p[0] for p in out[1]] == ["B0", "B3", "B5", "B8"]  # the REVISION verdicts


def test_a_failed_write_cancels_the_calls_still_queued(monkeypatch, store):
    """An exception in the pass must not leave the pool spending on pairs nobody will read."""
    import time

    calls = []

    def fake(cand, **_):
        calls.append(cand.new.doc_id)
        time.sleep(0.05)
        return adj.REVISION, "same record"

    def boom(_):
        raise RuntimeError("disk full")

    _revision_pairs(store, 10)
    monkeypatch.setattr(adj, "adjudicate", fake)
    monkeypatch.setattr(store, "put_source_lineage", boom)
    # Held, as a caller that logs the traceback holds it: that keeps the pass's frame alive, so
    # only an explicit close, not garbage collection, can stop the pool.
    with pytest.raises(RuntimeError, match="disk full") as held:
        resolve_lineage(store, use_llm=True, workers=2)
    time.sleep(0.4)  # long enough for every queued call to run, had it not been cancelled
    assert len(calls) < 10 and held.value


def test_build_views_ignores_a_source_with_no_notes(store):
    _src(store, "A", date(2019, 3, 14))
    _src(store, "B", date(2021, 6, 2))
    _note(store, "N1", "A", "VOL-301 assigns 200 milligrams daily.")
    assert [v.doc_id for v in build_views(store)] == ["A"]


# --------------------------------------------------------------------------- the claims revision pass
class _NoConflictJudge:
    """Judge stub returning one claim per note and no contradictions, as for a revision that
    rewrote a statement; `revision_verdicts` returns a fixed verdict for every pair."""

    def __init__(self, verdict: str = "REPLACES") -> None:
        self.verdict = verdict
        self.pairs_seen: list[tuple[str, str]] = []

    def judge(self, notes):
        from ekg.claims.judge import ClaimSpec, ClusterJudgment
        return ClusterJudgment(
            claims=[ClaimSpec(proposition=n.body, support_note_ids=[n.node_id]) for n in notes],
            contradictions=[],
        )

    def revision_verdicts(self, pairs):
        self.pairs_seen += [(p.older, p.newer) for p in pairs]
        return [(self.verdict, "both state the trial's primary measure") for _ in pairs]


def _two_versions(store, older_body: str, newer_body: str, note_type: str = "trial_result",
                  *, link: bool = True):
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="VOL-301"))
    _src(store, "A", date(2019, 3, 14))
    _src(store, "B", date(2021, 6, 2))
    _note(store, "N1", "A", older_body, note_type)
    _note(store, "N2", "B", newer_body, note_type)
    if link:
        resolve_lineage(store, use_llm=False)


#: A revision that replaced one measure with another; no contradiction gate pairs these values.
_OLD_ENDPOINT = "VOL-301 names overall survival as its primary measure for the experimental cohort."
_NEW_ENDPOINT = "VOL-301 names progression-free survival as its primary measure for the cohort."


def test_a_rewritten_statement_is_superseded_even_though_no_contradiction_was_found(store, oncology):
    """With no contradiction from the judge, the lineage supplies the pair and its direction, and
    the earlier claim is superseded."""
    _two_versions(store, _OLD_ENDPOINT, _NEW_ENDPOINT)
    judge = _NoConflictJudge()
    ClaimsStage(store, oncology, judge=judge).run(["e1"])
    assert judge.pairs_seen, "the revision pass must have asked about the pair"
    sup = store.get_edges(type=EdgeType.SUPERSEDES)
    con = store.get_edges(type=EdgeType.CONTRADICTS)
    assert len(sup) == 1 and len(con) == 1
    assert "primary measure" in (sup[0].provenance or ""), "a supersession must carry its basis"
    superseded = store.get_node(sup[0].dst)
    assert "overall survival" in superseded.proposition   # the earlier statement is the one retired
    current = store.get_node(sup[0].src)
    assert "progression-free" in current.proposition and not current.contested


def test_different_aspect_writes_nothing(store, oncology):
    """A DIFFERENT_ASPECT verdict writes no edge."""
    _two_versions(store, _OLD_ENDPOINT, "VOL-301 opened 14 additional sites in the same year.")
    ClaimsStage(store, oncology, judge=_NoConflictJudge("DIFFERENT_ASPECT")).run(["e1"])
    assert store.get_edges(type=EdgeType.SUPERSEDES) == []
    assert store.get_edges(type=EdgeType.CONTRADICTS) == []


def test_same_writes_nothing(store, oncology):
    """A revision that restated a statement unchanged is not a change."""
    _two_versions(store, _OLD_ENDPOINT, _OLD_ENDPOINT + " Unchanged in this version.")
    ClaimsStage(store, oncology, judge=_NoConflictJudge("SAME")).run(["e1"])
    assert store.get_edges(type=EdgeType.SUPERSEDES) == []


def test_no_lineage_means_no_revision_pass(store, oncology, monkeypatch):
    """Without a lineage, date order alone does not trigger the revision pass.

    `resolve_lineage` is stubbed because the claims stage otherwise resolves lineage itself."""
    _two_versions(store, _OLD_ENDPOINT, _NEW_ENDPOINT, link=False)
    monkeypatch.setattr("ekg.lineage.resolve_lineage", lambda *a, **k: [])
    judge = _NoConflictJudge()
    stage = ClaimsStage(store, oncology, judge=judge)
    stage.run(["e1"])
    assert judge.pairs_seen == []
    assert store.get_edges(type=EdgeType.SUPERSEDES) == []


def test_the_claims_stage_passes_the_profiles_event_roles_to_the_lineage_pass(store, oncology, monkeypatch):
    seen = {}

    def fake(*a, **k):
        seen.update(k)
        return []
    monkeypatch.setattr("ekg.lineage.resolve_lineage", fake)
    rules = oncology.effective_date_rules().model_copy(update={"event_roles": (DateRole.PRESENTED_AT,)})
    ClaimsStage(store, oncology.model_copy(update={"date_rules": rules})).run([])
    assert seen["event_roles"] == _EVENT
    ClaimsStage(store, oncology).run([])
    assert seen["event_roles"] == frozenset()


def test_the_revision_pass_stays_inside_one_note_type(store, oncology):
    """The revision pass pairs notes of the same type only."""
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="VOL-301"))
    _src(store, "A", date(2019, 3, 14))
    _src(store, "B", date(2021, 6, 2))
    _note(store, "N1", "A", _OLD_ENDPOINT, "dosing")
    _note(store, "N2", "B", _NEW_ENDPOINT, "enrollment")
    resolve_lineage(store, use_llm=False)
    judge = _NoConflictJudge()
    ClaimsStage(store, oncology, judge=judge).run(["e1"])
    assert judge.pairs_seen == []
    assert store.get_edges(type=EdgeType.SUPERSEDES) == []


def test_a_claim_resting_on_both_versions_is_not_paired_with_itself(store, oncology):
    """A single claim supported by both versions is not paired against itself."""
    from ekg.claims.judge import ClaimSpec, ClusterJudgment

    class _MergingJudge(_NoConflictJudge):
        def judge(self, notes):  # one merged claim over both notes
            return ClusterJudgment(claims=[ClaimSpec(proposition=notes[0].body,
                                                     support_note_ids=[n.node_id for n in notes])],
                                   contradictions=[])

    _two_versions(store, _OLD_ENDPOINT, _OLD_ENDPOINT)
    judge = _MergingJudge()
    ClaimsStage(store, oncology, judge=judge).run(["e1"])
    assert judge.pairs_seen == []
    claims = store.get_nodes_for_entity("e1", tier="derived", type="claim")
    assert len(claims) == 1 and not claims[0].contested
    assert store.get_edges(type=EdgeType.SUPERSEDES) == []


def test_a_pair_already_ruled_on_gains_only_the_ordering(store, oncology):
    """A pair reached by both the within-type pass and the revision pass gets one contradiction,
    and the lineage adds the supersession direction."""
    _two_versions(store,
                  "VOL-301 reports a primary hazard ratio of 0.58 in the experimental cohort.",
                  "VOL-301 reports a primary hazard ratio of 0.71 in the experimental cohort.")
    ClaimsStage(store, oncology).run(["e1"])  # the numeric judge finds this contradiction
    assert len(store.get_edges(type=EdgeType.CONTRADICTS)) == 1
    assert len(store.get_edges(type=EdgeType.SUPERSEDES)) == 1


def test_a_lineage_orders_a_pair_whose_dates_are_too_weak_to(store, oncology):
    """A recorded lineage orders the pair even when the documents' dates are too weak to."""
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="VOL-301"))
    weak = TemporalValue(start=date(2019, 1, 1), precision=DatePrecision.YEAR,
                         role=DateRole.UPDATED_AT, source=DateSource.METADATA,
                         confidence=Ordinal.LOW)
    for doc in ("A", "B"):
        store.add_source(Source(doc_id=doc, filename=f"{doc}.pdf", rel_path=f"{doc}.pdf",
                                content_hash=doc, format=DocFormat.PDF, valid_time=weak,
                                authority=Authority.HIGH))
    _note(store, "N1", "A", _OLD_ENDPOINT)
    _note(store, "N2", "B", _NEW_ENDPOINT)
    # the signals could not have proposed this pair (the date gate refuses it); a lineage recorded
    # by any other means must still order the claims.
    assert resolve_lineage(store, use_llm=False) == []
    store.put_source_lineage(SourceLineage(new_doc_id="B", old_doc_id="A", method="test",
                                           basis="amendment 2 of the same record"))
    ClaimsStage(store, oncology, judge=_NoConflictJudge()).run(["e1"])
    sup = store.get_edges(type=EdgeType.SUPERSEDES)
    assert len(sup) == 1 and "amendment 2" in (sup[0].provenance or "")


def test_a_less_authoritative_revision_does_not_supersede(store, oncology):
    """A later document of lower authority does not supersede a higher one; both claims stay
    contested."""
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="VOL-301"))
    _src(store, "A", date(2019, 3, 14), authority=Authority.HIGH)
    _src(store, "B", date(2021, 6, 2), authority=Authority.LOW)
    _note(store, "N1", "A", _OLD_ENDPOINT)
    _note(store, "N2", "B", _NEW_ENDPOINT)
    store.put_source_lineage(SourceLineage(new_doc_id="B", old_doc_id="A", method="test",
                                           basis="version 2 of the same record"))
    ClaimsStage(store, oncology, judge=_NoConflictJudge()).run(["e1"])
    assert store.get_edges(type=EdgeType.SUPERSEDES) == []
    claims = store.get_nodes_for_entity("e1", tier="derived", type="claim")
    assert all(c.contested for c in claims), "an unresolved disagreement leaves both sides contested"


def test_lineage_failure_does_not_abort_the_claims_stage(store, oncology, monkeypatch):
    """An exception in lineage resolution does not stop the claims stage from producing claims."""
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="VOL-301"))
    _src(store, "A", date(2019, 3, 14))
    _note(store, "N1", "A", _OLD_ENDPOINT)
    monkeypatch.setattr("ekg.lineage.resolve_lineage",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("lineage exploded")))
    stage = ClaimsStage(store, oncology)
    stage.run(["e1"])
    assert stage._lineage == {}
    assert store.get_nodes_for_entity("e1", tier="derived", type="claim")


def test_a_judge_without_the_revision_hook_still_works(store, oncology):
    """`revision_verdicts` is optional on the ClaimJudge protocol; without it the stage uses the
    deterministic numeric rule."""
    class _OldJudge:
        def judge(self, notes):
            from ekg.claims.judge import ClaimSpec, ClusterJudgment
            return ClusterJudgment(
                claims=[ClaimSpec(proposition=n.body, support_note_ids=[n.node_id]) for n in notes],
                contradictions=[])

    _two_versions(store,
                  "VOL-301 reports a primary hazard ratio of 0.58 in the experimental cohort.",
                  "VOL-301 reports a primary hazard ratio of 0.71 in the experimental cohort.")
    ClaimsStage(store, oncology, judge=_OldJudge()).run(["e1"])
    assert len(store.get_edges(type=EdgeType.SUPERSEDES)) == 1  # decided without any model


# --------------------------------------------------------------------------- confirmation
def _pair_store(store):
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="VOL-301"))
    _src(store, "A", date(2019, 3, 14))
    _src(store, "B", date(2021, 6, 2))
    _note(store, "N1", "A", "VOL-301 assigns 200 milligrams once daily to the experimental cohort.")
    _note(store, "N2", "B", "VOL-301 assigns 300 milligrams once daily to the experimental cohort.")


def _answers(monkeypatch, *verdicts):
    calls = []

    def fake(cand, **_):
        calls.append(cand.new.doc_id)
        return verdicts[min(len(calls), len(verdicts)) - 1], "one record at two versions"
    monkeypatch.setattr(adj, "adjudicate", fake)
    return calls


@pytest.mark.parametrize("verdicts,recorded,n_calls", [
    ((adj.REVISION, adj.REVISION), True, 2),     # confirmed
    ((adj.REVISION, adj.DISTINCT), False, 2),    # said once, not again
    ((adj.REVISION, adj.UNREACHED), False, 2),   # the second call failed: asked again next run
    ((adj.DISTINCT,), False, 1),                 # no revision claimed: one call
])
def test_a_revision_is_recorded_only_when_a_second_call_agrees(store, monkeypatch, verdicts,
                                                                recorded, n_calls):
    _pair_store(store)
    calls = _answers(monkeypatch, *verdicts)
    out = resolve_lineage(store, use_llm=True)
    assert bool(out) is recorded and len(calls) == n_calls
    if recorded:
        assert out[0].adjudicator_version == adj.ADJUDICATOR_VERSION == "lineage-adj-3"


def test_a_pair_the_model_could_not_judge_is_journaled_until_it_is_judged(store, monkeypatch):
    from ekg.core import JournalStatus

    def rows():
        return [j for j in store.list_journal(status=JournalStatus.QUARANTINED) if j.stage == "lineage"]
    _pair_store(store)
    monkeypatch.setattr(adj, "adjudicate", lambda cand, **_: (adj.UNREACHED, "model_refusal"))
    resolve_lineage(store, use_llm=True)
    (row,) = rows()
    assert (row.doc_id, row.reason) == ("B|A", "model_refusal") and "vs" in row.error
    _answers(monkeypatch, adj.DISTINCT)                  # judged next run: the row goes
    resolve_lineage(store, use_llm=True)
    assert rows() == []


def test_a_failed_call_carries_its_reason(monkeypatch):
    from ekg.lineage.signals import LineageCandidate
    from ekg.llm import ClaudeError, ClaudeRefusal

    a = _view("A", date(2019, 1, 1), tokens=_BODY)
    b = _view("B", date(2021, 1, 1), tokens=_BODY)
    cand = LineageCandidate(new=b, old=a, signals=["ordered_time"], score=0.9, shared_ids=[])
    for exc, reason in ((ClaudeRefusal("can't help with this"), "model_refusal"),
                        (ClaudeError("boom"), "llm_error")):
        def boom(*_a, _exc=exc, **_k):
            raise _exc
        monkeypatch.setattr(adj, "call_claude", boom)
        assert adj.adjudicate(cand) == (adj.UNREACHED, reason)


def test_the_second_call_can_be_turned_off(store, monkeypatch):
    monkeypatch.setenv("EKG_LINEAGE_CONFIRM", "0")
    _pair_store(store)
    calls = _answers(monkeypatch, adj.REVISION, adj.DISTINCT)
    assert resolve_lineage(store, use_llm=True) and len(calls) == 1


@pytest.mark.parametrize("reply,verdict", [
    ('{"verdict":"DISTINCT","basis":"two separate presentations at different congresses (EHA 2025 vs', adj.DISTINCT),
    ('```json\n{"verdict": "revision", "basis": "the same record, updated"', adj.REVISION),
    ("I cannot tell.", adj.UNREACHED),
])
def test_a_reply_cut_off_before_its_closing_brace_keeps_its_verdict(monkeypatch, reply, verdict):
    from ekg.lineage.signals import LineageCandidate
    monkeypatch.setattr(adj, "call_claude", lambda *a, **k: reply)
    a = _view("A", date(2019, 1, 1), tokens=_BODY)
    b = _view("B", date(2021, 1, 1), tokens=_BODY)
    cand = LineageCandidate(new=b, old=a, signals=["ordered_time"], score=0.9, shared_ids=[])
    got, basis = adj.adjudicate(cand)
    assert got == verdict
    if verdict == adj.DISTINCT:
        assert basis.startswith("two separate presentations")


@pytest.mark.parametrize("workers", [1, 2])
def test_each_adjudicated_pair_records_its_usage(store, monkeypatch, workers):
    """Every model call on a pair, the confirming one included, is recorded under the run label."""
    from ekg import llm
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="VOL-301"))
    _src(store, "A", date(2019, 3, 14))
    _src(store, "B", date(2021, 6, 2))
    _note(store, "N1", "A", "VOL-301 assigns 200 milligrams once daily to the experimental cohort.")
    _note(store, "N2", "B", "VOL-301 assigns 300 milligrams once daily to the experimental cohort.")

    def fake(*a, **k):
        llm._record_usage({"input_tokens": 10, "output_tokens": 5}, "m", 100)
        return adj.REVISION, "a later version of the same record"

    monkeypatch.setattr(adj, "adjudicate", fake)
    resolve_lineage(store, use_llm=True, workers=workers, run_label="r1")
    rows = store._conn.execute("SELECT stage, unit_type, unit_id, n_calls, input_tokens FROM llm_usage "
                               "WHERE run_label='r1'").fetchall()
    assert [tuple(r) for r in rows] == [("lineage", "pair", "B|A", 2, 20)]
