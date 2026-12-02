"""Claims and evidence: clustering, contradiction/contested, and supersedence, which
drops the superseded claim's ordinal confidence."""

from __future__ import annotations

from datetime import date

import pytest

from ekg.claims import ClaimsStage, NumericClaimJudge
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
)


def _note(store, nid, doc, body, authority, ddate, role=DateRole.PUBLISHED_AT):
    # Supersession reads structured valid_time (day precision, HIGH confidence so it
    # clears the gate); doc_date is also set for other readers.
    vt = TemporalValue(start=ddate, precision=DatePrecision.DAY, role=role,
                       source=DateSource.CONTENT, confidence=Ordinal.HIGH)
    store.add_source(Source(doc_id=doc, filename=doc, rel_path=doc, content_hash=doc,
                            format=DocFormat.PDF, doc_date=ddate, valid_time=vt,
                            authority=authority))
    store.add_nodes([Node(node_id=nid, tier=Tier.PRIMARY, type="trial_result", body=body,
                          entity_refs=[EntityRef(surface="TRIAL-1", entity_type="trial",
                                                 entity_id="e1", resolution=ResolutionMethod.ALIAS)],
                          source_provenance=SourceLocus(doc_id=doc, page=1))])


def test_clustering_contradiction_and_supersedence(store, oncology):
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    # three notes agree on HR 0.58 (low authority, 2024)
    _note(store, "N1", "A", "TRIAL-1 OS HR 0.58.", Authority.LOW, date(2024, 1, 1))
    _note(store, "N2", "B", "Abstract: TRIAL-1 OS HR 0.58.", Authority.LOW, date(2024, 2, 1))
    _note(store, "N3", "C", "Poster: TRIAL-1 OS HR 0.58.", Authority.LOW, date(2024, 3, 1))

    ClaimsStage(store, oncology).run(["e1"])
    claims = store.get_nodes_for_entity("e1", tier="derived", type="claim")
    assert len(claims) == 1  # three agreeing notes -> one claim
    supports = store.get_edges(type=EdgeType.SUPPORTS)
    assert len(supports) == 3  # each note supports it
    assert claims[0].confidence.value == "high" and not claims[0].contested

    # a fourth, newer, higher-authority note contradicts (HR 0.71, 2026 journal)
    _note(store, "N4", "D", "2026 journal: TRIAL-1 OS HR 0.71 on mature data.", Authority.HIGH, date(2026, 1, 1))
    ClaimsStage(store, oncology).run(["e1"])
    claims = {("0.58" in c.proposition): c for c in store.get_nodes_for_entity("e1", tier="derived", type="claim")}
    old, new = claims[True], claims[False]

    assert store.get_edges(type=EdgeType.CONTRADICTS)
    sup = store.get_edges(type=EdgeType.SUPERSEDES)
    assert sup and sup[0].src == new.node_id and sup[0].dst == old.node_id  # newer high-auth supersedes
    # The disagreement is resolved by supersedence: only the superseded (losing)
    # claim stays contested; the surviving claim is no longer contested.
    assert old.contested and not new.contested
    # superseded claim's ordinal confidence drops below the superseding one
    rank = {"low": 0, "medium": 1, "high": 2}
    assert rank[old.confidence.value] < rank[new.confidence.value]


def _no_date_order(profile, *roles):
    rules = profile.effective_date_rules().model_copy(update={"no_date_order_supersedes_roles": roles})
    return profile.model_copy(update={"date_rules": rules})


@pytest.fixture
def no_lineage_model(monkeypatch):
    """Lineage reads only stored relations, so no adjudicator call decides the pair. Where the
    gateway is reachable, a REVISION verdict on these two notes' documents would order the claims
    by lineage and bypass the setting under test."""
    import ekg.lineage as lineage

    monkeypatch.setattr(lineage, "resolve_lineage", lambda store, **kw: store.list_source_lineage())


def _contradicting_pair(store):
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    _note(store, "N1", "A", "TRIAL-1 OS HR 0.58.", Authority.HIGH, date(2024, 1, 1))
    _note(store, "N4", "D", "2026 journal: TRIAL-1 OS HR 0.71 on mature data.", Authority.HIGH, date(2026, 1, 1))


def test_a_role_the_profile_names_does_not_order_claims_by_date_alone(store, oncology, no_lineage_model):
    """Two claims dated in a role the profile lists stay a live contradiction: the later date
    alone writes no `supersedes` edge, and both claims stay contested."""
    _contradicting_pair(store)
    ClaimsStage(store, _no_date_order(oncology, DateRole.PUBLISHED_AT)).run(["e1"])
    assert store.get_edges(type=EdgeType.CONTRADICTS)
    assert store.get_edges(type=EdgeType.SUPERSEDES) == []
    claims = store.get_nodes_for_entity("e1", tier="derived", type="claim")
    assert len(claims) == 2 and all(c.contested for c in claims)


def test_a_role_the_profile_does_not_name_still_orders_claims_by_date(store, oncology, no_lineage_model):
    _contradicting_pair(store)
    ClaimsStage(store, _no_date_order(oncology, DateRole.PRESENTED_AT)).run(["e1"])
    assert len(store.get_edges(type=EdgeType.SUPERSEDES)) == 1


def test_a_later_date_in_a_role_the_profile_does_not_name_still_orders(store, oncology, no_lineage_model):
    """The setting reads the date that orders the pair, each claim's newest supporting source.
    A later journal article (`published_at`) supersedes a meeting deck's figure even with
    `presented_at` listed: one date is a real publication date, not a meeting's."""
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    _note(store, "N1", "A", "TRIAL-1 OS HR 0.58.", Authority.HIGH, date(2024, 1, 1), role=DateRole.PRESENTED_AT)
    _note(store, "N4", "D", "2026 journal: TRIAL-1 OS HR 0.71 on mature data.", Authority.HIGH, date(2026, 1, 1))
    ClaimsStage(store, _no_date_order(oncology, DateRole.PRESENTED_AT)).run(["e1"])
    sup = store.get_edges(type=EdgeType.SUPERSEDES)
    new = next(c for c in store.get_nodes_for_entity("e1", tier="derived", type="claim") if "0.71" in c.proposition)
    assert len(sup) == 1 and sup[0].src == new.node_id


def test_a_documents_own_revision_still_supersedes_with_date_order_off(store, oncology, no_lineage_model):
    """The setting stops date order only: a claim from a document's later revision still
    supersedes the one from the earlier version."""
    _contradicting_pair(store)
    store.put_source_lineage(SourceLineage(new_doc_id="D", old_doc_id="A", method="test",
                                           basis="the mature-data update of the same report"))
    ClaimsStage(store, _no_date_order(oncology, DateRole.PUBLISHED_AT)).run(["e1"])
    sup = store.get_edges(type=EdgeType.SUPERSEDES)
    new = next(c for c in store.get_nodes_for_entity("e1", tier="derived", type="claim") if "0.71" in c.proposition)
    assert len(sup) == 1 and sup[0].src == new.node_id


def _bare(nid, body):
    return Node(node_id=nid, tier=Tier.PRIMARY, type="trial_result", body=body,
                source_provenance=SourceLocus(doc_id="d"))


def test_numeric_judge_clusters_by_value_not_proposition():
    """The deterministic fallback judge groups by the salient number, not the proposition.

    This is a known limitation; `ClaudeClaimJudge` is the production judge.
    """
    judge = NumericClaimJudge()
    # Same number, different endpoints -> wrongly merged into one claim.
    merged = judge.judge([_bare("a", "OS HR 0.58."), _bare("b", "PFS HR 0.58.")])
    assert len(merged.claims) == 1 and not merged.contradictions
    # Decimal vs integer-rendered value -> different keys -> a (false) contradiction.
    split = judge.judge([_bare("a", "OS HR 0.58."), _bare("b", "ORR 58%.")])
    assert len(split.claims) == 2 and split.contradictions == [(0, 1)]


def _note_vt(store, nid, doc, body, authority, vt):
    """Like _note but takes an explicit TemporalValue (for precision/confidence control)."""
    store.add_source(Source(doc_id=doc, filename=doc, rel_path=doc, content_hash=doc,
                            format=DocFormat.PDF, valid_time=vt, authority=authority))
    store.add_nodes([Node(node_id=nid, tier=Tier.PRIMARY, type="trial_result", body=body,
                          entity_refs=[EntityRef(surface="TRIAL-1", entity_type="trial",
                                                 entity_id="e1", resolution=ResolutionMethod.ALIAS)],
                          source_provenance=SourceLocus(doc_id=doc, page=1))])


def test_same_wave_overlap_does_not_supersede(store, oncology):
    """Two contradicting claims with overlapping valid_time intervals produce no SUPERSEDES;
    they stay a live contradiction."""
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    y2026 = lambda: TemporalValue(start=date(2026, 1, 1), end=date(2026, 12, 31),
                                  precision=DatePrecision.YEAR, role=DateRole.PRESENTED_AT,
                                  source=DateSource.REGISTRY, confidence=Ordinal.HIGH)
    _note_vt(store, "N1", "A", "TRIAL-1 OS HR 0.58.", Authority.HIGH, y2026())
    _note_vt(store, "N2", "B", "TRIAL-1 OS HR 0.71 different result.", Authority.HIGH, y2026())
    ClaimsStage(store, oncology).run(["e1"])
    assert store.get_edges(type=EdgeType.CONTRADICTS)          # they conflict
    assert not store.get_edges(type=EdgeType.SUPERSEDES)       # but overlap -> no order
    # both remain contested (unresolved live contradiction)
    claims = store.get_nodes_for_entity("e1", tier="derived", type="claim")
    assert all(c.contested for c in claims)


def test_low_confidence_date_is_gated_out(store, oncology):
    """A strictly later but LOW-confidence date (e.g. file metadata) does not drive a
    SUPERSEDES; the contradiction stays contested."""
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    old = TemporalValue(start=date(2024, 1, 1), precision=DatePrecision.DAY,
                        role=DateRole.CREATED_META, source=DateSource.METADATA, confidence=Ordinal.LOW)
    new = TemporalValue(start=date(2026, 1, 1), precision=DatePrecision.DAY,
                        role=DateRole.CREATED_META, source=DateSource.METADATA, confidence=Ordinal.LOW)
    _note_vt(store, "N1", "A", "TRIAL-1 OS HR 0.58.", Authority.HIGH, old)
    _note_vt(store, "N2", "B", "TRIAL-1 OS HR 0.71 different result.", Authority.HIGH, new)
    ClaimsStage(store, oncology).run(["e1"])
    assert store.get_edges(type=EdgeType.CONTRADICTS)
    assert not store.get_edges(type=EdgeType.SUPERSEDES)   # low-confidence dates gated


def test_missing_dates_never_supersede(store, oncology):
    """Notes with no valid_time give a contradiction with no temporal order and no SUPERSEDES."""
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    _note_vt(store, "N1", "A", "TRIAL-1 OS HR 0.58.", Authority.HIGH, TemporalValue())
    _note_vt(store, "N2", "B", "TRIAL-1 OS HR 0.71 different result.", Authority.HIGH, TemporalValue())
    ClaimsStage(store, oncology).run(["e1"])
    assert not store.get_edges(type=EdgeType.SUPERSEDES)


def test_judge_tolerates_empty_or_nonjson_llm_response():
    """An empty or non-JSON judge response parses to None instead of raising; the caller
    then falls back to one claim per note (lossless, no false edges)."""
    from ekg.claims.judge import _parse_judgment, _one_claim_per_note
    from ekg.core import Node, SourceLocus, Tier

    assert _parse_judgment("") is None
    assert _parse_judgment("I couldn't analyze these notes.") is None
    assert _parse_judgment("```json\n{}\n```") is not None       # valid empty obj parses
    good = _parse_judgment('{"claims":[{"proposition":"X","support_note_ids":["n1"]}],"contradictions":[]}')
    assert good and len(good.claims) == 1

    notes = [Node(node_id="a", tier=Tier.PRIMARY, type="trial_result", body="ORR 45%",
                  source_provenance=SourceLocus(doc_id="d")),
             Node(node_id="b", tier=Tier.PRIMARY, type="trial_result", body="PFS 6mo",
                  source_provenance=SourceLocus(doc_id="d"))]
    fb = _one_claim_per_note(notes)
    assert len(fb.claims) == 2 and fb.contradictions == []       # lossless, edge-safe


def test_claude_judge_falls_back_on_empty_response():
    """End-to-end: a judge whose LLM returns '' yields one-claim-per-note, not a crash."""
    from ekg.claims.judge import ClaudeClaimJudge
    from ekg.core import Node, SourceLocus, Tier

    j = ClaudeClaimJudge()
    j._settings = None
    # monkeypatch the call to return empty (simulating a flaky gateway response)
    import ekg.claims.judge as jm
    orig = jm.call_claude
    jm.call_claude = lambda *a, **k: ""
    try:
        notes = [Node(node_id="a", tier=Tier.PRIMARY, type="trial_result", body="ORR 45%",
                      source_provenance=SourceLocus(doc_id="d"))]
        res = j.judge(notes)
        assert len(res.claims) == 1 and res.claims[0].support_note_ids == ["a"]
    finally:
        jm.call_claude = orig


# ---- claims staleness converges even when the judge does not cite every note ----
class _CiteSubsetJudge:
    """A judge that is fed N notes but cites only the first, in a single claim, as an LLM
    may when it consolidates or omits input notes."""
    def judge(self, notes):
        from ekg.claims.judge import ClaimSpec, ClusterJudgment
        return ClusterJudgment(
            claims=[ClaimSpec(proposition="TRIAL-1 OS HR 0.58.", support_note_ids=[notes[0].node_id])],
            contradictions=[],
        )


def test_uncited_consumed_notes_do_not_perpetually_restale(store, oncology):
    from datetime import date
    from ekg.claims.stage import claims_stale_for_entity, entities_with_changed_evidence
    # 3 anchored notes for e1, but the judge will cite only 1 -> 2 consumed-but-uncited.
    _note(store, "N1", "A", "TRIAL-1 OS HR 0.58.", Authority.LOW, date(2024, 1, 1))
    _note(store, "N2", "B", "TRIAL-1 PFS 8.1 mo.",  Authority.LOW, date(2024, 2, 1))
    _note(store, "N3", "C", "TRIAL-1 ORR 40%.",     Authority.LOW, date(2024, 3, 1))

    ClaimsStage(store, oncology, judge=_CiteSubsetJudge()).run(["e1"])

    # Staleness compares against the consumed set (all 3), not the cited set, so after a
    # build the entity is not stale.
    assert not claims_stale_for_entity(store, "e1")
    assert "e1" not in entities_with_changed_evidence(store)

    # A genuinely new note still makes the entity stale.
    _note(store, "N4", "D", "TRIAL-1 DoR 8.3 mo.", Authority.LOW, date(2024, 4, 1))
    assert claims_stale_for_entity(store, "e1")


def test_two_labels_under_one_entity_are_still_compared(store, oncology):
    """Two notes disagreeing about one property under different note-type labels are compared.

    Clustering is per (entity, label), so `_adjudicate_across_types` runs a second pass over the
    entity's claims across labels; it stays within the entity shard.
    """
    store.upsert_entity(Entity(entity_id="e1", type="trial", canonical_name="TRIAL-1"))
    _note(store, "N1", "A", "TRIAL-1 OS HR 0.58.", Authority.LOW, date(2024, 1, 1))
    _note(store, "N2", "B", "TRIAL-1 OS HR 0.71 on mature data.", Authority.HIGH, date(2026, 1, 1))
    n2 = store.get_node("N2")
    store.add_nodes([n2.model_copy(update={"type": "safety"})])  # same entity, other label

    ClaimsStage(store, oncology).run(["e1"])
    claims = store.get_nodes_for_entity("e1", tier="derived", type="claim")
    assert len(claims) == 2                                     # both values are stored
    assert len(store.get_edges(type=EdgeType.CONTRADICTS)) == 1  # and compared across labels
    # newer (2026) and at least as authoritative (HIGH vs LOW) -> it supersedes the 2024 value,
    # and only the loser stays contested.
    sup = store.get_edges(type=EdgeType.SUPERSEDES)
    assert len(sup) == 1
    assert [c.node_id for c in claims if c.contested] == [sup[0].dst]
