"""Resolve on a per-mention failure: the mention is recorded and skipped, the run continues.

The mention's ref stays unresolved (entity_id NULL), since every `_resolve_one` path makes the
LLM call before `set_entity_ref`, so `get_unresolved_refs()` re-includes it next run. Systemic
failures trip the breaker; repeatedly failing mentions park out of the worklist.
"""

from __future__ import annotations

import pytest

from ekg.core import EntityRef, JournalStatus, Node, SourceLocus, Tier
from ekg.llm import ClaudeError
from ekg.resolve import AliasResolver, ResolveStage


def _note(store, nid, refs, doc="d1", body="x"):
    store.add_nodes([Node(node_id=nid, tier=Tier.PRIMARY, type="trial_result", body=body,
                          entity_refs=refs, source_provenance=SourceLocus(doc_id=doc))])


class _FailingAdjudicator:
    """disambiguate() always raises an exhausted ClaudeError; expand() returns None."""

    def disambiguate(self, surface, entity_type, candidates, context):
        raise ClaudeError("claude exited 1 (model=x): overloaded (exhausted)")

    def expand(self, surface, entity_type, note_text=None):
        return None


class _BuggyAdjudicator:
    def disambiguate(self, surface, entity_type, candidates, context):
        raise KeyError("a genuine bug, not a gateway blip")

    def expand(self, surface, entity_type, note_text=None):
        return None


def _seed_ambiguous(store, nid, surface="MYSTIC", doc="d"):
    """A surface with two homonym aliases -> resolution routes to disambiguate() (the LLM)."""
    ar = AliasResolver(store)
    ar.register_alias("trial", surface, f"e_{surface}_a")
    ar.register_alias("trial", surface, f"e_{surface}_b")
    _note(store, nid, [EntityRef(surface=surface, entity_type="trial")], doc=doc)


def test_failed_mention_skips_stays_unresolved_others_unaffected(store, oncology):
    _seed_ambiguous(store, "M1", "MYSTIC", "d1")
    # a second, unambiguous mention that resolves fine (cache hit, no LLM)
    AliasResolver(store).register_alias("trial", "SOLO", "e_solo")
    _note(store, "M2", [EntityRef(surface="SOLO", entity_type="trial")], doc="d2")

    rep = ResolveStage(store, oncology, adjudicator=_FailingAdjudicator()).run()

    assert rep.failed == 1 and rep.failed_ids == ["M1#ref0"]
    # failed mention: ref still unresolved (NULL) -> will be retried next run
    m1 = [r.entity_id for r in store.get_node("M1").entity_refs if r.entity_type == "trial"][0]
    assert m1 is None
    # sibling resolved fine
    m2 = [r.entity_id for r in store.get_node("M2").entity_refs if r.entity_type == "trial"][0]
    assert m2 == "e_solo"
    q = [j for j in store.list_journal(status=JournalStatus.QUARANTINED) if j.stage == "resolve"]
    assert len(q) == 1 and q[0].doc_id == "M1#ref0" and q[0].reason == "llm_error"
    assert "failed 1 (llm_error=1)" in rep.coverage()


def test_failed_mention_is_reincluded_next_run(store, oncology):
    from _fakes import ContextAdjudicator

    # note body carries a context keyword the run-2 adjudicator maps to candidate 'a'
    ar = AliasResolver(store)
    ar.register_alias("trial", "MYSTIC", "e_MYSTIC_a")
    ar.register_alias("trial", "MYSTIC", "e_MYSTIC_b")
    _note(store, "M1", [EntityRef(surface="MYSTIC", entity_type="trial")], doc="d1",
          body="the oncomarker points to arm a")

    # run 1: disambiguate fails -> unresolved + recorded
    r1 = ResolveStage(store, oncology, adjudicator=_FailingAdjudicator()).run()
    assert r1.failed == 1
    assert [r for r in store.get_unresolved_refs() if r.node_id == "M1"]  # still on the worklist

    # run 2: adjudicator now works (maps 'oncomarker' -> candidate a) -> resolves, row cleared
    ok = ContextAdjudicator({"oncomarker": "e_MYSTIC_a"})
    r2 = ResolveStage(store, oncology, adjudicator=ok).run()
    m1 = [r.entity_id for r in store.get_node("M1").entity_refs if r.entity_type == "trial"][0]
    assert m1 == "e_MYSTIC_a" and r2.failed == 0
    assert [j for j in store.list_journal(status=JournalStatus.QUARANTINED) if j.stage == "resolve"] == []


def test_genuine_bug_is_skipped_not_abort(store, oncology):
    """A code bug (KeyError) is a recorded skip, journaled as `internal_error` (distinct from
    `llm_error`); the mention stays unresolved and the run completes."""
    _seed_ambiguous(store, "M1", "MYSTIC", "d1")
    rep = ResolveStage(store, oncology, adjudicator=_BuggyAdjudicator()).run()
    assert rep.failed == 1 and not rep.aborted
    q = [j for j in store.list_journal(status=JournalStatus.QUARANTINED) if j.stage == "resolve"]
    assert len(q) == 1 and q[0].reason == "internal_error"


def test_systemic_failure_trips_breaker_early_completion(store, oncology, monkeypatch):
    monkeypatch.setenv("EKG_STAGE_FAIL_ABORT_CONSEC", "3")
    for i in range(20):
        _seed_ambiguous(store, f"M{i}", f"SURF{i}", f"d{i}")
    rep = ResolveStage(store, oncology, adjudicator=_FailingAdjudicator()).run()
    assert rep.aborted is True and rep.failed == 3
    assert "ABORTED" in rep.coverage()


def test_repeatedly_failing_mention_parks(store, oncology, monkeypatch):
    monkeypatch.setenv("EKG_MAX_UNIT_ATTEMPTS", "3")
    _seed_ambiguous(store, "M1", "MYSTIC", "d1")
    for _ in range(3):
        ResolveStage(store, oncology, adjudicator=_FailingAdjudicator()).run()
    j = [x for x in store.list_journal(status=JournalStatus.QUARANTINED) if x.stage == "resolve"][0]
    assert j.doc_id == "M1#ref0" and j.attempts >= 3
    # a 4th run parks it: no new attempt (attempts stays at the ceiling, not incremented)
    ResolveStage(store, oncology, adjudicator=_FailingAdjudicator()).run()
    j2 = [x for x in store.list_journal(status=JournalStatus.QUARANTINED) if x.stage == "resolve"][0]
    assert j2.attempts == 3  # parked -> not attempted again


class _RefusingAdjudicator:
    """disambiguate() is declined by the model; expand() returns None."""

    def disambiguate(self, surface, entity_type, candidates, context):
        from ekg.llm import ClaudeRefusal
        raise ClaudeRefusal("claude exited 1 (model=x): API Error: X can't help with this.")

    def expand(self, surface, entity_type, note_text=None):
        return None


def test_a_refused_mention_is_journalled_as_a_refusal_and_parks(store, oncology, monkeypatch):
    monkeypatch.setenv("EKG_MAX_UNIT_ATTEMPTS", "2")
    _seed_ambiguous(store, "M1", "MYSTIC", "d1")
    rep = ResolveStage(store, oncology, adjudicator=_RefusingAdjudicator()).run()
    assert rep.failed == 1 and rep.refused == 1
    assert "failed 1 (model_refusal=1)" in rep.coverage()
    q = [j for j in store.list_journal(status=JournalStatus.QUARANTINED) if j.stage == "resolve"]
    assert q[0].reason == "model_refusal"
    ResolveStage(store, oncology, adjudicator=_RefusingAdjudicator()).run()
    ResolveStage(store, oncology, adjudicator=_RefusingAdjudicator()).run()
    j = [x for x in store.list_journal(status=JournalStatus.QUARANTINED) if x.stage == "resolve"][0]
    assert j.attempts == 2   # parked at the ceiling, like llm_error
