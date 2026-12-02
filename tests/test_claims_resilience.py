"""Claims on a per-entity LLM failure: the failed entity is recorded and skipped, the run continues.

A failed entity keeps its prior claims and its `claims_input` row, so the staleness check still
fires and it rebuilds on the next run.
"""

from __future__ import annotations

import pytest

from ekg.claims import ClaimsStage
from ekg.core import (
    Entity, EntityRef, JournalStatus, Node, ResolutionMethod, SourceLocus, Tier,
)
from ekg.llm import ClaudeError


def _note(store, nid, eid, body):
    store.add_nodes([Node(node_id=nid, tier=Tier.PRIMARY, type="trial_result", body=body,
                          entity_refs=[EntityRef(surface="x", entity_type="trial", entity_id=eid,
                                                 resolution=ResolutionMethod.ALIAS)],
                          source_provenance=SourceLocus(doc_id=f"doc_{nid}", page=1))])


def _seed(store, n):
    for i in range(n):
        store.upsert_entity(Entity(entity_id=f"e{i}", type="trial", canonical_name=f"TRIAL-{i}"))
        _note(store, f"n{i}", f"e{i}", f"TRIAL-{i} OS HR 0.5{i}.")


class _FailSomeJudge:
    """A ClaimJudge that raises a (non-transient) ClaudeError when judging a cluster whose
    anchor entity is in `fail_ids`, else delegates to the real numeric judge."""

    def __init__(self, fail_ids: set[str]) -> None:
        self._fail = fail_ids
        from ekg.claims import NumericClaimJudge
        self._ok = NumericClaimJudge()

    def judge(self, cluster):
        anchor = next((r.entity_id for n in cluster for r in n.entity_refs if r.entity_id), None)
        if anchor in self._fail:
            raise ClaudeError(f"claude exited 1 (model=x): overloaded (exhausted) for {anchor}")
        return self._ok.judge(cluster)


class _BuggyJudge:
    def judge(self, cluster):
        raise KeyError("a genuine bug, not a gateway blip")


def test_one_failed_entity_skips_others_succeed_serial(store, oncology):
    _seed(store, 4)
    rep = ClaimsStage(store, oncology, judge=_FailSomeJudge({"e2"}), run_label="r").run(
        [f"e{i}" for i in range(4)], workers=1)

    assert rep.entities_processed == 3 and rep.failed == 1 and rep.failed_ids == ["e2"]
    # siblings produced claims; e2 produced none
    assert store.get_nodes_for_entity("e0", tier=Tier.DERIVED.value, type="claim")
    assert not store.get_nodes_for_entity("e2", tier=Tier.DERIVED.value, type="claim")
    q = [j for j in store.list_journal(status=JournalStatus.QUARANTINED) if j.stage == "claims"]
    assert len(q) == 1 and q[0].doc_id == "e2" and q[0].reason == "llm_error"
    assert "failed 1 (llm_error=1)" in rep.coverage()


def test_one_failed_entity_skips_others_succeed_parallel(tmp_path, oncology):
    from ekg.store import SqliteStore

    s = SqliteStore(str(tmp_path / "c.sqlite"))
    _seed(s, 6)
    rep = ClaimsStage(s, oncology, judge=_FailSomeJudge({"e3"}), run_label="r").run(
        [f"e{i}" for i in range(6)], workers=4)

    assert rep.entities_processed == 5 and rep.failed == 1 and rep.failed_ids == ["e3"]
    assert not s.get_nodes_for_entity("e3", tier=Tier.DERIVED.value, type="claim")


def test_genuine_bug_is_skipped_not_abort_serial(store, oncology):
    """A code bug (KeyError) is a recorded skip, journaled as `internal_error` (distinct from
    `llm_error`), and the run completes."""
    _seed(store, 3)
    rep = ClaimsStage(store, oncology, judge=_BuggyJudge(), run_label="r").run(
        ["e0", "e1", "e2"], workers=1)
    assert rep.failed == 3 and not rep.aborted
    q = [j for j in store.list_journal(status=JournalStatus.QUARANTINED) if j.stage == "claims"]
    assert len(q) == 3 and all(j.reason == "internal_error" for j in q)


def test_genuine_bug_is_skipped_not_abort_parallel(tmp_path, oncology):
    from ekg.store import SqliteStore

    s = SqliteStore(str(tmp_path / "bug.sqlite"))
    _seed(s, 3)
    rep = ClaimsStage(s, oncology, judge=_BuggyJudge(), run_label="r").run(
        ["e0", "e1", "e2"], workers=4)  # parallel: worker turns the bug into a skip, no abort
    assert rep.failed == 3 and not rep.aborted
    q = [j for j in s.list_journal(status=JournalStatus.QUARANTINED) if j.stage == "claims"]
    assert len(q) == 3 and all(j.reason == "internal_error" for j in q)


def test_failed_entity_keeps_prior_claims_and_claims_input(store, oncology):
    """An entity that had claims and fails on a later run keeps them and its `claims_input`."""
    _seed(store, 1)  # e0
    # Run 1: succeeds -> claims + claims_input exist.
    ClaimsStage(store, oncology, run_label="r").run(["e0"], workers=1)
    prior = store.get_nodes_for_entity("e0", tier=Tier.DERIVED.value, type="claim")
    prior_input = store.get_claims_input("e0")
    assert prior and prior_input

    # Run 2: same entity now fails -> prior claims + claims_input untouched.
    rep = ClaimsStage(store, oncology, judge=_FailSomeJudge({"e0"}), run_label="r").run(
        ["e0"], workers=1)
    assert rep.failed == 1
    still = store.get_nodes_for_entity("e0", tier=Tier.DERIVED.value, type="claim")
    assert {n.node_id for n in still} == {n.node_id for n in prior}   # claims preserved
    assert store.get_claims_input("e0") == prior_input               # staleness input preserved


def test_recovered_entity_clears_stale_failure_row(store, oncology):
    _seed(store, 1)
    ClaimsStage(store, oncology, judge=_FailSomeJudge({"e0"}), run_label="r").run(["e0"], workers=1)
    assert [j for j in store.list_journal(status=JournalStatus.QUARANTINED) if j.stage == "claims"]
    # now succeeds -> stale row cleared
    ClaimsStage(store, oncology, run_label="r").run(["e0"], workers=1)
    assert [j for j in store.list_journal(status=JournalStatus.QUARANTINED) if j.stage == "claims"] == []


def test_systemic_failure_trips_breaker_early_completion(store, oncology, monkeypatch):
    monkeypatch.setenv("EKG_STAGE_FAIL_ABORT_CONSEC", "3")
    _seed(store, 20)
    rep = ClaimsStage(store, oncology, judge=_FailSomeJudge({f"e{i}" for i in range(20)}),
                      run_label="r").run([f"e{i}" for i in range(20)], workers=1)
    assert rep.aborted is True and rep.failed == 3
    assert "ABORTED" in rep.coverage()


# ------------------------------------------------------------------ a failed chunk falls back

class _FailCallsJudge:
    """The numeric judge, except that the calls numbered in `fail` raise `error`."""

    def __init__(self, fail: set[int], error: str = "API Error: The system encountered an "
                 "unexpected error during processing. Try your request again.") -> None:
        from ekg.claims import NumericClaimJudge
        self._ok, self._fail, self._error, self.calls = NumericClaimJudge(), fail, error, 0

    def judge(self, cluster):
        self.calls += 1
        if self.calls in self._fail:
            raise ClaudeError(f"claude exited 1 (model=m): {self._error}")
        return self._ok.judge(cluster)


def _big(store, n=10):
    store.upsert_entity(Entity(entity_id="big", type="trial", canonical_name="TRIAL-B"))
    for i in range(n):
        _note(store, f"b{i}", "big", f"TRIAL-B cohort {i} ORR {10 + i}%.")


def _run(store, oncology, judge, monkeypatch):
    monkeypatch.setenv("EKG_CLAIMS_CHUNK_NOTES", "2")
    return ClaimsStage(store, oncology, judge=judge, run_label="r").run(["big"], workers=1)


def test_a_failed_chunk_the_second_round_recovers_loses_nothing(store, oncology, monkeypatch):
    from ekg.claims.stage import claims_stale_for_entity
    _big(store)
    rep = _run(store, oncology, _FailCallsJudge({2}), monkeypatch)    # its notes asked again: ok
    assert rep.failed == 0 and rep.degraded == 0
    assert not claims_stale_for_entity(store, "big")
    assert not [j for j in store.list_journal() if j.stage == "claims"]


def test_a_chunk_still_lost_after_the_second_round_leaves_the_entity_stale(store, oncology,
                                                                            monkeypatch):
    from ekg.claims.stage import claims_stale_for_entity
    _big(store)
    rep = _run(store, oncology, _FailCallsJudge({2, 6}), monkeypatch)  # call 6: its second round
    assert rep.failed == 0 and rep.degraded == 1 and rep.degraded_ids == ["big"]
    assert "degraded 1 (rebuilt next run)" in rep.coverage()
    claims = store.get_nodes_for_entity("big", tier=Tier.DERIVED.value, type="claim")
    cited = {e.dst for c in claims for e in store.get_edges(src=c.node_id)}
    assert {f"b{i}" for i in range(10)} <= cited                  # every note still covered
    assert claims_stale_for_entity(store, "big")                  # rebuilt next run
    row = [j for j in store.list_journal(status=JournalStatus.ERROR_TRANSIENT) if j.stage == "claims"]
    assert len(row) == 1 and row[0].reason == "judge_fallback" and "clusters 2" in row[0].error


@pytest.mark.parametrize("fail, error", [
    ({1}, None),                                   # before any call succeeded
    ({2, 3, 4, 5}, None),                          # past the cap of 3
    ({2}, "invalid api key"),                      # not transient
])
def test_a_failure_that_may_not_fall_back_skips_the_entity(store, oncology, monkeypatch, fail, error):
    _big(store)
    judge = _FailCallsJudge(fail) if error is None else _FailCallsJudge(fail, error)
    rep = _run(store, oncology, judge, monkeypatch)
    assert rep.failed == 1 and rep.degraded == 0
    assert not store.get_nodes_for_entity("big", tier=Tier.DERIVED.value, type="claim")


def test_a_stop_never_falls_back(store, oncology, monkeypatch):
    _big(store)
    monkeypatch.setattr("ekg.claims.stage.stopping", lambda: True)
    rep = _run(store, oncology, _FailCallsJudge({2}), monkeypatch)
    assert rep.failed == 1 and rep.degraded == 0
